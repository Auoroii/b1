"""Mask-safe dilated residual temporal convolutions for physiology sequences."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emotion_model.common.masking import apply_query_mask


@dataclass(frozen=True)
class PhysioResidualConvOutput:
    """Outputs from a mask-safe residual temporal convolution stack.

    Attributes:
        physio_sequence: Floating tensor ``[B, T, input_dim]``. Invalid time
            positions are finite exact zeros.
        physio_time_mask: Boolean tensor ``[B, T]`` with ``True=valid``. It is
            identical in value to the input mask.
        sample_valid: Boolean tensor ``[B]`` indicating whether each sample has
            at least one valid time point.
    """

    physio_sequence: Tensor
    physio_time_mask: Tensor
    sample_valid: Tensor


class _ResidualDilationLayer(nn.Module):
    """One private same-length dilated temporal residual-update network."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        *,
        kernel_size: int,
        dilation: int,
        dropout: float,
        append_validity_indicator: bool,
    ) -> None:
        super().__init__()
        if input_dim == 1:
            self.pre_normalization: nn.Module = nn.Identity()
        else:
            self.pre_normalization = nn.LayerNorm(input_dim)
        convolution_input_dim = input_dim + int(append_validity_indicator)
        padding = dilation * (kernel_size - 1) // 2
        self.convolution = nn.Conv1d(
            convolution_input_dim,
            hidden_dim,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            dilation=dilation,
        )
        self.activation = nn.GELU()
        if hidden_dim == 1:
            self.hidden_normalization: nn.Module = nn.Identity()
        else:
            self.hidden_normalization = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(hidden_dim, input_dim)

    def forward(
        self,
        current_sequence: Tensor,
        time_mask: Tensor,
        *,
        append_validity_indicator: bool,
    ) -> Tensor:
        """Return one masked residual update with shape ``[B, T, input_dim]``."""
        normalized = self.pre_normalization(current_sequence)
        normalized = apply_query_mask(normalized, time_mask)
        convolution_input = normalized.transpose(1, 2)
        if append_validity_indicator:
            validity_indicator = time_mask.to(
                dtype=current_sequence.dtype
            ).unsqueeze(1)
            convolution_input = torch.cat(
                (convolution_input, validity_indicator),
                dim=1,
            )
        convolved = self.convolution(convolution_input)
        expected_time = current_sequence.shape[1]
        if convolved.shape[2] != expected_time:
            raise RuntimeError(
                "Residual temporal convolution changed time length; "
                f"expected {expected_time}, received {convolved.shape[2]}."
            )
        hidden = self.dropout(
            self.hidden_normalization(
                self.activation(convolved.transpose(1, 2))
            )
        )
        return apply_query_mask(self.projection(hidden), time_mask)


class PhysioResidualConvBlock(nn.Module):
    """Model physiology time context with serial mask-safe residual Conv1D.

    Args:
        input_dim: Positive input and output feature dimension ``F``.
        hidden_dim: Positive convolution hidden dimension. Defaults to
            ``input_dim``.
        kernel_size: Positive odd temporal kernel size shared by all layers.
        dilations: Non-empty ordered sequence of unique positive dilation
            integers. Layers execute serially in this exact order.
        dropout: Dropout probability in the inclusive interval ``[0, 1]``.
        residual_scale_init: Finite non-negative initial value for every
            independent learnable residual scale.
        append_validity_indicator: Whether every Conv1D receives a floating
            validity channel alongside the learned features.

    Raises:
        TypeError: If configuration types are invalid.
        ValueError: If dimensions, kernel, dilations, dropout, or residual
            scale violate their documented ranges.

    Inputs are fused features on an explicit common timeline. The module never
    resamples, pools, fuses channels, or infers validity from values. Each
    Conv1D receives ``[B, F(+1), T]``, uses stride one and same-length zero
    padding, and operates only along the final time dimension.

    Output validity at time ``t`` is exactly the input mask at ``t``. Missing
    neighbors enter convolution as zero features; the optional indicator lets
    the network distinguish valid observed zero from missing zero fill. It
    does not expand or erode the mask and is always derived from the original
    input mask for every layer. The module performs no missing-value
    interpolation, and its output mask does not claim that every point in a
    local receptive field is present.

    A layer with dilation ``d`` has receptive field
    ``1 + d * (kernel_size - 1)``. Because layers are serial with no stride,
    the theoretical stack receptive field is
    ``1 + sum(dilations) * (kernel_size - 1)``. The default
    ``kernel_size=3, dilations=(1,2,4)`` therefore has receptive field 15.

    Checkpoint extra state validates all construction semantics, including
    dilation order and ``residual_scale_init``, but never overwrites the
    existing constructor configuration.
    """

    _EXTRA_STATE_VERSION = 1

    def __init__(
        self,
        input_dim: int,
        *,
        hidden_dim: int | None = None,
        kernel_size: int = 3,
        dilations: Sequence[int] = (1, 2, 4),
        dropout: float = 0.1,
        residual_scale_init: float = 0.1,
        append_validity_indicator: bool = True,
    ) -> None:
        super().__init__()
        self._validate_positive_integer(input_dim, name="input_dim")
        if hidden_dim is None:
            resolved_hidden_dim = input_dim
        else:
            self._validate_positive_integer(hidden_dim, name="hidden_dim")
            resolved_hidden_dim = hidden_dim
        self._validate_positive_integer(kernel_size, name="kernel_size")
        if kernel_size % 2 == 0:
            raise ValueError(
                f"kernel_size must be odd; received {kernel_size}."
            )
        resolved_dilations = self._validate_dilations(dilations)
        dropout_value = self._validate_probability(dropout, name="dropout")
        residual_scale_value = self._validate_nonnegative_real(
            residual_scale_init,
            name="residual_scale_init",
        )
        if not isinstance(append_validity_indicator, bool):
            raise TypeError("append_validity_indicator must be boolean.")

        self.input_dim = input_dim
        self.hidden_dim = resolved_hidden_dim
        self.kernel_size = kernel_size
        self.dilations = resolved_dilations
        self.dropout = dropout_value
        self.residual_scale_init = residual_scale_value
        self.append_validity_indicator = append_validity_indicator
        self.layers = nn.ModuleList(
            [
                _ResidualDilationLayer(
                    input_dim,
                    resolved_hidden_dim,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout_value,
                    append_validity_indicator=append_validity_indicator,
                )
                for dilation in resolved_dilations
            ]
        )
        self.residual_scales = nn.Parameter(
            torch.full(
                (len(resolved_dilations),),
                residual_scale_value,
                dtype=torch.get_default_dtype(),
            )
        )

    @staticmethod
    def _validate_positive_integer(value: int, *, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer; received {value!r}.")
        if value <= 0:
            raise ValueError(f"{name} must be > 0; received {value}.")

    @classmethod
    def _validate_dilations(cls, dilations: object) -> tuple[int, ...]:
        if isinstance(dilations, (str, bytes)) or not isinstance(
            dilations,
            Sequence,
        ):
            raise TypeError("dilations must be a non-string Sequence.")
        if len(dilations) == 0:
            raise ValueError("dilations must contain at least one value.")
        resolved: list[int] = []
        for index, dilation in enumerate(dilations):
            cls._validate_positive_integer(
                dilation,
                name=f"dilations[{index}]",
            )
            resolved.append(dilation)
        if len(set(resolved)) != len(resolved):
            raise ValueError(
                f"dilations must not contain duplicates; received {resolved}."
            )
        return tuple(resolved)

    @staticmethod
    def _validate_probability(value: float, *, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number; received {value!r}.")
        numeric = float(value)
        if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
            raise ValueError(f"{name} must be finite and in [0, 1].")
        return numeric

    @staticmethod
    def _validate_nonnegative_real(value: float, *, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number; received {value!r}.")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0.0:
            raise ValueError(f"{name} must be finite and >= 0.")
        return numeric

    def _configuration_fingerprint(self) -> tuple[object, ...]:
        return (
            self._EXTRA_STATE_VERSION,
            self.input_dim,
            self.hidden_dim,
            self.kernel_size,
            self.dilations,
            self.dropout,
            self.residual_scale_init,
            self.append_validity_indicator,
        )

    def get_extra_state(self) -> dict[str, object]:
        """Return architecture configuration for strict state validation.

        Returns:
            Mapping containing dimensions, ordered dilations, dropout,
            residual initialization contract, and indicator configuration.
            It contains no input tensors, paths, or learned features.
        """
        (
            version,
            input_dim,
            hidden_dim,
            kernel_size,
            dilations,
            dropout,
            residual_scale_init,
            append_validity_indicator,
        ) = self._configuration_fingerprint()
        return {
            "version": version,
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "kernel_size": kernel_size,
            "dilations": dilations,
            "dropout": dropout,
            "residual_scale_init": residual_scale_init,
            "append_validity_indicator": append_validity_indicator,
        }

    def set_extra_state(self, state: object) -> None:
        """Validate loaded state against the existing constructor.

        Args:
            state: Extra state emitted by :meth:`get_extra_state`.

        Returns:
            ``None``. Existing architecture configuration is unchanged.

        Raises:
            RuntimeError: If any fingerprinted configuration value differs.
        """
        if not isinstance(state, Mapping):
            raise RuntimeError(
                "PhysioResidualConvBlock extra state must be a mapping."
            )
        if dict(state) != self.get_extra_state():
            raise RuntimeError(
                "PhysioResidualConvBlock state configuration does not match "
                "the constructed architecture."
            )

    def _validate_parameter_compatibility(self, physio_sequence: Tensor) -> None:
        parameters = tuple(self.parameters())
        if not parameters:
            raise RuntimeError(
                "PhysioResidualConvBlock unexpectedly has no parameters."
            )
        for parameter in parameters:
            if parameter.device != physio_sequence.device:
                raise ValueError(
                    "PhysioResidualConvBlock parameters and physio_sequence "
                    "must share a device."
                )
            if parameter.dtype != physio_sequence.dtype:
                raise ValueError(
                    "PhysioResidualConvBlock parameters and physio_sequence "
                    f"must share dtype; received {parameter.dtype} and "
                    f"{physio_sequence.dtype}."
                )

    def forward(
        self,
        physio_sequence: Tensor,
        physio_time_mask: Tensor,
    ) -> PhysioResidualConvOutput:
        """Apply serial dilated residual Conv1D while preserving time validity.

        Args:
            physio_sequence: Floating tensor ``[B, T, input_dim]``.
            physio_time_mask: Boolean tensor ``[B, T]`` with ``True=valid``.

        Returns:
            :class:`PhysioResidualConvOutput` containing sequence
            ``[B, T, input_dim]``, an unchanged-value bool time mask
            ``[B, T]``, and sample validity ``[B]``. Invalid positions and
            fully missing samples contain exact finite zeros.

        Raises:
            TypeError: If sequence or mask types/dtypes are invalid.
            ValueError: If shapes, devices, parameter compatibility, or
                effective-value finiteness violate the contract.
            RuntimeError: If a same-length layer changes ``T`` or produces
                NaN/Inf.

        Invalid placeholders are replaced with zero using ``torch.where``
        before any normalization or convolution. Inputs are not modified,
        detached, moved to CPU, or converted to NumPy.
        """
        if not isinstance(physio_sequence, Tensor):
            raise TypeError("physio_sequence must be a Tensor.")
        if physio_sequence.ndim != 3:
            raise ValueError(
                "physio_sequence must have exact shape [B, T, F]; "
                f"received {tuple(physio_sequence.shape)}."
            )
        if not physio_sequence.is_floating_point():
            raise TypeError(
                "physio_sequence must be floating point; "
                f"received {physio_sequence.dtype}."
            )
        batch_size, time_steps, hidden_dim = physio_sequence.shape
        if batch_size <= 0:
            raise ValueError("physio_sequence batch size B must be > 0.")
        if time_steps <= 0:
            raise ValueError("physio_sequence time size T must be > 0.")
        if hidden_dim != self.input_dim:
            raise ValueError(
                "physio_sequence hidden size must match input_dim; "
                f"expected {self.input_dim}, received {hidden_dim}."
            )
        if not isinstance(physio_time_mask, Tensor):
            raise TypeError("physio_time_mask must be a Tensor.")
        if physio_time_mask.dtype != torch.bool:
            raise TypeError(
                "physio_time_mask must have dtype torch.bool with True meaning "
                f"valid; received {physio_time_mask.dtype}."
            )
        expected_mask_shape = (batch_size, time_steps)
        if physio_time_mask.ndim != 2 or tuple(
            physio_time_mask.shape
        ) != expected_mask_shape:
            raise ValueError(
                "physio_time_mask must have exact shape "
                f"{expected_mask_shape}; received {tuple(physio_time_mask.shape)}."
            )
        if physio_time_mask.device != physio_sequence.device:
            raise ValueError(
                "physio_time_mask and physio_sequence must share a device."
            )
        self._validate_parameter_compatibility(physio_sequence)
        if not bool(torch.isfinite(physio_sequence[physio_time_mask]).all()):
            raise ValueError(
                "physio_sequence at valid positions must contain only finite values."
            )

        current_sequence = torch.where(
            physio_time_mask.unsqueeze(-1),
            physio_sequence,
            torch.zeros_like(physio_sequence),
        )
        for layer_index, layer in enumerate(self.layers):
            residual_update = layer(
                current_sequence,
                physio_time_mask,
                append_validity_indicator=self.append_validity_indicator,
            )
            current_sequence = apply_query_mask(
                current_sequence
                + self.residual_scales[layer_index] * residual_update,
                physio_time_mask,
            )
        if tuple(current_sequence.shape) != tuple(physio_sequence.shape):
            raise RuntimeError(
                "PhysioResidualConvBlock output shape mismatch; "
                f"expected {tuple(physio_sequence.shape)}, received "
                f"{tuple(current_sequence.shape)}."
            )
        if not bool(torch.isfinite(current_sequence).all()):
            raise RuntimeError("PhysioResidualConvBlock produced NaN or Inf.")
        output_mask = physio_time_mask.clone()
        return PhysioResidualConvOutput(
            physio_sequence=current_sequence,
            physio_time_mask=output_mask,
            sample_valid=output_mask.any(dim=1),
        )


__all__ = ["PhysioResidualConvBlock", "PhysioResidualConvOutput"]
