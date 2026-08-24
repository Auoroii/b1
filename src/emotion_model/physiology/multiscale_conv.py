"""Independent multi-scale temporal convolutions for physiology channels."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emotion_model.physiology.channel_metadata import PhysioChannelSpec


@dataclass(frozen=True)
class MultiScalePhysioConvOutput:
    """Outputs from independent per-channel temporal convolution blocks.

    Attributes:
        channel_features: Floating tensor ``[B, C, T, D]``. Positions where
            ``channel_time_mask`` is ``False`` are finite exact zeros.
        channel_time_mask: Boolean tensor ``[B, C, T]`` with ``True=valid``.
            It is identical in value to the input mask.
        channel_available_mask: Boolean tensor ``[B, C]`` indicating whether
            each channel has at least one valid time point.
        sample_valid: Boolean tensor ``[B]`` indicating whether each sample
            has at least one valid channel-time position.
        channel_names: Immutable tuple of length ``C`` in construction order.
    """

    channel_features: Tensor
    channel_time_mask: Tensor
    channel_available_mask: Tensor
    sample_valid: Tensor
    channel_names: tuple[str, ...]


class _ScaleBranch(nn.Module):
    """One private same-length temporal convolution branch."""

    def __init__(
        self,
        input_dim: int,
        branch_dim: int,
        *,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.convolution = nn.Conv1d(
            input_dim,
            branch_dim,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            dilation=dilation,
        )
        self.activation = nn.GELU()
        self.normalization: nn.Module
        if branch_dim == 1:
            self.normalization = nn.Identity()
        else:
            self.normalization = nn.LayerNorm(branch_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: Tensor, valid_mask: Tensor) -> Tensor:
        """Apply this branch to ``[B, Din, T]`` and return ``[B, T, Db]``."""
        convolved = self.convolution(features)
        expected_time = valid_mask.shape[1]
        if convolved.shape[2] != expected_time:
            raise RuntimeError(
                "Multi-scale convolution changed time length; "
                f"expected {expected_time}, received {convolved.shape[2]}."
            )
        branch_output = self.dropout(
            self.normalization(self.activation(convolved.transpose(1, 2)))
        )
        return torch.where(
            valid_mask.unsqueeze(-1),
            branch_output,
            torch.zeros_like(branch_output),
        )


class _ChannelMultiScaleBlock(nn.Module):
    """One private channel-specific collection of independent scale branches."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        branch_dim: int,
        scales: tuple[tuple[int, int], ...],
        *,
        dropout: float,
    ) -> None:
        super().__init__()
        self.scale_branches = nn.ModuleList(
            [
                _ScaleBranch(
                    input_dim,
                    branch_dim,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
                for kernel_size, dilation in scales
            ]
        )
        fusion_input_dim = len(scales) * branch_dim
        fusion_normalization: nn.Module
        if fusion_input_dim == 1:
            fusion_normalization = nn.Identity()
        else:
            fusion_normalization = nn.LayerNorm(fusion_input_dim)
        self.fusion = nn.Sequential(
            fusion_normalization,
            nn.Linear(fusion_input_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        convolution_input: Tensor,
        valid_mask: Tensor,
    ) -> Tensor:
        """Return a residual feature ``[B, T, D]`` for one channel."""
        scale_outputs = [
            branch(convolution_input, valid_mask)
            for branch in self.scale_branches
        ]
        concatenated = torch.cat(scale_outputs, dim=-1)
        residual = self.fusion(concatenated)
        return torch.where(
            valid_mask.unsqueeze(-1),
            residual,
            torch.zeros_like(residual),
        )


class MultiScalePhysioConv(nn.Module):
    """Apply independent multi-scale temporal convolutions to each channel.

    Args:
        channel_specs: Non-empty ordered sequence of explicit channel
            semantics. Names must be unique; order is preserved.
        channel_dim: Positive input and output feature dimension ``D``.
        branch_dim: Positive feature dimension per convolution scale. Defaults
            to ``max(channel_dim // 2, 1)``.
        scales: Non-empty sequence of unique ``(kernel_size, dilation)`` pairs.
            Kernels must be positive and odd; dilations must be positive.
        dropout: Dropout probability in the inclusive interval ``[0, 1]``.
        residual_scale_init: Finite non-negative initial value of the shared,
            learnable scalar multiplying every channel residual.
        append_validity_indicator: Whether each Conv1D receives a floating
            validity channel in addition to the ``D`` learned features.

    Raises:
        TypeError: If configuration types are invalid.
        ValueError: If dimensions, scales, names, dropout, or the residual
            scale violate the documented ranges.

    Inputs already occupy a caller-defined common latent timeline; this module
    never resamples, pools, or assumes equal native sensor rates. Each channel
    has its own parameters, and Conv1D operates only along time in
    ``[B, D(+1), T]`` format with stride one and same-length zero padding.

    Output validity at time ``t`` is determined only by the input mask at the
    same channel and center time. Missing neighbors enter the receptive field
    as zero features. When enabled, the validity indicator distinguishes a
    valid observed zero from a missing zero placeholder. It does not expand or
    erode the public mask. No missing-value interpolation is performed, and
    downstream modules must continue to use the returned mask.

    Checkpoint extra state validates the complete construction-time channel
    semantics, order, and architectural configuration but never overwrites
    constructor arguments.
    """

    _EXTRA_STATE_VERSION = 1

    def __init__(
        self,
        channel_specs: Sequence[PhysioChannelSpec],
        channel_dim: int,
        *,
        branch_dim: int | None = None,
        scales: Sequence[tuple[int, int]] = ((3, 1), (5, 1), (3, 3)),
        dropout: float = 0.1,
        residual_scale_init: float = 0.1,
        append_validity_indicator: bool = True,
    ) -> None:
        super().__init__()
        specs = self._validate_channel_specs(channel_specs)
        self._validate_positive_integer(channel_dim, name="channel_dim")
        if branch_dim is None:
            resolved_branch_dim = max(channel_dim // 2, 1)
        else:
            self._validate_positive_integer(branch_dim, name="branch_dim")
            resolved_branch_dim = branch_dim
        resolved_scales = self._validate_scales(scales)
        dropout_value = self._validate_probability(dropout, name="dropout")
        residual_scale_value = self._validate_nonnegative_real(
            residual_scale_init,
            name="residual_scale_init",
        )
        if not isinstance(append_validity_indicator, bool):
            raise TypeError("append_validity_indicator must be boolean.")

        self.channel_specs = specs
        self.channel_names = tuple(spec.name for spec in specs)
        self.num_channels = len(specs)
        self.channel_dim = channel_dim
        self.branch_dim = resolved_branch_dim
        self.scales = resolved_scales
        self.dropout = dropout_value
        self.append_validity_indicator = append_validity_indicator
        convolution_input_dim = channel_dim + int(append_validity_indicator)
        self.channel_blocks = nn.ModuleList(
            [
                _ChannelMultiScaleBlock(
                    convolution_input_dim,
                    channel_dim,
                    resolved_branch_dim,
                    resolved_scales,
                    dropout=dropout_value,
                )
                for _ in specs
            ]
        )
        self.residual_scale = nn.Parameter(
            torch.tensor(residual_scale_value, dtype=torch.get_default_dtype())
        )

    @staticmethod
    def _validate_channel_specs(
        channel_specs: object,
    ) -> tuple[PhysioChannelSpec, ...]:
        if isinstance(channel_specs, (str, bytes)) or not isinstance(
            channel_specs,
            Sequence,
        ):
            raise TypeError("channel_specs must be a non-string Sequence.")
        if len(channel_specs) == 0:
            raise ValueError("channel_specs must contain at least one channel.")
        specs: list[PhysioChannelSpec] = []
        for index, spec in enumerate(channel_specs):
            if not isinstance(spec, PhysioChannelSpec):
                raise TypeError(
                    "channel_specs must contain only PhysioChannelSpec; "
                    f"item {index} is {type(spec).__name__}."
                )
            specs.append(spec)
        names = tuple(spec.name for spec in specs)
        if len(set(names)) != len(names):
            raise ValueError(f"channel_specs names must be unique; received {names}.")
        return tuple(specs)

    @staticmethod
    def _validate_positive_integer(value: int, *, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer; received {value!r}.")
        if value <= 0:
            raise ValueError(f"{name} must be > 0; received {value}.")

    @classmethod
    def _validate_scales(
        cls,
        scales: object,
    ) -> tuple[tuple[int, int], ...]:
        if isinstance(scales, (str, bytes)) or not isinstance(scales, Sequence):
            raise TypeError("scales must be a non-string Sequence.")
        if len(scales) == 0:
            raise ValueError("scales must contain at least one pair.")
        resolved: list[tuple[int, int]] = []
        for index, scale in enumerate(scales):
            if not isinstance(scale, tuple) or len(scale) != 2:
                raise TypeError(
                    f"scales[{index}] must be a tuple of exactly two integers."
                )
            kernel_size, dilation = scale
            cls._validate_positive_integer(
                kernel_size,
                name=f"scales[{index}].kernel_size",
            )
            cls._validate_positive_integer(
                dilation,
                name=f"scales[{index}].dilation",
            )
            if kernel_size % 2 == 0:
                raise ValueError(
                    f"scales[{index}].kernel_size must be odd; "
                    f"received {kernel_size}."
                )
            resolved.append((kernel_size, dilation))
        if len(set(resolved)) != len(resolved):
            raise ValueError(f"scales must not contain duplicates; received {resolved}.")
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
            self.channel_dim,
            self.branch_dim,
            self.scales,
            self.dropout,
            self.append_validity_indicator,
            tuple(
                (
                    spec.name,
                    spec.signal_kind.value,
                    spec.native_sample_rate_hz,
                    spec.unit,
                    spec.description,
                )
                for spec in self.channel_specs
            ),
        )

    def get_extra_state(self) -> dict[str, object]:
        """Return architecture and ordered channel semantics for validation.

        Returns:
            A mapping containing no input tensors, local paths, or learned
            features. It validates rather than restores constructor settings.
        """
        (
            version,
            channel_dim,
            branch_dim,
            scales,
            dropout,
            append_validity_indicator,
            channel_specs,
        ) = self._configuration_fingerprint()
        return {
            "version": version,
            "channel_dim": channel_dim,
            "branch_dim": branch_dim,
            "scales": scales,
            "dropout": dropout,
            "append_validity_indicator": append_validity_indicator,
            "channel_specs": channel_specs,
        }

    def set_extra_state(self, state: object) -> None:
        """Validate loaded extra state against the existing constructor.

        Args:
            state: Extra state emitted by :meth:`get_extra_state`.

        Returns:
            ``None``. Existing channel specs and architecture are unchanged.

        Raises:
            RuntimeError: If fields, architecture, or channel semantics differ.
        """
        if not isinstance(state, Mapping):
            raise RuntimeError("MultiScalePhysioConv extra state must be a mapping.")
        if dict(state) != self.get_extra_state():
            raise RuntimeError(
                "MultiScalePhysioConv state configuration does not match the "
                "constructed architecture, channel specs, or channel order."
            )

    def _validate_channel_names(self, channel_names: Sequence[str]) -> None:
        if isinstance(channel_names, (str, bytes)) or not isinstance(
            channel_names,
            Sequence,
        ):
            raise TypeError("channel_names must be a non-string Sequence.")
        if len(channel_names) != self.num_channels:
            raise ValueError(
                "channel_names length must match configured channels; "
                f"expected {self.num_channels}, received {len(channel_names)}."
            )
        for index, name in enumerate(channel_names):
            if not isinstance(name, str):
                raise TypeError(f"channel_names[{index}] must be a string.")
            if not name.strip():
                raise ValueError(f"channel_names[{index}] must be non-empty.")
        supplied_names = tuple(channel_names)
        if len(set(supplied_names)) != len(supplied_names):
            raise ValueError(
                f"channel_names must not contain duplicates; received {supplied_names}."
            )
        if supplied_names != self.channel_names:
            raise ValueError(
                "channel_names order must exactly match construction order; "
                f"expected {self.channel_names}, received {supplied_names}."
            )

    def _validate_parameter_compatibility(self, channel_features: Tensor) -> None:
        parameters = tuple(self.parameters())
        if not parameters:
            raise RuntimeError("MultiScalePhysioConv unexpectedly has no parameters.")
        for parameter in parameters:
            if parameter.device != channel_features.device:
                raise ValueError(
                    "MultiScalePhysioConv parameters and channel_features "
                    "must share a device."
                )
            if parameter.dtype != channel_features.dtype:
                raise ValueError(
                    "MultiScalePhysioConv parameters and channel_features "
                    f"must share dtype; received {parameter.dtype} and "
                    f"{channel_features.dtype}."
                )

    def forward(
        self,
        channel_features: Tensor,
        channel_time_mask: Tensor,
        *,
        channel_names: Sequence[str],
    ) -> MultiScalePhysioConvOutput:
        """Apply per-channel multi-scale Conv1D on a common latent timeline.

        Args:
            channel_features: Floating tensor ``[B, C, T, D]`` from a channel
                embedding stage.
            channel_time_mask: Boolean tensor ``[B, C, T]`` where
                ``True=valid``.
            channel_names: Non-string sequence of length ``C`` exactly
                matching the configured names and order.

        Returns:
            :class:`MultiScalePhysioConvOutput` containing same-length features
            ``[B, C, T, D]``, an unchanged boolean validity mask
            ``[B, C, T]``, availability ``[B, C]``, sample validity ``[B]``,
            and configured channel names. Every invalid output is exact zero;
            fully missing channels and samples remain explicitly invalid.

        Raises:
            TypeError: If feature, mask, or name types/dtypes are invalid.
            ValueError: If shapes, names, devices, parameter compatibility, or
                effective-value finiteness violate the contract.
            RuntimeError: If a configured same-length convolution unexpectedly
                changes ``T`` or produces NaN/Inf.

        Invalid input placeholders are replaced using ``torch.where`` before
        any convolution or normalization. Inputs are not modified, detached,
        moved to CPU, or converted to NumPy.
        """
        if not isinstance(channel_features, Tensor):
            raise TypeError("channel_features must be a Tensor.")
        if channel_features.ndim != 4:
            raise ValueError(
                "channel_features must have exact shape [B, C, T, D]; "
                f"received {tuple(channel_features.shape)}."
            )
        if not channel_features.is_floating_point():
            raise TypeError(
                "channel_features must be floating point; "
                f"received {channel_features.dtype}."
            )
        batch_size, channels, time_steps, hidden_dim = channel_features.shape
        if batch_size <= 0:
            raise ValueError("channel_features batch size B must be > 0.")
        if time_steps <= 0:
            raise ValueError("channel_features time size T must be > 0.")
        if channels != self.num_channels:
            raise ValueError(
                "channel_features channel size must match configured channels; "
                f"expected {self.num_channels}, received {channels}."
            )
        if hidden_dim != self.channel_dim:
            raise ValueError(
                "channel_features hidden size must match channel_dim; "
                f"expected {self.channel_dim}, received {hidden_dim}."
            )
        if not isinstance(channel_time_mask, Tensor):
            raise TypeError("channel_time_mask must be a Tensor.")
        if channel_time_mask.dtype != torch.bool:
            raise TypeError(
                "channel_time_mask must have dtype torch.bool with True meaning "
                f"valid; received {channel_time_mask.dtype}."
            )
        expected_mask_shape = (batch_size, channels, time_steps)
        if channel_time_mask.ndim != 3 or tuple(
            channel_time_mask.shape
        ) != expected_mask_shape:
            raise ValueError(
                "channel_time_mask must have exact shape "
                f"{expected_mask_shape}; received {tuple(channel_time_mask.shape)}."
            )
        if channel_time_mask.device != channel_features.device:
            raise ValueError(
                "channel_time_mask and channel_features must share a device."
            )
        self._validate_channel_names(channel_names)
        self._validate_parameter_compatibility(channel_features)
        if not bool(torch.isfinite(channel_features[channel_time_mask]).all()):
            raise ValueError(
                "channel_features at valid positions must contain only finite values."
            )

        safe_features = torch.where(
            channel_time_mask.unsqueeze(-1),
            channel_features,
            torch.zeros_like(channel_features),
        )
        output_channels: list[Tensor] = []
        for channel_index, block in enumerate(self.channel_blocks):
            channel_mask = channel_time_mask[:, channel_index, :]
            safe_channel = safe_features[:, channel_index, :, :]
            convolution_input = safe_channel.transpose(1, 2)
            if self.append_validity_indicator:
                validity_indicator = channel_mask.to(
                    dtype=channel_features.dtype
                ).unsqueeze(1)
                convolution_input = torch.cat(
                    (convolution_input, validity_indicator),
                    dim=1,
                )
            residual = block(convolution_input, channel_mask)
            channel_output = safe_channel + self.residual_scale * residual
            output_channels.append(
                torch.where(
                    channel_mask.unsqueeze(-1),
                    channel_output,
                    torch.zeros_like(channel_output),
                )
            )

        output_features = torch.stack(output_channels, dim=1)
        if tuple(output_features.shape) != tuple(channel_features.shape):
            raise RuntimeError(
                "MultiScalePhysioConv output shape mismatch; "
                f"expected {tuple(channel_features.shape)}, received "
                f"{tuple(output_features.shape)}."
            )
        if not bool(torch.isfinite(output_features).all()):
            raise RuntimeError("MultiScalePhysioConv produced NaN or Inf.")
        output_mask = channel_time_mask.clone()
        channel_available_mask = output_mask.any(dim=2)
        sample_valid = channel_available_mask.any(dim=1)
        return MultiScalePhysioConvOutput(
            channel_features=output_features,
            channel_time_mask=output_mask,
            channel_available_mask=channel_available_mask,
            sample_valid=sample_valid,
            channel_names=self.channel_names,
        )


__all__ = ["MultiScalePhysioConv", "MultiScalePhysioConvOutput"]
