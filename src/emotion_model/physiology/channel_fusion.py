"""Missing-channel-aware attention fusion on a shared physiology timeline."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emotion_model.common.masking import apply_query_mask, safe_masked_softmax
from emotion_model.physiology.channel_metadata import PhysioChannelSpec


@dataclass(frozen=True)
class PhysioChannelFusionOutput:
    """Outputs from missing-channel-aware per-time fusion.

    Attributes:
        physio_sequence: Floating tensor ``[B, T, fusion_dim]``. Invalid time
            positions are finite exact zeros.
        physio_time_mask: Boolean tensor ``[B, T]`` with ``True=valid``.
        channel_attention_weights: Floating tensor ``[B, T, C]``. Invalid
            channels have exact zero weight; valid-channel weights sum to one.
        channel_coverage: Floating tensor ``[B, T, 1]`` equal to the observable
            valid-channel count divided by ``C``. It is an availability
            fraction, not a quality or reliability score.
        channel_available_mask: Boolean tensor ``[B, C]`` indicating whether
            each channel has at least one valid time point.
        sample_valid: Boolean tensor ``[B]`` indicating whether each sample
            has at least one valid channel-time position.
        channel_names: Immutable tuple of length ``C`` in construction order.
    """

    physio_sequence: Tensor
    physio_time_mask: Tensor
    channel_attention_weights: Tensor
    channel_coverage: Tensor
    channel_available_mask: Tensor
    sample_valid: Tensor
    channel_names: tuple[str, ...]


class PhysioChannelFusion(nn.Module):
    """Fuse independent channel features at each common-timeline position.

    Args:
        channel_specs: Non-empty ordered sequence of explicit channel
            semantics. Names must be unique and are never sorted or inferred.
        channel_dim: Positive input feature dimension ``D`` per channel.
        fusion_dim: Positive output sequence dimension ``F``.
        attention_hidden_dim: Positive hidden dimension of the shared
            per-channel attention scorer. Defaults to ``max(F // 2, 1)``.
        refinement_hidden_dim: Positive hidden dimension of the coverage-aware
            refinement MLP. Defaults to ``max(F, 1)``.
        dropout: Dropout probability in the inclusive interval ``[0, 1]``.
        residual_scale_init: Finite non-negative initial value of the
            learnable scalar multiplying refinement.

    Raises:
        TypeError: If configuration types are invalid.
        ValueError: If dimensions, channel names, dropout, or residual scale
            violate their documented ranges.

    Inputs are already aligned to an explicit common latent timeline. This
    module does not resample, convolve, pool time, or assume equal native
    sampling rates. It independently projects each channel and uses a shared
    scorer to produce comparable attention logits at each time point.

    Declared channel names and order are checked exactly, but numeric tensors
    do not carry physical semantics. The caller remains responsible for
    placing values in the columns identified by the declared names; swapping
    numeric columns while falsely retaining the expected names is not
    inferable from values alone.

    Checkpoint extra state validates complete construction-time channel
    semantics, order, and architecture without overwriting constructor
    configuration. ``residual_scale_init`` is not fingerprinted because the
    current learned scalar value is stored as a regular parameter.
    """

    _EXTRA_STATE_VERSION = 1

    def __init__(
        self,
        channel_specs: Sequence[PhysioChannelSpec],
        channel_dim: int,
        fusion_dim: int,
        *,
        attention_hidden_dim: int | None = None,
        refinement_hidden_dim: int | None = None,
        dropout: float = 0.1,
        residual_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        specs = self._validate_channel_specs(channel_specs)
        self._validate_positive_integer(channel_dim, name="channel_dim")
        self._validate_positive_integer(fusion_dim, name="fusion_dim")
        if attention_hidden_dim is None:
            resolved_attention_hidden_dim = max(fusion_dim // 2, 1)
        else:
            self._validate_positive_integer(
                attention_hidden_dim,
                name="attention_hidden_dim",
            )
            resolved_attention_hidden_dim = attention_hidden_dim
        if refinement_hidden_dim is None:
            resolved_refinement_hidden_dim = max(fusion_dim, 1)
        else:
            self._validate_positive_integer(
                refinement_hidden_dim,
                name="refinement_hidden_dim",
            )
            resolved_refinement_hidden_dim = refinement_hidden_dim
        dropout_value = self._validate_probability(dropout, name="dropout")
        residual_scale_value = self._validate_nonnegative_real(
            residual_scale_init,
            name="residual_scale_init",
        )

        self.channel_specs = specs
        self.channel_names = tuple(spec.name for spec in specs)
        self.num_channels = len(specs)
        self.channel_dim = channel_dim
        self.fusion_dim = fusion_dim
        self.attention_hidden_dim = resolved_attention_hidden_dim
        self.refinement_hidden_dim = resolved_refinement_hidden_dim
        self.dropout = dropout_value

        self.channel_projectors = nn.ModuleList()
        for _ in specs:
            input_normalization: nn.Module
            if channel_dim == 1:
                input_normalization = nn.Identity()
            else:
                input_normalization = nn.LayerNorm(channel_dim)
            self.channel_projectors.append(
                nn.Sequential(
                    input_normalization,
                    nn.Linear(channel_dim, fusion_dim),
                    nn.GELU(),
                    nn.Dropout(dropout_value),
                )
            )

        scorer_normalization: nn.Module
        if fusion_dim == 1:
            scorer_normalization = nn.Identity()
        else:
            scorer_normalization = nn.LayerNorm(fusion_dim)
        self.attention_scorer = nn.Sequential(
            scorer_normalization,
            nn.Linear(fusion_dim, resolved_attention_hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout_value),
            nn.Linear(resolved_attention_hidden_dim, 1),
        )
        refinement_input_dim = fusion_dim + 1
        self.refinement = nn.Sequential(
            nn.LayerNorm(refinement_input_dim),
            nn.Linear(refinement_input_dim, resolved_refinement_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_value),
            nn.Linear(resolved_refinement_hidden_dim, fusion_dim),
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
            self.fusion_dim,
            self.attention_hidden_dim,
            self.refinement_hidden_dim,
            self.dropout,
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
            A mapping containing no input tensors, paths, or learned features.
            It validates but does not restore constructor configuration.
        """
        (
            version,
            channel_dim,
            fusion_dim,
            attention_hidden_dim,
            refinement_hidden_dim,
            dropout,
            channel_specs,
        ) = self._configuration_fingerprint()
        return {
            "version": version,
            "channel_dim": channel_dim,
            "fusion_dim": fusion_dim,
            "attention_hidden_dim": attention_hidden_dim,
            "refinement_hidden_dim": refinement_hidden_dim,
            "dropout": dropout,
            "channel_specs": channel_specs,
        }

    def set_extra_state(self, state: object) -> None:
        """Validate loaded extra state against the existing constructor.

        Args:
            state: Extra state emitted by :meth:`get_extra_state`.

        Returns:
            ``None``. Existing architecture and channel specs are unchanged.

        Raises:
            RuntimeError: If architecture or ordered channel semantics differ.
        """
        if not isinstance(state, Mapping):
            raise RuntimeError("PhysioChannelFusion extra state must be a mapping.")
        if dict(state) != self.get_extra_state():
            raise RuntimeError(
                "PhysioChannelFusion state configuration does not match the "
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
            raise RuntimeError("PhysioChannelFusion unexpectedly has no parameters.")
        for parameter in parameters:
            if parameter.device != channel_features.device:
                raise ValueError(
                    "PhysioChannelFusion parameters and channel_features "
                    "must share a device."
                )
            if parameter.dtype != channel_features.dtype:
                raise ValueError(
                    "PhysioChannelFusion parameters and channel_features must "
                    f"share dtype; received {parameter.dtype} and "
                    f"{channel_features.dtype}."
                )

    def forward(
        self,
        channel_features: Tensor,
        channel_time_mask: Tensor,
        *,
        channel_names: Sequence[str],
    ) -> PhysioChannelFusionOutput:
        """Fuse channels independently at every common time position.

        Args:
            channel_features: Floating tensor ``[B, C, T, channel_dim]``.
            channel_time_mask: Boolean tensor ``[B, C, T]`` with
                ``True=valid``.
            channel_names: Non-string sequence of length ``C`` exactly
                matching configured channel names and order.

        Returns:
            :class:`PhysioChannelFusionOutput` with sequence
            ``[B, T, fusion_dim]``, time mask ``[B, T]``, channel weights
            ``[B, T, C]``, observable coverage ``[B, T, 1]``, channel
            availability ``[B, C]``, sample validity ``[B]``, and names.
            A time point with no valid channel returns exact finite zeros for
            its weights, coverage, and sequence.

        Raises:
            TypeError: If feature, mask, or name types/dtypes are invalid.
            ValueError: If shapes, names, devices, parameter compatibility, or
                effective-value finiteness violate the contract.
            RuntimeError: If internal output shapes disagree or finite input
                produces NaN/Inf.

        Invalid placeholders are replaced using ``torch.where`` before any
        projection, normalization, or attention. Inputs are not modified,
        detached, moved to CPU, or converted to NumPy.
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
        if channels <= 0:
            raise ValueError("channel_features channel size C must be > 0.")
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
        projected_channels: list[Tensor] = []
        for channel_index, projector in enumerate(self.channel_projectors):
            channel_mask = channel_time_mask[:, channel_index, :]
            projected = projector(safe_features[:, channel_index, :, :])
            projected_channels.append(
                torch.where(
                    channel_mask.unsqueeze(-1),
                    projected,
                    torch.zeros_like(projected),
                )
            )
        projected_features = torch.stack(projected_channels, dim=1)
        expected_projected_shape = (
            batch_size,
            channels,
            time_steps,
            self.fusion_dim,
        )
        if tuple(projected_features.shape) != expected_projected_shape:
            raise RuntimeError(
                "Projected channel feature shape mismatch; expected "
                f"{expected_projected_shape}, received "
                f"{tuple(projected_features.shape)}."
            )

        channel_logits = self.attention_scorer(projected_features).squeeze(-1)
        channel_logits_bt = channel_logits.permute(0, 2, 1).contiguous()
        attention_mask = channel_time_mask.permute(0, 2, 1).contiguous()
        channel_attention_weights = safe_masked_softmax(
            channel_logits_bt,
            attention_mask,
            dim=2,
        )
        projected_bt = projected_features.permute(0, 2, 1, 3)
        fused_base = (
            channel_attention_weights.unsqueeze(-1) * projected_bt
        ).sum(dim=2)
        channel_coverage = (
            attention_mask.sum(dim=2, keepdim=True).to(dtype=channel_features.dtype)
            / float(channels)
        )

        refinement_input = torch.cat((fused_base, channel_coverage), dim=-1)
        refinement = self.refinement(refinement_input)
        physio_time_mask = channel_time_mask.any(dim=1)
        physio_sequence = apply_query_mask(
            fused_base + self.residual_scale * refinement,
            physio_time_mask,
        )
        channel_available_mask = channel_time_mask.any(dim=2)
        sample_valid = physio_time_mask.any(dim=1)
        if not bool(torch.isfinite(channel_attention_weights).all()):
            raise RuntimeError("PhysioChannelFusion produced non-finite weights.")
        if not bool(torch.isfinite(channel_coverage).all()):
            raise RuntimeError("PhysioChannelFusion produced non-finite coverage.")
        if not bool(torch.isfinite(physio_sequence).all()):
            raise RuntimeError("PhysioChannelFusion produced non-finite sequence.")

        return PhysioChannelFusionOutput(
            physio_sequence=physio_sequence,
            physio_time_mask=physio_time_mask,
            channel_attention_weights=channel_attention_weights,
            channel_coverage=channel_coverage,
            channel_available_mask=channel_available_mask,
            sample_valid=sample_valid,
            channel_names=self.channel_names,
        )


__all__ = ["PhysioChannelFusion", "PhysioChannelFusionOutput"]
