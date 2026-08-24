"""Independent channel embeddings on an explicit shared physiology timeline."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emotion_model.physiology.channel_metadata import PhysioChannelSpec


@dataclass(frozen=True)
class PhysioChannelEmbeddingOutput:
    """Outputs from independent physiology channel stems.

    Attributes:
        channel_features: Floating tensor with shape
            ``[B, C, T, channel_dim]``. Every invalid position is exact zero.
        channel_time_mask: Boolean tensor ``[B, C, T]`` with ``True=valid``.
        channel_available_mask: Boolean tensor ``[B, C]``; a channel is
            available when it has at least one valid time point.
        sample_valid: Boolean tensor ``[B]``; a sample is valid when at least
            one channel-time position is valid.
        channel_names: Immutable tuple of length ``C`` in construction order.
    """

    channel_features: Tensor
    channel_time_mask: Tensor
    channel_available_mask: Tensor
    sample_valid: Tensor
    channel_names: tuple[str, ...]


class PhysioChannelEmbedding(nn.Module):
    """Embed independently preprocessed channels without cross-channel mixing.

    Args:
        channel_specs: Non-empty ordered sequence of
            :class:`PhysioChannelSpec` objects with unique names. Order is
            preserved and never inferred or alphabetically sorted.
        channel_dim: Positive output dimension ``D`` for every channel stem.
        dropout: Dropout probability in the inclusive range ``[0, 1]``.
        use_channel_identity_embedding: Whether to create an independently
            learnable identity parameter with shape ``[C, D]``.

    Raises:
        TypeError: If configuration types are invalid.
        ValueError: If specs are empty, names repeat, a dimension is
            non-positive, or dropout is non-finite/out of range.

    Inputs to :meth:`forward` must already represent channels independently
    projected through explicit timestamps onto a caller-selected latent
    timeline. This module does not resample, infer signal semantics, filter,
    fuse channels, or assume their native sample rates were equal.
    Declared names and their order are checked exactly, but tensor values do
    not carry semantic metadata: the caller remains responsible for placing
    each channel's values in the column identified by its declared name.

    Each channel owns an eager stem
    ``Linear(1,D) -> GELU -> LayerNorm(D) -> Dropout``. For ``D=1``, the
    normalization is replaced by ``Identity`` so a one-element LayerNorm
    cannot erase amplitude information. No lazy or batch-normalization layer is used.
    Checkpoint state validates, but never overwrites, the construction-time
    channel semantic order.
    """

    _EXTRA_STATE_VERSION = 1

    def __init__(
        self,
        channel_specs: Sequence[PhysioChannelSpec],
        channel_dim: int,
        *,
        dropout: float = 0.1,
        use_channel_identity_embedding: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(channel_specs, Sequence):
            raise TypeError("channel_specs must be a Sequence.")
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
        self._validate_positive_integer(channel_dim, name="channel_dim")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise TypeError(f"dropout must be a real number; received {dropout!r}.")
        dropout_value = float(dropout)
        if not math.isfinite(dropout_value) or not 0.0 <= dropout_value <= 1.0:
            raise ValueError(
                f"dropout must be finite and in [0, 1]; received {dropout!r}."
            )
        if not isinstance(use_channel_identity_embedding, bool):
            raise TypeError("use_channel_identity_embedding must be boolean.")

        self.channel_specs = tuple(specs)
        self.channel_names = names
        self.num_channels = len(specs)
        self.channel_dim = channel_dim
        self.use_channel_identity_embedding = use_channel_identity_embedding
        self.channel_stems = nn.ModuleList()
        for _ in range(self.num_channels):
            normalization: nn.Module
            if channel_dim == 1:
                normalization = nn.Identity()
            else:
                normalization = nn.LayerNorm(channel_dim)
            self.channel_stems.append(
                nn.Sequential(
                    nn.Linear(1, channel_dim),
                    nn.GELU(),
                    normalization,
                    nn.Dropout(dropout_value),
                )
            )
        if use_channel_identity_embedding:
            self.channel_identity_embedding = nn.Parameter(
                torch.empty(self.num_channels, channel_dim)
            )
            nn.init.normal_(self.channel_identity_embedding, mean=0.0, std=0.02)
        else:
            self.register_parameter("channel_identity_embedding", None)

    def _configuration_fingerprint(self) -> tuple[object, ...]:
        return (
            self._EXTRA_STATE_VERSION,
            self.channel_dim,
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
        """Return the construction semantic fingerprint for state validation.

        Returns:
            Mapping containing a version, ``channel_dim``, and ordered channel
            metadata. It contains no input tensors, local paths, or learned
            features and does not replace constructor configuration.
        """
        version, channel_dim, channel_specs = self._configuration_fingerprint()
        return {
            "version": version,
            "channel_dim": channel_dim,
            "channel_specs": channel_specs,
        }

    def set_extra_state(self, state: object) -> None:
        """Validate loaded state against the existing construction contract.

        Args:
            state: Extra state emitted by :meth:`get_extra_state`.

        Returns:
            ``None``. Channel specs and their order remain those supplied to
            the constructor.

        Raises:
            RuntimeError: If fields or ordered channel semantics differ.
        """
        if not isinstance(state, Mapping):
            raise RuntimeError("PhysioChannelEmbedding extra state must be a mapping.")
        expected = self.get_extra_state()
        if dict(state) != expected:
            raise RuntimeError(
                "PhysioChannelEmbedding state channel configuration does not "
                "match the constructed channel specs, order, or dimension."
            )

    @staticmethod
    def _validate_positive_integer(value: int, *, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer; received {value!r}.")
        if value <= 0:
            raise ValueError(f"{name} must be > 0; received {value}.")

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

    @staticmethod
    def _validate_optional_mask(
        mask: Tensor | None,
        *,
        name: str,
        expected_shape: tuple[int, int],
        device: torch.device,
    ) -> None:
        if mask is None:
            return
        if not isinstance(mask, Tensor):
            raise TypeError(f"{name} must be a Tensor or None.")
        if mask.dtype != torch.bool:
            raise TypeError(
                f"{name} must have dtype torch.bool with True meaning valid; "
                f"received {mask.dtype}."
            )
        if mask.ndim != 2 or tuple(mask.shape) != expected_shape:
            raise ValueError(
                f"{name} must have exact shape {expected_shape}; "
                f"received {tuple(mask.shape)}."
            )
        if mask.device != device:
            raise ValueError(f"{name} and physio_input must be on the same device.")

    def forward(
        self,
        physio_input: Tensor,
        physio_valid_mask: Tensor,
        *,
        channel_names: Sequence[str],
        physio_time_mask: Tensor | None = None,
        physio_channel_mask: Tensor | None = None,
    ) -> PhysioChannelEmbeddingOutput:
        """Embed physiology scalars on a shared latent timeline.

        Args:
            physio_input: Floating tensor ``[B, T, C]`` already projected onto
                an explicit common latent timeline.
            physio_valid_mask: Boolean tensor ``[B, T, C]`` where ``True`` means
                the channel-time observation is valid.
            channel_names: Non-string sequence of length ``C`` exactly matching
                the configured names and order. This validates the declared
                column contract; it cannot infer the physical meaning of
                values when a caller supplies a false declaration.
            physio_time_mask: Optional boolean tensor ``[B, T]`` where
                ``True`` permits the complete time position.
            physio_channel_mask: Optional boolean tensor ``[B, C]`` where
                ``True`` permits the complete channel.

        Returns:
            :class:`PhysioChannelEmbeddingOutput` with channel features
            ``[B, C, T, D]``, valid mask ``[B, C, T]``, availability
            ``[B, C]``, sample validity ``[B]``, and configured channel names.
            Partial, entire-channel, and entire-sample missing positions are
            finite exact zeros.

        Raises:
            TypeError: If input/mask/name dtypes or types are invalid.
            ValueError: If shapes, channel order, devices, module dtype/device,
                or effective-value finiteness violate the contract.

        Effective validity is
        ``physio_valid_mask & time_mask[:, :, None] &
        channel_mask[:, None, :]`` using explicit singleton dimensions. A
        value excluded by either coarse mask may contain NaN/Inf. All excluded
        values are replaced with zero using ``torch.where`` before any stem.
        Inputs are never modified or detached.
        """
        if not isinstance(physio_input, Tensor):
            raise TypeError("physio_input must be a Tensor.")
        if physio_input.ndim != 3:
            raise ValueError(
                "physio_input must have exact shape [B, T, C]; "
                f"received {tuple(physio_input.shape)}."
            )
        if not physio_input.is_floating_point():
            raise TypeError(
                f"physio_input must be floating point; received {physio_input.dtype}."
            )
        batch_size, time_steps, channels = physio_input.shape
        if batch_size <= 0:
            raise ValueError("physio_input batch size B must be > 0.")
        if time_steps <= 0:
            raise ValueError("physio_input time size T must be > 0.")
        if channels != self.num_channels:
            raise ValueError(
                "physio_input channel size must match configured channels; "
                f"expected {self.num_channels}, received {channels}."
            )
        if not isinstance(physio_valid_mask, Tensor):
            raise TypeError("physio_valid_mask must be a Tensor.")
        if physio_valid_mask.dtype != torch.bool:
            raise TypeError(
                "physio_valid_mask must have dtype torch.bool with True meaning valid; "
                f"received {physio_valid_mask.dtype}."
            )
        if physio_valid_mask.ndim != 3 or tuple(physio_valid_mask.shape) != tuple(
            physio_input.shape
        ):
            raise ValueError(
                "physio_valid_mask must exactly match physio_input shape "
                f"{tuple(physio_input.shape)}; received "
                f"{tuple(physio_valid_mask.shape)}."
            )
        if physio_valid_mask.device != physio_input.device:
            raise ValueError(
                "physio_valid_mask and physio_input must be on the same device."
            )
        self._validate_channel_names(channel_names)
        self._validate_optional_mask(
            physio_time_mask,
            name="physio_time_mask",
            expected_shape=(batch_size, time_steps),
            device=physio_input.device,
        )
        self._validate_optional_mask(
            physio_channel_mask,
            name="physio_channel_mask",
            expected_shape=(batch_size, channels),
            device=physio_input.device,
        )
        for channel_index, stem in enumerate(self.channel_stems):
            stem_parameters = tuple(stem.parameters())
            if not stem_parameters:
                raise RuntimeError(
                    f"channel stem {channel_index} unexpectedly has no parameters."
                )
            for parameter in stem_parameters:
                if parameter.device != physio_input.device:
                    raise ValueError(
                        "PhysioChannelEmbedding parameters and physio_input "
                        "must share a device."
                    )
                if parameter.dtype != physio_input.dtype:
                    raise ValueError(
                        "PhysioChannelEmbedding parameters and physio_input "
                        f"must share dtype; received {parameter.dtype} and "
                        f"{physio_input.dtype}."
                    )
        if self.channel_identity_embedding is not None:
            if self.channel_identity_embedding.device != physio_input.device:
                raise ValueError(
                    "channel identity parameters and physio_input must share a device."
                )
            if self.channel_identity_embedding.dtype != physio_input.dtype:
                raise ValueError(
                    "channel identity parameters and physio_input must share dtype."
                )

        effective_valid = physio_valid_mask.clone()
        if physio_time_mask is not None:
            effective_valid = effective_valid & physio_time_mask.unsqueeze(-1)
        if physio_channel_mask is not None:
            effective_valid = effective_valid & physio_channel_mask.unsqueeze(1)
        if not bool(torch.isfinite(physio_input[effective_valid]).all()):
            raise ValueError(
                "physio_input at final effective-valid positions must be finite."
            )
        safe_input = torch.where(
            effective_valid,
            physio_input,
            torch.zeros_like(physio_input),
        )

        embedded_channels = [
            stem(safe_input[:, :, channel_index].unsqueeze(-1))
            for channel_index, stem in enumerate(self.channel_stems)
        ]
        channel_features = torch.stack(embedded_channels, dim=1)
        if self.channel_identity_embedding is not None:
            channel_features = channel_features + self.channel_identity_embedding.view(
                1,
                self.num_channels,
                1,
                self.channel_dim,
            )
        channel_time_mask = effective_valid.permute(0, 2, 1).contiguous()
        channel_features = torch.where(
            channel_time_mask.unsqueeze(-1),
            channel_features,
            torch.zeros_like(channel_features),
        )
        if not bool(torch.isfinite(channel_features).all()):
            raise RuntimeError("PhysioChannelEmbedding produced NaN or Inf.")
        channel_available_mask = channel_time_mask.any(dim=2)
        sample_valid = channel_available_mask.any(dim=1)
        return PhysioChannelEmbeddingOutput(
            channel_features=channel_features,
            channel_time_mask=channel_time_mask,
            channel_available_mask=channel_available_mask,
            sample_valid=sample_valid,
            channel_names=self.channel_names,
        )
