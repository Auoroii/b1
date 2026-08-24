"""Mask-safe recurrent encoding of physiology sequences."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
    pad_sequence,
)

from emotion_model.common.masking import apply_query_mask


class PhysioRecurrentType(StrEnum):
    """Supported recurrent backends for physiology temporal encoding."""

    GRU = "gru"
    LSTM = "lstm"


@dataclass(frozen=True)
class PhysioTemporalEncoderOutput:
    """Outputs from contiguous-valid-segment temporal encoding.

    Attributes:
        physio_sequence: Floating tensor ``[B, T, temporal_dim]``. Invalid
            time positions contain finite exact zeros.
        physio_time_mask: Boolean tensor ``[B, T]`` with ``True=valid``. Its
            values exactly match the input mask.
        sample_valid: Boolean tensor ``[B]`` indicating whether each sample
            contains at least one valid time position.
    """

    physio_sequence: Tensor
    physio_time_mask: Tensor
    sample_valid: Tensor


@dataclass(frozen=True)
class _SegmentMetadata:
    """Location of one non-empty contiguous valid run."""

    batch_index: int
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


def _collect_contiguous_valid_segments(
    valid_mask: Tensor,
) -> tuple[_SegmentMetadata, ...]:
    """Collect ordered ``[start, end)`` runs from a ``[B, T]`` bool mask."""
    if not isinstance(valid_mask, Tensor):
        raise TypeError("valid_mask must be a Tensor.")
    if valid_mask.dtype != torch.bool:
        raise TypeError("valid_mask must have dtype torch.bool.")
    if valid_mask.ndim != 2:
        raise ValueError(
            "valid_mask must have exact shape [B, T]; "
            f"received {tuple(valid_mask.shape)}."
        )

    segments: list[_SegmentMetadata] = []
    for batch_index in range(valid_mask.shape[0]):
        row = valid_mask[batch_index]
        boundary_padding = torch.zeros(1, dtype=torch.bool, device=row.device)
        padded = torch.cat((boundary_padding, row, boundary_padding))
        transition_indices = torch.nonzero(
            padded[1:] != padded[:-1],
            as_tuple=False,
        ).flatten()
        boundaries = [int(index) for index in transition_indices.tolist()]
        for start, end in zip(boundaries[::2], boundaries[1::2], strict=True):
            segments.append(
                _SegmentMetadata(
                    batch_index=batch_index,
                    start=start,
                    end=end,
                )
            )
    return tuple(segments)


class PhysioTemporalEncoder(nn.Module):
    """Encode physiology with independent contiguous-valid recurrent segments.

    Args:
        input_dim: Positive input feature dimension ``F``.
        temporal_dim: Positive output dimension. It must be even when
            ``bidirectional=True``.
        recurrent_type: ``"gru"`` or ``"lstm"``.
        num_layers: Positive number of recurrent layers.
        bidirectional: Whether to use forward and backward recurrent states
            within each valid segment.
        dropout: Input, output, and—when ``num_layers > 1``—recurrent dropout
            probability in the half-open interval ``[0, 1)``.

    Raises:
        TypeError: If a configuration value has an invalid type.
        ValueError: If a dimension or dropout value is outside its range, the
            recurrent type is unsupported, or a bidirectional output dimension
            is odd.

    The input is a fused sequence on an existing common latent timeline.
    This module does not resample, convolve, fuse channels, pool time, or infer
    validity from numeric values.

    Arbitrary masks are handled by **contiguous-valid-segment encoding**. Every
    maximal consecutive ``True`` run is a separate item in one packed recurrent
    batch, so GRU hidden state and LSTM hidden/cell state are initialized from
    the backend defaults for every run and cannot cross a missing gap. Segment
    outputs are written back to their original batch/time positions. Public
    invalid positions remain zero and the output mask is identical to the
    input mask.
    """

    _EXTRA_STATE_VERSION = 1
    _SEGMENT_POLICY = "contiguous_valid_runs"

    def __init__(
        self,
        input_dim: int,
        temporal_dim: int,
        *,
        recurrent_type: PhysioRecurrentType | str = PhysioRecurrentType.GRU,
        num_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self._validate_positive_integer(input_dim, name="input_dim")
        self._validate_positive_integer(temporal_dim, name="temporal_dim")
        resolved_type = self._resolve_recurrent_type(recurrent_type)
        self._validate_positive_integer(num_layers, name="num_layers")
        if not isinstance(bidirectional, bool):
            raise TypeError(
                f"bidirectional must be boolean; received {bidirectional!r}."
            )
        dropout_value = self._validate_dropout(dropout)
        directions = 2 if bidirectional else 1
        if bidirectional and temporal_dim % directions != 0:
            raise ValueError(
                "temporal_dim must be even when bidirectional=True; "
                f"received {temporal_dim}."
            )
        hidden_size = temporal_dim // directions

        self.input_dim = input_dim
        self.temporal_dim = temporal_dim
        self.recurrent_type = resolved_type
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.dropout = dropout_value
        self.hidden_size = hidden_size
        self.segment_policy = self._SEGMENT_POLICY

        if input_dim == 1:
            self.input_normalization: nn.Module = nn.Identity()
        else:
            self.input_normalization = nn.LayerNorm(input_dim)
        self.input_projection = nn.Linear(input_dim, temporal_dim)
        self.activation = nn.GELU()
        self.input_dropout = nn.Dropout(dropout_value)

        recurrent_dropout = dropout_value if num_layers > 1 else 0.0
        recurrent_class: type[nn.GRU] | type[nn.LSTM]
        if resolved_type is PhysioRecurrentType.GRU:
            recurrent_class = nn.GRU
        else:
            recurrent_class = nn.LSTM
        self.recurrent: nn.GRU | nn.LSTM = recurrent_class(
            temporal_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
            bidirectional=bidirectional,
        )

        if temporal_dim == 1:
            self.output_normalization: nn.Module = nn.Identity()
        else:
            self.output_normalization = nn.LayerNorm(temporal_dim)
        self.output_dropout = nn.Dropout(dropout_value)

    @staticmethod
    def _validate_positive_integer(value: int, *, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer; received {value!r}.")
        if value <= 0:
            raise ValueError(f"{name} must be > 0; received {value}.")

    @staticmethod
    def _resolve_recurrent_type(
        recurrent_type: PhysioRecurrentType | str,
    ) -> PhysioRecurrentType:
        if not isinstance(recurrent_type, (PhysioRecurrentType, str)):
            raise TypeError(
                "recurrent_type must be PhysioRecurrentType or str; "
                f"received {type(recurrent_type).__name__}."
            )
        try:
            return PhysioRecurrentType(recurrent_type)
        except ValueError as error:
            supported = ", ".join(item.value for item in PhysioRecurrentType)
            raise ValueError(
                f"Unsupported recurrent_type {recurrent_type!r}; "
                f"expected one of: {supported}."
            ) from error

    @staticmethod
    def _validate_dropout(dropout: float) -> float:
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise TypeError(
                f"dropout must be a real number; received {dropout!r}."
            )
        numeric = float(dropout)
        if not math.isfinite(numeric) or not 0.0 <= numeric < 1.0:
            raise ValueError("dropout must be finite and in [0, 1).")
        return numeric

    def _configuration_fingerprint(self) -> tuple[object, ...]:
        return (
            self._EXTRA_STATE_VERSION,
            self.input_dim,
            self.temporal_dim,
            self.recurrent_type.value,
            self.num_layers,
            self.bidirectional,
            self.dropout,
            self.segment_policy,
        )

    def get_extra_state(self) -> dict[str, object]:
        """Return construction semantics for strict checkpoint validation.

        Returns:
            Mapping containing dimensions, recurrent configuration, dropout,
            segment policy, and state version. It contains no input values,
            masks, segment metadata, paths, or hidden states.
        """
        (
            version,
            input_dim,
            temporal_dim,
            recurrent_type,
            num_layers,
            bidirectional,
            dropout,
            segment_policy,
        ) = self._configuration_fingerprint()
        return {
            "version": version,
            "input_dim": input_dim,
            "temporal_dim": temporal_dim,
            "recurrent_type": recurrent_type,
            "num_layers": num_layers,
            "bidirectional": bidirectional,
            "dropout": dropout,
            "segment_policy": segment_policy,
        }

    def set_extra_state(self, state: object) -> None:
        """Validate loaded state without replacing constructor configuration.

        Args:
            state: Extra state emitted by :meth:`get_extra_state`.

        Returns:
            ``None``.

        Raises:
            RuntimeError: If state is malformed or configuration differs from
                this constructed instance.
        """
        if not isinstance(state, Mapping):
            raise RuntimeError(
                "PhysioTemporalEncoder extra state must be a mapping."
            )
        if dict(state) != self.get_extra_state():
            raise RuntimeError(
                "PhysioTemporalEncoder state configuration does not match "
                "the constructed architecture or segment policy."
            )

    def _validate_parameter_compatibility(self, physio_sequence: Tensor) -> None:
        parameters = tuple(self.parameters())
        if not parameters:
            raise RuntimeError(
                "PhysioTemporalEncoder unexpectedly has no parameters."
            )
        for parameter in parameters:
            if parameter.device != physio_sequence.device:
                raise ValueError(
                    "PhysioTemporalEncoder parameters and physio_sequence "
                    "must share a device."
                )
            if parameter.dtype != physio_sequence.dtype:
                raise ValueError(
                    "PhysioTemporalEncoder parameters and physio_sequence "
                    f"must share dtype; received {parameter.dtype} and "
                    f"{physio_sequence.dtype}."
                )

    def _encode_segments(
        self,
        projected_sequence: Tensor,
        segments: tuple[_SegmentMetadata, ...],
    ) -> Tensor:
        graph_zero_base = torch.where(
            torch.zeros_like(projected_sequence, dtype=torch.bool),
            projected_sequence,
            torch.zeros_like(projected_sequence),
        )
        if not segments:
            return graph_zero_base

        segment_inputs = [
            projected_sequence[
                segment.batch_index,
                segment.start : segment.end,
            ]
            for segment in segments
        ]
        lengths = [segment.length for segment in segments]
        padded_segments = pad_sequence(segment_inputs, batch_first=True)
        packed_segments = pack_padded_sequence(
            padded_segments,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_outputs, _ = self.recurrent(packed_segments)
        restored_segments, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=max(lengths),
        )

        flat_indices = torch.cat(
            [
                torch.arange(
                    segment.start,
                    segment.end,
                    device=projected_sequence.device,
                )
                + segment.batch_index * projected_sequence.shape[1]
                for segment in segments
            ]
        )
        flat_values = torch.cat(
            [
                restored_segments[index, : segment.length]
                for index, segment in enumerate(segments)
            ],
            dim=0,
        )
        encoded_flat = graph_zero_base.reshape(
            -1,
            self.temporal_dim,
        ).index_copy(0, flat_indices, flat_values)
        return encoded_flat.reshape(
            projected_sequence.shape[0],
            projected_sequence.shape[1],
            self.temporal_dim,
        )

    def forward(
        self,
        physio_sequence: Tensor,
        physio_time_mask: Tensor,
    ) -> PhysioTemporalEncoderOutput:
        """Encode each contiguous valid run without crossing missing gaps.

        Args:
            physio_sequence: Floating tensor ``[B, T, input_dim]`` on a common
                physiology timeline.
            physio_time_mask: Boolean tensor ``[B, T]`` with ``True=valid``.
                Right padding, left missingness, and arbitrary internal gaps
                are supported.

        Returns:
            :class:`PhysioTemporalEncoderOutput` with a floating sequence
            ``[B, T, temporal_dim]``, an unchanged-value bool mask ``[B, T]``,
            and sample validity ``[B]``. Invalid positions and fully missing
            samples contain exact finite zeros.

        Raises:
            TypeError: If sequence or mask types/dtypes are invalid.
            ValueError: If shapes, devices, parameter compatibility, or valid
                input finiteness violate the contract.
            RuntimeError: If recurrent output has an unexpected shape or
                contains NaN/Inf.

        Invalid placeholders are replaced with zero via ``torch.where`` before
        any network operation. All maximal ``True`` runs are encoded in one
        packed GRU/LSTM call and written back with a differentiable,
        non-in-place ``index_copy``. A fully missing batch skips the recurrent
        call while retaining a finite zero-valued autograd graph anchor.
        Neither input is modified, detached, moved to CPU, or converted to
        NumPy.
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
        batch_size, time_steps, feature_dim = physio_sequence.shape
        if batch_size <= 0:
            raise ValueError("physio_sequence batch size B must be > 0.")
        if time_steps <= 0:
            raise ValueError("physio_sequence time size T must be > 0.")
        if feature_dim != self.input_dim:
            raise ValueError(
                "physio_sequence hidden size must match input_dim; "
                f"expected {self.input_dim}, received {feature_dim}."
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
                f"{expected_mask_shape}; received "
                f"{tuple(physio_time_mask.shape)}."
            )
        if physio_time_mask.device != physio_sequence.device:
            raise ValueError(
                "physio_time_mask and physio_sequence must share a device."
            )
        self._validate_parameter_compatibility(physio_sequence)
        if not bool(torch.isfinite(physio_sequence[physio_time_mask]).all()):
            raise ValueError(
                "physio_sequence at valid positions must contain only finite "
                "values."
            )

        safe_sequence = torch.where(
            physio_time_mask.unsqueeze(-1),
            physio_sequence,
            torch.zeros_like(physio_sequence),
        )
        projected_sequence = self.input_dropout(
            self.activation(
                self.input_projection(
                    self.input_normalization(safe_sequence)
                )
            )
        )
        segments = _collect_contiguous_valid_segments(physio_time_mask)
        recurrent_output = self._encode_segments(projected_sequence, segments)
        expected_output_shape = (
            batch_size,
            time_steps,
            self.temporal_dim,
        )
        if tuple(recurrent_output.shape) != expected_output_shape:
            raise RuntimeError(
                "PhysioTemporalEncoder recurrent output shape mismatch; "
                f"expected {expected_output_shape}, received "
                f"{tuple(recurrent_output.shape)}."
            )
        physio_output = apply_query_mask(
            self.output_dropout(
                self.output_normalization(recurrent_output)
            ),
            physio_time_mask,
        )
        if not bool(torch.isfinite(physio_output).all()):
            raise RuntimeError("PhysioTemporalEncoder produced NaN or Inf.")

        output_mask = physio_time_mask.clone()
        return PhysioTemporalEncoderOutput(
            physio_sequence=physio_output,
            physio_time_mask=output_mask,
            sample_valid=output_mask.any(dim=1),
        )


__all__ = [
    "PhysioRecurrentType",
    "PhysioTemporalEncoder",
    "PhysioTemporalEncoderOutput",
]
