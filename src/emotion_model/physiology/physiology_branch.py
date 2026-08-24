"""Composition of the complete physiology emotion representation branch."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

import torch
from torch import Tensor, nn

from emotion_model.physiology.channel_embedding import (
    PhysioChannelEmbedding,
    PhysioChannelEmbeddingOutput,
)
from emotion_model.physiology.channel_fusion import (
    PhysioChannelFusion,
    PhysioChannelFusionOutput,
)
from emotion_model.physiology.multiscale_conv import (
    MultiScalePhysioConv,
    MultiScalePhysioConvOutput,
)
from emotion_model.physiology.reliability_estimator import (
    PhysioReliabilityEstimator,
    PhysioReliabilityOutput,
)
from emotion_model.physiology.residual_conv import (
    PhysioResidualConvBlock,
    PhysioResidualConvOutput,
)
from emotion_model.physiology.temporal_encoder import (
    PhysioTemporalEncoder,
    PhysioTemporalEncoderOutput,
)

_KNOWN_SCORE_TYPES = {
    "quality_adjusted_reliability",
    "learned_gate_score",
}
_OutputT = TypeVar("_OutputT")


@dataclass(frozen=True)
class PhysiologicalEmotionBranchOutput:
    """Outputs from the assembled physiology representation branch.

    Attributes:
        physio_sequence: Floating tensor ``[B, T, temporal_dim]``. Invalid
            time positions are finite exact zeros.
        physio_time_mask: Boolean tensor ``[B, T]`` with ``True=valid``.
        channel_attention_weights: Floating tensor ``[B, T, C]``. Invalid
            channels have exact zero weight and available-channel weights sum
            to one at every valid time.
        channel_coverage: Floating tensor ``[B, T, 1]`` containing the
            observable valid-channel fraction. It is not a quality prior.
        channel_available_mask: Boolean tensor ``[B, C]``.
        channel_names: Immutable configured channel names in order.
        physio_reliability: Floating tensor ``[B, 1]``. It is a
            quality-adjusted reliability score when a caller supplies an
            observable prior, otherwise only a learned physiology gate score.
        reliability_correction: Floating tensor ``[B, 1]`` containing the
            bounded learned diagnostic correction.
        quality_prior: The caller-provided tensor ``[B, 1]``, or ``None``.
        reliability_score_type: Stable score interpretation string.
        sample_valid: Boolean tensor ``[B]``. Fully missing samples are
            explicitly invalid and have zero sequence, weights, reliability,
            and correction.
    """

    physio_sequence: Tensor
    physio_time_mask: Tensor
    channel_attention_weights: Tensor
    channel_coverage: Tensor
    channel_available_mask: Tensor
    channel_names: tuple[str, ...]
    physio_reliability: Tensor
    reliability_correction: Tensor
    quality_prior: Tensor | None
    reliability_score_type: str
    sample_valid: Tensor


def _require_output_type(
    value: object,
    expected_type: type[_OutputT],
    *,
    component_name: str,
) -> _OutputT:
    if not isinstance(value, expected_type):
        raise RuntimeError(
            f"{component_name} returned {type(value).__name__}; expected "
            f"{expected_type.__name__}."
        )
    return value


def _require_tensor(
    value: object,
    *,
    component_name: str,
    field_name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    floating: bool = False,
) -> Tensor:
    if not isinstance(value, Tensor):
        raise RuntimeError(
            f"{component_name}.{field_name} must be a Tensor; received "
            f"{type(value).__name__}."
        )
    if tuple(value.shape) != shape:
        raise RuntimeError(
            f"{component_name}.{field_name} must have shape {shape}; "
            f"received {tuple(value.shape)}."
        )
    if dtype is not None and value.dtype != dtype:
        raise RuntimeError(
            f"{component_name}.{field_name} must have dtype {dtype}; "
            f"received {value.dtype}."
        )
    if floating and not value.is_floating_point():
        raise RuntimeError(
            f"{component_name}.{field_name} must be floating point; "
            f"received {value.dtype}."
        )
    if device is not None and value.device != device:
        raise RuntimeError(
            f"{component_name}.{field_name} must be on device {device}; "
            f"received {value.device}."
        )
    return value


def _require_equal(
    actual: Tensor,
    expected: Tensor,
    *,
    component_name: str,
    field_name: str,
) -> None:
    if not torch.equal(actual, expected):
        raise RuntimeError(
            f"{component_name}.{field_name} contradicts the upstream validity "
            "contract."
        )


def _require_finite_zero_invalid(
    values: Tensor,
    valid_mask: Tensor,
    *,
    component_name: str,
    field_name: str,
) -> None:
    if not bool(torch.isfinite(values).all()):
        raise RuntimeError(
            f"{component_name}.{field_name} contains NaN or Inf."
        )
    expanded_mask = valid_mask
    while expanded_mask.ndim < values.ndim:
        expanded_mask = expanded_mask.unsqueeze(-1)
    invalid_values = torch.where(
        expanded_mask,
        torch.zeros_like(values),
        values,
    )
    if bool(torch.count_nonzero(invalid_values)):
        raise RuntimeError(
            f"{component_name}.{field_name} must be exact zero at invalid "
            "positions."
        )


class PhysiologicalEmotionBranch(nn.Module):
    """Assemble the six validated physiology representation components.

    Args:
        channel_embedding: Independent embedding module accepting physiology
            values ``[B, T, C]`` and valid mask ``[B, T, C]``.
        multiscale_conv: Per-channel temporal convolution module.
        channel_fusion: Missing-channel-aware fusion module.
        residual_conv: Mask-safe residual temporal convolution module.
        temporal_encoder: Contiguous-valid-segment recurrent encoder.
        reliability_estimator: Physiology reliability/gate estimator.

    Raises:
        TypeError: If an injected component has the wrong public type.
        ValueError: If public construction dimensions, channel semantics, or
            channel order are incompatible.

    All components are registered directly as submodules and execute exactly
    once in the documented order. This class adds no pooling, classification,
    resampling, data loading, or cross-modal fusion. It never creates quality
    observations or a quality prior. A fully missing physiology sample is
    handled natively by the child modules and remains explicitly invalid.
    """

    def __init__(
        self,
        channel_embedding: PhysioChannelEmbedding,
        multiscale_conv: MultiScalePhysioConv,
        channel_fusion: PhysioChannelFusion,
        residual_conv: PhysioResidualConvBlock,
        temporal_encoder: PhysioTemporalEncoder,
        reliability_estimator: PhysioReliabilityEstimator,
    ) -> None:
        super().__init__()
        expected_components: tuple[tuple[str, object, type[nn.Module]], ...] = (
            ("channel_embedding", channel_embedding, PhysioChannelEmbedding),
            ("multiscale_conv", multiscale_conv, MultiScalePhysioConv),
            ("channel_fusion", channel_fusion, PhysioChannelFusion),
            ("residual_conv", residual_conv, PhysioResidualConvBlock),
            ("temporal_encoder", temporal_encoder, PhysioTemporalEncoder),
            (
                "reliability_estimator",
                reliability_estimator,
                PhysioReliabilityEstimator,
            ),
        )
        for name, component, expected_type in expected_components:
            if not isinstance(component, expected_type):
                raise TypeError(
                    f"{name} must be {expected_type.__name__}; received "
                    f"{type(component).__name__}."
                )

        if channel_embedding.channel_names != multiscale_conv.channel_names:
            raise ValueError(
                "channel_embedding and multiscale_conv channel names/order "
                "must match."
            )
        if channel_embedding.channel_names != channel_fusion.channel_names:
            raise ValueError(
                "channel_embedding and channel_fusion channel names/order "
                "must match."
            )
        if channel_embedding.channel_specs != multiscale_conv.channel_specs:
            raise ValueError(
                "channel_embedding and multiscale_conv channel specs must "
                "match exactly, including signal kind, sampling rate, unit, "
                "description, names, and order."
            )
        if channel_embedding.channel_specs != channel_fusion.channel_specs:
            raise ValueError(
                "channel_embedding and channel_fusion channel specs must "
                "match exactly, including signal kind, sampling rate, unit, "
                "description, names, and order."
            )
        if channel_embedding.channel_dim != multiscale_conv.channel_dim:
            raise ValueError(
                "channel_embedding.channel_dim must match "
                "multiscale_conv.channel_dim."
            )
        if multiscale_conv.channel_dim != channel_fusion.channel_dim:
            raise ValueError(
                "multiscale_conv.channel_dim must match "
                "channel_fusion.channel_dim."
            )
        if channel_fusion.fusion_dim != residual_conv.input_dim:
            raise ValueError(
                "channel_fusion.fusion_dim must match residual_conv.input_dim."
            )
        if residual_conv.input_dim != temporal_encoder.input_dim:
            raise ValueError(
                "residual_conv.input_dim must match temporal_encoder.input_dim."
            )
        if temporal_encoder.temporal_dim != reliability_estimator.temporal_dim:
            raise ValueError(
                "temporal_encoder.temporal_dim must match "
                "reliability_estimator.temporal_dim."
            )

        self.channel_embedding = channel_embedding
        self.multiscale_conv = multiscale_conv
        self.channel_fusion = channel_fusion
        self.residual_conv = residual_conv
        self.temporal_encoder = temporal_encoder
        self.reliability_estimator = reliability_estimator

    @staticmethod
    def _validate_forward_batch_contract(
        physio_input: object,
        physio_valid_mask: object,
        channel_names: object,
        physio_time_mask: object,
        physio_channel_mask: object,
        physio_quality_features: object,
        physio_quality_prior: object,
    ) -> None:
        if isinstance(channel_names, (str, bytes)) or not isinstance(
            channel_names,
            Sequence,
        ):
            raise TypeError("channel_names must be a non-string Sequence.")
        if not isinstance(physio_input, Tensor) or physio_input.ndim == 0:
            return
        batch_size = physio_input.shape[0]
        named_values = (
            ("physio_valid_mask", physio_valid_mask),
            ("physio_time_mask", physio_time_mask),
            ("physio_channel_mask", physio_channel_mask),
            ("physio_quality_features", physio_quality_features),
            ("physio_quality_prior", physio_quality_prior),
        )
        for name, value in named_values:
            if value is None or not isinstance(value, Tensor) or value.ndim == 0:
                continue
            if value.shape[0] != batch_size:
                raise ValueError(
                    f"{name} batch size must match physio_input; expected "
                    f"{batch_size}, received {value.shape[0]}."
                )

    def _validate_embedding_output(
        self,
        output: PhysioChannelEmbeddingOutput,
        *,
        batch_size: int,
        time_steps: int,
        channel_names: tuple[str, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        component = "PhysioChannelEmbedding"
        channels = len(channel_names)
        features = _require_tensor(
            output.channel_features,
            component_name=component,
            field_name="channel_features",
            shape=(
                batch_size,
                channels,
                time_steps,
                self.channel_embedding.channel_dim,
            ),
            dtype=dtype,
            device=device,
            floating=True,
        )
        mask = _require_tensor(
            output.channel_time_mask,
            component_name=component,
            field_name="channel_time_mask",
            shape=(batch_size, channels, time_steps),
            dtype=torch.bool,
            device=device,
        )
        available = _require_tensor(
            output.channel_available_mask,
            component_name=component,
            field_name="channel_available_mask",
            shape=(batch_size, channels),
            dtype=torch.bool,
            device=device,
        )
        sample_valid = _require_tensor(
            output.sample_valid,
            component_name=component,
            field_name="sample_valid",
            shape=(batch_size,),
            dtype=torch.bool,
            device=device,
        )
        if output.channel_names != channel_names:
            raise RuntimeError(
                "PhysioChannelEmbedding.channel_names contradict caller order."
            )
        _require_equal(
            available,
            mask.any(dim=2),
            component_name=component,
            field_name="channel_available_mask",
        )
        _require_equal(
            sample_valid,
            available.any(dim=1),
            component_name=component,
            field_name="sample_valid",
        )
        _require_finite_zero_invalid(
            features,
            mask,
            component_name=component,
            field_name="channel_features",
        )

    def _validate_multiscale_output(
        self,
        output: MultiScalePhysioConvOutput,
        upstream: PhysioChannelEmbeddingOutput,
    ) -> None:
        component = "MultiScalePhysioConv"
        _require_tensor(
            output.channel_features,
            component_name=component,
            field_name="channel_features",
            shape=tuple(upstream.channel_features.shape),
            dtype=upstream.channel_features.dtype,
            device=upstream.channel_features.device,
            floating=True,
        )
        mask = _require_tensor(
            output.channel_time_mask,
            component_name=component,
            field_name="channel_time_mask",
            shape=tuple(upstream.channel_time_mask.shape),
            dtype=torch.bool,
            device=upstream.channel_time_mask.device,
        )
        available = _require_tensor(
            output.channel_available_mask,
            component_name=component,
            field_name="channel_available_mask",
            shape=tuple(upstream.channel_available_mask.shape),
            dtype=torch.bool,
            device=upstream.channel_available_mask.device,
        )
        sample_valid = _require_tensor(
            output.sample_valid,
            component_name=component,
            field_name="sample_valid",
            shape=tuple(upstream.sample_valid.shape),
            dtype=torch.bool,
            device=upstream.sample_valid.device,
        )
        if output.channel_names != upstream.channel_names:
            raise RuntimeError(
                "MultiScalePhysioConv.channel_names contradict upstream order."
            )
        _require_equal(
            mask,
            upstream.channel_time_mask,
            component_name=component,
            field_name="channel_time_mask",
        )
        _require_equal(
            available,
            upstream.channel_available_mask,
            component_name=component,
            field_name="channel_available_mask",
        )
        _require_equal(
            sample_valid,
            upstream.sample_valid,
            component_name=component,
            field_name="sample_valid",
        )
        _require_finite_zero_invalid(
            output.channel_features,
            mask,
            component_name=component,
            field_name="channel_features",
        )

    def _validate_fusion_output(
        self,
        output: PhysioChannelFusionOutput,
        upstream: MultiScalePhysioConvOutput,
    ) -> None:
        component = "PhysioChannelFusion"
        batch_size, channels, time_steps, _ = upstream.channel_features.shape
        sequence = _require_tensor(
            output.physio_sequence,
            component_name=component,
            field_name="physio_sequence",
            shape=(batch_size, time_steps, self.channel_fusion.fusion_dim),
            dtype=upstream.channel_features.dtype,
            device=upstream.channel_features.device,
            floating=True,
        )
        time_mask = _require_tensor(
            output.physio_time_mask,
            component_name=component,
            field_name="physio_time_mask",
            shape=(batch_size, time_steps),
            dtype=torch.bool,
            device=upstream.channel_features.device,
        )
        weights = _require_tensor(
            output.channel_attention_weights,
            component_name=component,
            field_name="channel_attention_weights",
            shape=(batch_size, time_steps, channels),
            dtype=upstream.channel_features.dtype,
            device=upstream.channel_features.device,
            floating=True,
        )
        coverage = _require_tensor(
            output.channel_coverage,
            component_name=component,
            field_name="channel_coverage",
            shape=(batch_size, time_steps, 1),
            dtype=upstream.channel_features.dtype,
            device=upstream.channel_features.device,
            floating=True,
        )
        available = _require_tensor(
            output.channel_available_mask,
            component_name=component,
            field_name="channel_available_mask",
            shape=(batch_size, channels),
            dtype=torch.bool,
            device=upstream.channel_features.device,
        )
        sample_valid = _require_tensor(
            output.sample_valid,
            component_name=component,
            field_name="sample_valid",
            shape=(batch_size,),
            dtype=torch.bool,
            device=upstream.channel_features.device,
        )
        expected_channel_mask = upstream.channel_time_mask
        expected_time_mask = expected_channel_mask.any(dim=1)
        expected_available = expected_channel_mask.any(dim=2)
        expected_sample_valid = expected_time_mask.any(dim=1)
        if output.channel_names != upstream.channel_names:
            raise RuntimeError(
                "PhysioChannelFusion.channel_names contradict upstream order."
            )
        _require_equal(
            time_mask,
            expected_time_mask,
            component_name=component,
            field_name="physio_time_mask",
        )
        _require_equal(
            available,
            expected_available,
            component_name=component,
            field_name="channel_available_mask",
        )
        _require_equal(
            sample_valid,
            expected_sample_valid,
            component_name=component,
            field_name="sample_valid",
        )
        _require_finite_zero_invalid(
            sequence,
            time_mask,
            component_name=component,
            field_name="physio_sequence",
        )
        expected_weight_mask = expected_channel_mask.permute(0, 2, 1)
        _require_finite_zero_invalid(
            weights,
            expected_weight_mask,
            component_name=component,
            field_name="channel_attention_weights",
        )
        if bool((weights < 0.0).any()):
            raise RuntimeError(
                "PhysioChannelFusion.channel_attention_weights must be "
                "non-negative."
            )
        expected_weight_sums = time_mask.to(dtype=weights.dtype)
        if not torch.allclose(
            weights.sum(dim=2),
            expected_weight_sums,
            rtol=1e-5,
            atol=1e-6,
        ):
            raise RuntimeError(
                "PhysioChannelFusion.channel_attention_weights must sum to "
                "one at valid times and zero otherwise."
            )
        expected_coverage = (
            expected_weight_mask.sum(dim=2, keepdim=True).to(weights.dtype)
            / channels
        )
        if not bool(torch.isfinite(coverage).all()) or not torch.allclose(
            coverage,
            expected_coverage,
            rtol=1e-5,
            atol=1e-6,
        ):
            raise RuntimeError(
                "PhysioChannelFusion.channel_coverage contradicts observable "
                "channel availability."
            )

    @staticmethod
    def _validate_residual_output(
        output: PhysioResidualConvOutput,
        upstream: PhysioChannelFusionOutput,
    ) -> None:
        component = "PhysioResidualConvBlock"
        sequence = _require_tensor(
            output.physio_sequence,
            component_name=component,
            field_name="physio_sequence",
            shape=tuple(upstream.physio_sequence.shape),
            dtype=upstream.physio_sequence.dtype,
            device=upstream.physio_sequence.device,
            floating=True,
        )
        mask = _require_tensor(
            output.physio_time_mask,
            component_name=component,
            field_name="physio_time_mask",
            shape=tuple(upstream.physio_time_mask.shape),
            dtype=torch.bool,
            device=upstream.physio_time_mask.device,
        )
        sample_valid = _require_tensor(
            output.sample_valid,
            component_name=component,
            field_name="sample_valid",
            shape=tuple(upstream.sample_valid.shape),
            dtype=torch.bool,
            device=upstream.sample_valid.device,
        )
        _require_equal(
            mask,
            upstream.physio_time_mask,
            component_name=component,
            field_name="physio_time_mask",
        )
        _require_equal(
            sample_valid,
            upstream.sample_valid,
            component_name=component,
            field_name="sample_valid",
        )
        _require_finite_zero_invalid(
            sequence,
            mask,
            component_name=component,
            field_name="physio_sequence",
        )

    def _validate_temporal_output(
        self,
        output: PhysioTemporalEncoderOutput,
        upstream: PhysioResidualConvOutput,
    ) -> None:
        component = "PhysioTemporalEncoder"
        batch_size, time_steps, _ = upstream.physio_sequence.shape
        sequence = _require_tensor(
            output.physio_sequence,
            component_name=component,
            field_name="physio_sequence",
            shape=(
                batch_size,
                time_steps,
                self.temporal_encoder.temporal_dim,
            ),
            dtype=upstream.physio_sequence.dtype,
            device=upstream.physio_sequence.device,
            floating=True,
        )
        mask = _require_tensor(
            output.physio_time_mask,
            component_name=component,
            field_name="physio_time_mask",
            shape=tuple(upstream.physio_time_mask.shape),
            dtype=torch.bool,
            device=upstream.physio_time_mask.device,
        )
        sample_valid = _require_tensor(
            output.sample_valid,
            component_name=component,
            field_name="sample_valid",
            shape=tuple(upstream.sample_valid.shape),
            dtype=torch.bool,
            device=upstream.sample_valid.device,
        )
        _require_equal(
            mask,
            upstream.physio_time_mask,
            component_name=component,
            field_name="physio_time_mask",
        )
        _require_equal(
            sample_valid,
            upstream.sample_valid,
            component_name=component,
            field_name="sample_valid",
        )
        _require_finite_zero_invalid(
            sequence,
            mask,
            component_name=component,
            field_name="physio_sequence",
        )

    def _validate_reliability_output(
        self,
        output: PhysioReliabilityOutput,
        upstream: PhysioTemporalEncoderOutput,
        supplied_prior: Tensor | None,
    ) -> None:
        component = "PhysioReliabilityEstimator"
        batch_size = upstream.physio_sequence.shape[0]
        reliability = _require_tensor(
            output.physio_reliability,
            component_name=component,
            field_name="physio_reliability",
            shape=(batch_size, 1),
            dtype=upstream.physio_sequence.dtype,
            device=upstream.physio_sequence.device,
            floating=True,
        )
        correction = _require_tensor(
            output.learned_correction,
            component_name=component,
            field_name="learned_correction",
            shape=(batch_size, 1),
            dtype=upstream.physio_sequence.dtype,
            device=upstream.physio_sequence.device,
            floating=True,
        )
        sample_valid = _require_tensor(
            output.sample_valid,
            component_name=component,
            field_name="sample_valid",
            shape=(batch_size,),
            dtype=torch.bool,
            device=upstream.physio_sequence.device,
        )
        _require_equal(
            sample_valid,
            upstream.sample_valid,
            component_name=component,
            field_name="sample_valid",
        )
        if not bool(torch.isfinite(reliability).all()):
            raise RuntimeError(
                "PhysioReliabilityEstimator.physio_reliability contains NaN "
                "or Inf."
            )
        if bool(((reliability < 0.0) | (reliability > 1.0)).any()):
            raise RuntimeError(
                "PhysioReliabilityEstimator.physio_reliability must lie in "
                "[0, 1]."
            )
        if not bool(torch.isfinite(correction).all()):
            raise RuntimeError(
                "PhysioReliabilityEstimator.learned_correction contains NaN "
                "or Inf."
            )
        bound = self.reliability_estimator.max_logit_correction
        if bool((correction.abs() > bound + 1e-6).any()):
            raise RuntimeError(
                "PhysioReliabilityEstimator.learned_correction exceeds its "
                "configured bound."
            )
        invalid_rows = ~sample_valid.unsqueeze(1)
        if bool(torch.count_nonzero(torch.where(
            invalid_rows,
            reliability,
            torch.zeros_like(reliability),
        ))):
            raise RuntimeError(
                "PhysioReliabilityEstimator.physio_reliability must be zero "
                "for invalid samples."
            )
        if bool(torch.count_nonzero(torch.where(
            invalid_rows,
            correction,
            torch.zeros_like(correction),
        ))):
            raise RuntimeError(
                "PhysioReliabilityEstimator.learned_correction must be zero "
                "for invalid samples."
            )
        if output.score_type not in _KNOWN_SCORE_TYPES:
            raise RuntimeError(
                "PhysioReliabilityEstimator.score_type is unknown; received "
                f"{output.score_type!r}."
            )
        expected_score_type = (
            "quality_adjusted_reliability"
            if supplied_prior is not None
            else "learned_gate_score"
        )
        if output.score_type != expected_score_type:
            raise RuntimeError(
                "PhysioReliabilityEstimator.score_type contradicts whether a "
                "quality prior was supplied."
            )
        if supplied_prior is None:
            if output.quality_prior is not None:
                raise RuntimeError(
                    "PhysioReliabilityEstimator created a quality prior that "
                    "the caller did not supply."
                )
        elif output.quality_prior is not supplied_prior:
            raise RuntimeError(
                "PhysioReliabilityEstimator must return the caller-provided "
                "quality prior object unchanged."
            )

    def forward(
        self,
        physio_input: Tensor,
        physio_valid_mask: Tensor,
        *,
        channel_names: Sequence[str],
        physio_time_mask: Tensor | None = None,
        physio_channel_mask: Tensor | None = None,
        physio_quality_features: Tensor | None = None,
        physio_quality_prior: Tensor | None = None,
    ) -> PhysiologicalEmotionBranchOutput:
        """Encode a physiology batch and estimate its reliability/gate score.

        Args:
            physio_input: Floating tensor ``[B, T, C]`` already projected onto
                a caller-defined common latent timeline.
            physio_valid_mask: Boolean tensor ``[B, T, C]`` with
                ``True=valid``.
            channel_names: Non-string sequence of ``C`` names exactly matching
                configured channel semantics and order.
            physio_time_mask: Optional boolean tensor ``[B, T]``.
            physio_channel_mask: Optional boolean tensor ``[B, C]``.
            physio_quality_features: Optional observable quality tensor
                ``[B, Q]`` passed only to the reliability estimator.
            physio_quality_prior: Optional observable prior ``[B, 1]`` passed
                only to the reliability estimator.

        Returns:
            :class:`PhysiologicalEmotionBranchOutput` containing a time-
            preserving representation ``[B, T, temporal_dim]``, its bool valid
            mask ``[B, T]``, channel diagnostics, a score ``[B, 1]``, bounded
            correction ``[B, 1]``, and sample validity ``[B]``. Fully missing
            samples remain invalid with exact zero public numeric outputs.

        Raises:
            TypeError: If basic input/name types violate the contract.
            ValueError: If caller batch dimensions or child input contracts
                are invalid.
            RuntimeError: If a child returns the wrong output type or
                contradicts an upstream shape, mask, validity, finiteness,
                missing-value, coverage, attention, or score contract.

        The fixed data flow is channel embedding, per-channel multi-scale
        convolution, channel fusion, residual temporal convolution,
        contiguous-segment recurrent encoding, and reliability estimation.
        Every child executes once. No input is modified, detached, pooled,
        resampled, moved to CPU, or converted to NumPy.
        """
        self._validate_forward_batch_contract(
            physio_input,
            physio_valid_mask,
            channel_names,
            physio_time_mask,
            physio_channel_mask,
            physio_quality_features,
            physio_quality_prior,
        )
        embedding_output = _require_output_type(
            self.channel_embedding(
                physio_input,
                physio_valid_mask,
                channel_names=channel_names,
                physio_time_mask=physio_time_mask,
                physio_channel_mask=physio_channel_mask,
            ),
            PhysioChannelEmbeddingOutput,
            component_name="PhysioChannelEmbedding",
        )
        batch_size, time_steps, _ = physio_input.shape
        supplied_names = tuple(channel_names)
        self._validate_embedding_output(
            embedding_output,
            batch_size=batch_size,
            time_steps=time_steps,
            channel_names=supplied_names,
            dtype=physio_input.dtype,
            device=physio_input.device,
        )

        multiscale_output = _require_output_type(
            self.multiscale_conv(
                embedding_output.channel_features,
                embedding_output.channel_time_mask,
                channel_names=embedding_output.channel_names,
            ),
            MultiScalePhysioConvOutput,
            component_name="MultiScalePhysioConv",
        )
        self._validate_multiscale_output(multiscale_output, embedding_output)

        fusion_output = _require_output_type(
            self.channel_fusion(
                multiscale_output.channel_features,
                multiscale_output.channel_time_mask,
                channel_names=multiscale_output.channel_names,
            ),
            PhysioChannelFusionOutput,
            component_name="PhysioChannelFusion",
        )
        self._validate_fusion_output(fusion_output, multiscale_output)

        residual_output = _require_output_type(
            self.residual_conv(
                fusion_output.physio_sequence,
                fusion_output.physio_time_mask,
            ),
            PhysioResidualConvOutput,
            component_name="PhysioResidualConvBlock",
        )
        self._validate_residual_output(residual_output, fusion_output)

        temporal_output = _require_output_type(
            self.temporal_encoder(
                residual_output.physio_sequence,
                residual_output.physio_time_mask,
            ),
            PhysioTemporalEncoderOutput,
            component_name="PhysioTemporalEncoder",
        )
        self._validate_temporal_output(temporal_output, residual_output)

        reliability_output = _require_output_type(
            self.reliability_estimator(
                temporal_output.physio_sequence,
                temporal_output.physio_time_mask,
                fusion_output.channel_coverage,
                physio_quality_features,
                physio_quality_prior,
            ),
            PhysioReliabilityOutput,
            component_name="PhysioReliabilityEstimator",
        )
        self._validate_reliability_output(
            reliability_output,
            temporal_output,
            physio_quality_prior,
        )

        return PhysiologicalEmotionBranchOutput(
            physio_sequence=temporal_output.physio_sequence,
            physio_time_mask=temporal_output.physio_time_mask,
            channel_attention_weights=fusion_output.channel_attention_weights,
            channel_coverage=fusion_output.channel_coverage,
            channel_available_mask=fusion_output.channel_available_mask,
            channel_names=fusion_output.channel_names,
            physio_reliability=reliability_output.physio_reliability,
            reliability_correction=reliability_output.learned_correction,
            quality_prior=reliability_output.quality_prior,
            reliability_score_type=reliability_output.score_type,
            sample_valid=reliability_output.sample_valid,
        )


__all__ = [
    "PhysiologicalEmotionBranch",
    "PhysiologicalEmotionBranchOutput",
]
