"""Reliability-aware fusion of full-batch unimodal embeddings."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn

from emotion_model.common import safe_masked_softmax
from emotion_model.data import AlignedMultimodalBatch
from emotion_model.multimodal.routing import (
    ModalityAvailabilityMasks,
    ScatteredModalityPrediction,
    ScheduledModalityOutputs,
)

_MODALITY_ORDER = ("speech", "physiology")
_BASE_GATE_POLICY = "log_positive_gate_mass"
_CORRECTION_POLICY = "bounded_tanh_independent_of_base_scores"
_MISSING_POLICY = "availability_masked_softmax"
_STATE_VERSION = 1


def _validate_positive_integer(value: int, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, not bool.")
    if value <= 0:
        raise ValueError(f"{name} must be > 0; received {value}.")


def _validate_finite_real(value: float, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, not bool.")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite; received {value!r}.")
    return normalized


def _projection_block(input_dim: int, fusion_dim: int, dropout: float) -> nn.Sequential:
    normalization: nn.Module = (
        nn.Identity() if input_dim == 1 else nn.LayerNorm(input_dim)
    )
    return nn.Sequential(
        normalization,
        nn.Linear(input_dim, fusion_dim),
        nn.GELU(),
        nn.Dropout(dropout),
    )


@dataclass(frozen=True)
class ReliabilityAwareFusionOutput:
    """Full-batch reliability-aware feature-fusion result.

    Attributes:
        fused_embedding: Floating tensor ``[B, F]``.
        projected_speech_embedding: Floating tensor ``[B, F]``; unavailable
            speech rows are exact zeros.
        projected_physiology_embedding: Floating tensor ``[B, F]``;
            unavailable physiology rows are exact zeros.
        base_gate_scores: Floating tensor ``[B, 2]`` ordered as
            ``[speech, physiology]``. Values are existing modality gate scores,
            not calibrated posterior probabilities.
        learned_logit_corrections: Floating tensor ``[B, 2]`` in the same
            modality order. Unavailable entries are exact zeros.
        modality_weights: Floating fusion weights ``[B, 2]``. They are
            task-trained in the full model or fixed by availability in V3, as
            identified by ``fusion_policy``. Available rows sum to one; a
            fully unavailable row is all zero.
        sample_valid: Boolean scheduler-metadata tensor ``[B]`` with
            ``True`` when either modality is available.
        availability: The exact input :class:`ModalityAvailabilityMasks`.
        scheduled_outputs: The exact input :class:`ScheduledModalityOutputs`.
        fusion_policy: Public non-empty string distinguishing learned
            correction fusion from fixed availability averaging.
        arousal_fused_embedding: Optional task-specific tensor ``[B, F]``.
        valence_fused_embedding: Optional task-specific tensor ``[B, F]``.
        arousal_modality_weights: Optional arousal weights ``[B, 2]``.
        valence_modality_weights: Optional valence weights ``[B, 2]``.
        arousal_logit_corrections: Optional bounded corrections ``[B, 2]``.
        valence_logit_corrections: Optional bounded corrections ``[B, 2]``.

    Direct construction validates shapes, finite values, availability zeros,
    weight normalization, modality order, shared and optional task-specific
    weighted-sum formulas. Invalid values raise ``TypeError`` or ``ValueError``.
    """

    fused_embedding: Tensor
    projected_speech_embedding: Tensor
    projected_physiology_embedding: Tensor
    base_gate_scores: Tensor
    learned_logit_corrections: Tensor
    modality_weights: Tensor
    sample_valid: Tensor
    availability: ModalityAvailabilityMasks
    scheduled_outputs: ScheduledModalityOutputs
    fusion_policy: str = "learned_reliability_correction"
    arousal_fused_embedding: Tensor | None = None
    valence_fused_embedding: Tensor | None = None
    arousal_modality_weights: Tensor | None = None
    valence_modality_weights: Tensor | None = None
    arousal_logit_corrections: Tensor | None = None
    valence_logit_corrections: Tensor | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.availability, ModalityAvailabilityMasks):
            raise TypeError("availability must be ModalityAvailabilityMasks.")
        if not isinstance(self.scheduled_outputs, ScheduledModalityOutputs):
            raise TypeError("scheduled_outputs must be ScheduledModalityOutputs.")
        if self.availability is not self.scheduled_outputs.availability:
            raise ValueError(
                "availability must be the exact scheduled_outputs availability object."
            )
        if not isinstance(self.fusion_policy, str) or not self.fusion_policy.strip():
            raise ValueError("fusion_policy must be a non-empty string.")
        fused = self.fused_embedding
        if not isinstance(fused, Tensor) or not fused.is_floating_point():
            raise TypeError("fused_embedding must be a floating tensor [B, F].")
        if fused.ndim != 2 or fused.shape[0] <= 0 or fused.shape[1] <= 0:
            raise ValueError("fused_embedding must have non-empty shape [B, F].")
        batch_size, fusion_dim = fused.shape
        float_fields = (
            (
                "projected_speech_embedding",
                self.projected_speech_embedding,
                (batch_size, fusion_dim),
            ),
            (
                "projected_physiology_embedding",
                self.projected_physiology_embedding,
                (batch_size, fusion_dim),
            ),
            ("base_gate_scores", self.base_gate_scores, (batch_size, 2)),
            (
                "learned_logit_corrections",
                self.learned_logit_corrections,
                (batch_size, 2),
            ),
            ("modality_weights", self.modality_weights, (batch_size, 2)),
        )
        for name, value, expected_shape in float_fields:
            if not isinstance(value, Tensor) or not value.is_floating_point():
                raise TypeError(f"{name} must be a floating tensor.")
            if tuple(value.shape) != expected_shape:
                raise ValueError(
                    f"{name} must have shape {expected_shape}; "
                    f"received {tuple(value.shape)}."
                )
            if value.dtype != fused.dtype or value.device != fused.device:
                raise ValueError(
                    "all fusion floating outputs must share dtype and device."
                )
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} must contain only finite values.")
        if not bool(torch.isfinite(fused).all()):
            raise ValueError("fused_embedding must contain only finite values.")

        sample_valid = self.sample_valid
        if (
            not isinstance(sample_valid, Tensor)
            or sample_valid.dtype != torch.bool
            or tuple(sample_valid.shape) != (batch_size,)
        ):
            raise ValueError("sample_valid must be bool with shape [B].")
        expected_valid = (
            self.availability.speech_available
            | self.availability.physiology_available
        )
        if sample_valid.device != expected_valid.device or not torch.equal(
            sample_valid,
            expected_valid,
        ):
            raise ValueError("sample_valid must equal speech OR physiology availability.")

        modality_available = torch.stack(
            (
                self.availability.speech_available,
                self.availability.physiology_available,
            ),
            dim=1,
        ).to(device=fused.device)
        if not bool(
            (self.base_gate_scores >= 0).all()
            and (self.base_gate_scores <= 1).all()
        ):
            raise ValueError("base_gate_scores must lie in [0, 1].")
        for name, values in (
            ("base_gate_scores", self.base_gate_scores),
            ("learned_logit_corrections", self.learned_logit_corrections),
            ("modality_weights", self.modality_weights),
        ):
            unavailable = values[~modality_available]
            if not torch.equal(unavailable, torch.zeros_like(unavailable)):
                raise ValueError(f"{name} unavailable entries must be exact zero.")
        for name, values, available in (
            (
                "projected_speech_embedding",
                self.projected_speech_embedding,
                modality_available[:, 0],
            ),
            (
                "projected_physiology_embedding",
                self.projected_physiology_embedding,
                modality_available[:, 1],
            ),
        ):
            unavailable = values[~available]
            if not torch.equal(unavailable, torch.zeros_like(unavailable)):
                raise ValueError(f"{name} unavailable rows must be exact zero.")
        if not bool(
            (self.modality_weights >= 0).all()
            and (self.modality_weights <= 1).all()
        ):
            raise ValueError("modality_weights must lie in [0, 1].")
        local_sample_valid = sample_valid.to(device=fused.device)
        valid_weight_sums = self.modality_weights[local_sample_valid].sum(dim=1)
        if not torch.allclose(
            valid_weight_sums,
            torch.ones_like(valid_weight_sums),
            rtol=1.0e-5,
            atol=1.0e-6,
        ):
            raise ValueError("valid modality_weights rows must sum to one.")
        expected_fused = (
            self.modality_weights[:, 0:1] * self.projected_speech_embedding
            + self.modality_weights[:, 1:2]
            * self.projected_physiology_embedding
        )
        expected_fused = torch.where(
            local_sample_valid.unsqueeze(1),
            expected_fused,
            torch.zeros_like(expected_fused),
        )
        if not torch.allclose(fused, expected_fused, rtol=1.0e-5, atol=1.0e-6):
            raise ValueError("fused_embedding must equal the modality weighted sum.")
        task_fields = (
            self.arousal_fused_embedding,
            self.valence_fused_embedding,
            self.arousal_modality_weights,
            self.valence_modality_weights,
            self.arousal_logit_corrections,
            self.valence_logit_corrections,
        )
        if all(value is None for value in task_fields):
            return
        if any(value is None for value in task_fields):
            raise ValueError(
                "task-specific fusion fields must be all present or all absent."
            )
        arousal_fused = cast(Tensor, self.arousal_fused_embedding)
        valence_fused = cast(Tensor, self.valence_fused_embedding)
        arousal_weights = cast(Tensor, self.arousal_modality_weights)
        valence_weights = cast(Tensor, self.valence_modality_weights)
        arousal_corrections = cast(Tensor, self.arousal_logit_corrections)
        valence_corrections = cast(Tensor, self.valence_logit_corrections)
        for name, values, expected_shape in (
            ("arousal_fused_embedding", arousal_fused, (batch_size, fusion_dim)),
            ("valence_fused_embedding", valence_fused, (batch_size, fusion_dim)),
            ("arousal_modality_weights", arousal_weights, (batch_size, 2)),
            ("valence_modality_weights", valence_weights, (batch_size, 2)),
            ("arousal_logit_corrections", arousal_corrections, (batch_size, 2)),
            ("valence_logit_corrections", valence_corrections, (batch_size, 2)),
        ):
            if (
                not isinstance(values, Tensor)
                or not values.is_floating_point()
                or tuple(values.shape) != expected_shape
                or values.dtype != fused.dtype
                or values.device != fused.device
                or not bool(torch.isfinite(values).all())
            ):
                raise ValueError(
                    f"{name} must be finite floating {expected_shape} with "
                    "the shared fusion dtype/device."
                )
        for name, weights, corrections in (
            ("arousal", arousal_weights, arousal_corrections),
            ("valence", valence_weights, valence_corrections),
        ):
            if not bool((weights >= 0).all() and (weights <= 1).all()):
                raise ValueError(f"{name} modality weights must lie in [0, 1].")
            if not torch.equal(
                weights[~modality_available],
                torch.zeros_like(weights[~modality_available]),
            ):
                raise ValueError(
                    f"{name} modality weights unavailable entries must be zero."
                )
            if not torch.equal(
                corrections[~modality_available],
                torch.zeros_like(corrections[~modality_available]),
            ):
                raise ValueError(
                    f"{name} corrections unavailable entries must be zero."
                )
            if not torch.allclose(
                weights[local_sample_valid].sum(dim=1),
                torch.ones_like(weights[local_sample_valid, 0]),
                rtol=1.0e-5,
                atol=1.0e-6,
            ):
                raise ValueError(
                    f"{name} valid modality weights must sum to one."
                )
        for name, task_fused, weights in (
            ("arousal", arousal_fused, arousal_weights),
            ("valence", valence_fused, valence_weights),
        ):
            expected_task_fused = (
                weights[:, 0:1] * self.projected_speech_embedding
                + weights[:, 1:2] * self.projected_physiology_embedding
            )
            expected_task_fused = torch.where(
                local_sample_valid.unsqueeze(1),
                expected_task_fused,
                torch.zeros_like(expected_task_fused),
            )
            if not torch.allclose(
                task_fused,
                expected_task_fused,
                rtol=1.0e-5,
                atol=1.0e-6,
            ):
                raise ValueError(
                    f"{name}_fused_embedding must equal its weighted sum."
                )


class ReliabilityAwareMultimodalFusion(nn.Module):
    """Fuse unimodal embeddings with availability-aware task-trained weights.

    Args:
        speech_embedding_dim: Positive speech embedding dimension ``Ds``.
        physiology_embedding_dim: Positive physiology embedding dimension
            ``Dp``.
        fusion_dim: Positive output dimension ``F``.
        correction_hidden_dim: Positive correction MLP width, or ``None`` to
            use ``fusion_dim``.
        dropout: Projection/correction dropout probability in ``[0, 1)``.
        max_logit_correction: Finite positive bound for each learned log-space
            correction.
        gate_epsilon: Finite value in ``(0, 1)`` protecting ``log(score)``.

    The input reliability fields are treated only as base modality gate scores:
    they may be quality-adjusted scores or learned gate scores. The returned
    weights are task-trained modality fusion weights, not calibrated
    reliability probabilities, posterior modality probabilities, true signal
    quality, or medical-grade quality.

    Base scores are positive gate masses, so this module uses ``log(score)``
    rather than the binary-probability ``logit(score)``. A bounded correction,
    learned independently of base scores from projected embeddings and
    availability, is added in log space before a safe masked softmax over the
    fixed order ``[speech, physiology]``.
    """

    def __init__(
        self,
        speech_embedding_dim: int,
        physiology_embedding_dim: int,
        fusion_dim: int,
        *,
        correction_hidden_dim: int | None = None,
        dropout: float = 0.1,
        max_logit_correction: float = 2.0,
        gate_epsilon: float = 1e-4,
    ) -> None:
        super().__init__()
        _validate_positive_integer(
            speech_embedding_dim,
            name="speech_embedding_dim",
        )
        _validate_positive_integer(
            physiology_embedding_dim,
            name="physiology_embedding_dim",
        )
        _validate_positive_integer(fusion_dim, name="fusion_dim")
        if correction_hidden_dim is None:
            correction_hidden_dim = fusion_dim
        else:
            _validate_positive_integer(
                correction_hidden_dim,
                name="correction_hidden_dim",
            )
        dropout_probability = _validate_finite_real(dropout, name="dropout")
        if not 0.0 <= dropout_probability < 1.0:
            raise ValueError("dropout must lie in [0, 1).")
        correction_bound = _validate_finite_real(
            max_logit_correction,
            name="max_logit_correction",
        )
        if correction_bound <= 0.0:
            raise ValueError("max_logit_correction must be > 0.")
        epsilon = _validate_finite_real(gate_epsilon, name="gate_epsilon")
        if not 0.0 < epsilon < 1.0:
            raise ValueError("gate_epsilon must lie in (0, 1).")

        self.speech_embedding_dim = speech_embedding_dim
        self.physiology_embedding_dim = physiology_embedding_dim
        self.fusion_dim = fusion_dim
        self.correction_hidden_dim = correction_hidden_dim
        self.dropout = dropout_probability
        self.max_logit_correction = correction_bound
        self.gate_epsilon = epsilon
        self.modality_order = _MODALITY_ORDER
        self.base_gate_policy = _BASE_GATE_POLICY
        self.correction_policy = _CORRECTION_POLICY
        self.missing_policy = _MISSING_POLICY

        self.speech_projection = _projection_block(
            speech_embedding_dim,
            fusion_dim,
            dropout_probability,
        )
        self.physiology_projection = _projection_block(
            physiology_embedding_dim,
            fusion_dim,
            dropout_probability,
        )
        context_dim = 2 * fusion_dim + 2
        self.correction_network = nn.Sequential(
            nn.LayerNorm(context_dim),
            nn.Linear(context_dim, correction_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_probability),
            nn.Linear(correction_hidden_dim, 2),
        )
        correction_output = self.correction_network[-1]
        if not isinstance(correction_output, nn.Linear):
            raise RuntimeError("correction output layer must be Linear.")
        nn.init.zeros_(correction_output.weight)
        nn.init.zeros_(correction_output.bias)

    def get_extra_state(self) -> dict[str, object]:
        """Return the architecture and fusion-policy checkpoint fingerprint."""
        return {
            "state_version": _STATE_VERSION,
            "speech_embedding_dim": self.speech_embedding_dim,
            "physiology_embedding_dim": self.physiology_embedding_dim,
            "fusion_dim": self.fusion_dim,
            "correction_hidden_dim": self.correction_hidden_dim,
            "dropout": self.dropout,
            "max_logit_correction": self.max_logit_correction,
            "gate_epsilon": self.gate_epsilon,
            "modality_order": self.modality_order,
            "base_gate_policy": self.base_gate_policy,
            "correction_policy": self.correction_policy,
            "missing_policy": self.missing_policy,
        }

    def set_extra_state(self, state: object) -> None:
        """Validate loaded checkpoint metadata without changing construction."""
        if not isinstance(state, Mapping):
            raise RuntimeError(
                "ReliabilityAwareMultimodalFusion extra state must be a mapping."
            )
        if dict(state) != self.get_extra_state():
            raise RuntimeError(
                "ReliabilityAwareMultimodalFusion checkpoint configuration "
                "does not match the constructed module."
            )

    def _parameter_reference(self) -> Tensor:
        projection = self.speech_projection[1]
        if not isinstance(projection, nn.Linear):
            raise RuntimeError("speech projection Linear is missing.")
        return projection.weight

    def _validate_parameter_consistency(self, reference: Tensor) -> None:
        for name, parameter in self.named_parameters():
            if (
                parameter.dtype != reference.dtype
                or parameter.device != reference.device
            ):
                raise RuntimeError(
                    "all fusion parameters must share dtype/device; "
                    f"{name} has {parameter.dtype}/{parameter.device}, expected "
                    f"{reference.dtype}/{reference.device}."
                )

    def _validate_availability(
        self,
        scheduled_outputs: ScheduledModalityOutputs,
        *,
        batch_size: int,
    ) -> Tensor:
        availability = scheduled_outputs.availability
        if not isinstance(availability, ModalityAvailabilityMasks):
            raise RuntimeError(
                "scheduled_outputs.availability must be "
                "ModalityAvailabilityMasks."
            )
        try:
            availability.__post_init__()
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"availability contract is invalid: {error}") from error
        if tuple(availability.speech_available.shape) != (batch_size,):
            raise RuntimeError(
                f"availability tensors must have shape [{batch_size}]."
            )
        batch = scheduled_outputs.batch
        if not torch.equal(
            availability.speech_available,
            batch.speech_available,
        ) or not torch.equal(
            availability.physiology_available,
            batch.physiology_available,
        ):
            raise RuntimeError(
                "scheduled availability must match the full batch declarations."
            )
        return torch.stack(
            (
                availability.speech_available,
                availability.physiology_available,
            ),
            dim=1,
        )

    def _validate_prediction(
        self,
        prediction: ScatteredModalityPrediction | None,
        availability: Tensor,
        *,
        batch_size: int,
        embedding_dim: int,
        name: str,
        reference: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if not bool(availability.any()):
            if prediction is not None:
                raise RuntimeError(
                    f"{name} prediction must be None when {name} is unavailable."
                )
            return (
                reference.new_zeros((batch_size, embedding_dim)),
                reference.new_zeros((batch_size, 1)),
            )
        if not isinstance(prediction, ScatteredModalityPrediction):
            raise RuntimeError(
                f"{name} prediction must be ScatteredModalityPrediction when "
                f"available; received {type(prediction).__name__}."
            )
        prediction_valid = prediction.sample_valid
        if (
            not isinstance(prediction_valid, Tensor)
            or prediction_valid.dtype != torch.bool
            or tuple(prediction_valid.shape) != (batch_size,)
            or prediction_valid.device != availability.device
            or not torch.equal(prediction_valid, availability)
        ):
            raise RuntimeError(
                f"{name} sample_valid must be bool [{batch_size}] on the "
                "availability device and equal full-batch availability."
            )
        embedding = prediction.embedding
        reliability = prediction.reliability
        if (
            not isinstance(embedding, Tensor)
            or not embedding.is_floating_point()
            or tuple(embedding.shape) != (batch_size, embedding_dim)
        ):
            actual_shape = (
                tuple(embedding.shape) if isinstance(embedding, Tensor) else None
            )
            raise RuntimeError(
                f"{name} embedding must be floating point with shape "
                f"[{batch_size}, {embedding_dim}]; received {actual_shape}."
            )
        if (
            not isinstance(reliability, Tensor)
            or not reliability.is_floating_point()
            or tuple(reliability.shape) != (batch_size, 1)
        ):
            actual_shape = (
                tuple(reliability.shape)
                if isinstance(reliability, Tensor)
                else None
            )
            raise RuntimeError(
                f"{name} reliability must be floating point with shape "
                f"[{batch_size}, 1]; received {actual_shape}."
            )
        for field_name, tensor in (
            ("embedding", embedding),
            ("reliability", reliability),
        ):
            if tensor.dtype != reference.dtype or tensor.device != reference.device:
                raise RuntimeError(
                    f"{name} {field_name} must match fusion parameter dtype/device; "
                    f"expected {reference.dtype}/{reference.device}, received "
                    f"{tensor.dtype}/{tensor.device}."
                )
            if not bool(torch.isfinite(tensor).all()):
                raise RuntimeError(f"{name} {field_name} must contain finite values.")
        if not bool((reliability >= 0).all() and (reliability <= 1).all()):
            raise RuntimeError(f"{name} reliability must lie in [0, 1].")
        local_available = availability.to(device=reference.device)
        for field_name, tensor in (
            ("embedding", embedding),
            ("reliability", reliability),
        ):
            unavailable_values = tensor[~local_available]
            if not torch.equal(
                unavailable_values,
                torch.zeros_like(unavailable_values),
            ):
                raise RuntimeError(
                    f"{name} {field_name} unavailable rows must be exact zero."
                )
        return embedding, reliability

    def forward(
        self,
        scheduled_outputs: ScheduledModalityOutputs,
    ) -> ReliabilityAwareFusionOutput:
        """Fuse scheduled modality embeddings into ``[B, fusion_dim]``.

        Args:
            scheduled_outputs: A validated full logical batch with optional
                scattered speech and physiology predictions. The input object,
                nested outputs, availability tensors, logits, probabilities,
                and labels are not modified or recomputed.

        Returns:
            :class:`ReliabilityAwareFusionOutput` with projected embeddings
            ``[B, F]``, base scores/corrections/weights ``[B, 2]``, fused
            embedding ``[B, F]``, and validity ``[B]``. The modality order is
            always ``[speech, physiology]``. A fully unavailable row returns
            finite exact zeros; an entirely unavailable batch remains
            differentiable with zero parameter gradients.

        Raises:
            TypeError: If the input is not :class:`ScheduledModalityOutputs`.
            RuntimeError: If batch, availability, prediction presence, shape,
                dtype, device, finite-value, zero-sentinel, or reliability
                contracts are inconsistent.

        Base scores are converted to positive gate-mass logits with
        ``log(clamp_min(score, gate_epsilon))``. This is deliberately not a
        binary ``logit(score)``. The correction network reads only projected
        embeddings and availability, then applies bounded tanh corrections
        before the public safe masked softmax over the two-modality dimension.
        """
        if not isinstance(scheduled_outputs, ScheduledModalityOutputs):
            raise TypeError(
                "scheduled_outputs must be ScheduledModalityOutputs; "
                f"received {type(scheduled_outputs).__name__}."
            )
        batch = scheduled_outputs.batch
        if not isinstance(batch, AlignedMultimodalBatch):
            raise RuntimeError(
                "scheduled_outputs.batch must be AlignedMultimodalBatch."
            )
        batch_size = len(batch.records)
        if batch_size <= 0:
            raise RuntimeError("scheduled_outputs requires a non-empty batch B > 0.")
        modality_available_cpu = self._validate_availability(
            scheduled_outputs,
            batch_size=batch_size,
        )
        reference = self._parameter_reference()
        self._validate_parameter_consistency(reference)
        speech_embedding, speech_reliability = self._validate_prediction(
            scheduled_outputs.speech,
            modality_available_cpu[:, 0],
            batch_size=batch_size,
            embedding_dim=self.speech_embedding_dim,
            name="speech",
            reference=reference,
        )
        physiology_embedding, physiology_reliability = self._validate_prediction(
            scheduled_outputs.physiology,
            modality_available_cpu[:, 1],
            batch_size=batch_size,
            embedding_dim=self.physiology_embedding_dim,
            name="physiology",
            reference=reference,
        )
        modality_available = modality_available_cpu.to(device=reference.device)

        safe_speech_embedding = torch.where(
            modality_available[:, 0:1],
            speech_embedding,
            torch.zeros_like(speech_embedding),
        )
        safe_physiology_embedding = torch.where(
            modality_available[:, 1:2],
            physiology_embedding,
            torch.zeros_like(physiology_embedding),
        )
        projected_speech = self.speech_projection(safe_speech_embedding)
        projected_physiology = self.physiology_projection(
            safe_physiology_embedding
        )
        projected_speech = torch.where(
            modality_available[:, 0:1],
            projected_speech,
            torch.zeros_like(projected_speech),
        )
        projected_physiology = torch.where(
            modality_available[:, 1:2],
            projected_physiology,
            torch.zeros_like(projected_physiology),
        )

        base_gate_scores = torch.stack(
            (
                speech_reliability.squeeze(1),
                physiology_reliability.squeeze(1),
            ),
            dim=1,
        )
        base_gate_scores = torch.where(
            modality_available,
            base_gate_scores,
            torch.zeros_like(base_gate_scores),
        )
        correction_context = torch.cat(
            (
                projected_speech,
                projected_physiology,
                modality_available.to(dtype=reference.dtype),
            ),
            dim=1,
        )
        raw_correction = self.correction_network(correction_context)
        bounded_correction = self.max_logit_correction * torch.tanh(
            raw_correction
        )
        learned_corrections = torch.where(
            modality_available,
            bounded_correction,
            torch.zeros_like(bounded_correction),
        )
        base_gate_logits = torch.log(
            base_gate_scores.clamp_min(self.gate_epsilon)
        )
        fusion_logits = base_gate_logits + learned_corrections
        modality_weights = safe_masked_softmax(
            fusion_logits,
            modality_available,
            dim=1,
        )
        fused_embedding = (
            modality_weights[:, 0:1] * projected_speech
            + modality_weights[:, 1:2] * projected_physiology
        )
        sample_valid = (
            scheduled_outputs.availability.speech_available
            | scheduled_outputs.availability.physiology_available
        )
        fused_embedding = torch.where(
            sample_valid.to(device=reference.device).unsqueeze(1),
            fused_embedding,
            torch.zeros_like(fused_embedding),
        )
        for name, value in (
            ("projected_speech_embedding", projected_speech),
            ("projected_physiology_embedding", projected_physiology),
            ("base_gate_scores", base_gate_scores),
            ("learned_logit_corrections", learned_corrections),
            ("modality_weights", modality_weights),
            ("fused_embedding", fused_embedding),
        ):
            if not bool(torch.isfinite(value).all()):
                raise RuntimeError(f"{name} contains NaN or Inf.")
        return ReliabilityAwareFusionOutput(
            fused_embedding=fused_embedding,
            projected_speech_embedding=projected_speech,
            projected_physiology_embedding=projected_physiology,
            base_gate_scores=base_gate_scores,
            learned_logit_corrections=learned_corrections,
            modality_weights=modality_weights,
            sample_valid=sample_valid,
            availability=scheduled_outputs.availability,
            scheduled_outputs=scheduled_outputs,
        )


__all__ = [
    "ReliabilityAwareFusionOutput",
    "ReliabilityAwareMultimodalFusion",
]
