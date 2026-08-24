"""Task-specific availability-safe fusion for lightweight K-EmoCon models."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn

from emotion_model.common import safe_masked_softmax
from emotion_model.multimodal.reliability_fusion import (
    ReliabilityAwareFusionOutput,
)
from emotion_model.multimodal.routing import ScheduledModalityOutputs

_FUSION_POLICY = "task_specific_bounded_learned_gate"
_STATE_VERSION = 1


def _positive_integer(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, not bool.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _bounded_real(value: float, *, name: str, upper: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, not bool.")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    if upper is not None and result >= upper:
        raise ValueError(f"{name} must be less than {upper}.")
    return result


def _dropout(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("dropout must be a real number, not bool.")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result < 1.0:
        raise ValueError("dropout must be finite and lie in [0, 1).")
    return result


def _projection(input_dim: int, fusion_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(input_dim),
        nn.Linear(input_dim, fusion_dim),
        nn.GELU(),
        nn.Dropout(dropout),
    )


def _gate(input_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    module = nn.Sequential(
        nn.LayerNorm(input_dim),
        nn.Linear(input_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 2),
    )
    final = module[-1]
    if not isinstance(final, nn.Linear):
        raise RuntimeError("task gate final Linear is missing.")
    nn.init.zeros_(final.weight)
    nn.init.zeros_(final.bias)
    return module


class TaskAdaptiveMultimodalFusion(nn.Module):
    """Learn bounded arousal/valence gates over two projected embeddings.

    Args:
        speech_embedding_dim: Speech input width ``Ds``.
        physiology_embedding_dim: Physiology input width ``Dp``.
        fusion_dim: Per-task fused width ``F``.
        gate_hidden_dim: Hidden width of each independent task gate.
        dropout: Projection and gate dropout probability in ``[0, 1)``.
        max_logit_correction: Positive bound applied through ``tanh``.

    Forward consumes one :class:`ScheduledModalityOutputs` and returns shared
    diagnostics plus arousal and valence fused tensors ``[B, F]``. Missing
    modality weights are exactly zero; a sole available modality receives
    exactly one; both-available task weights sum to one; neither is all zero.
    The learned weights are gate scores, not calibrated reliability estimates.
    """

    def __init__(
        self,
        speech_embedding_dim: int,
        physiology_embedding_dim: int,
        fusion_dim: int,
        *,
        gate_hidden_dim: int = 32,
        dropout: float = 0.3,
        max_logit_correction: float = 1.5,
    ) -> None:
        super().__init__()
        self.speech_embedding_dim = _positive_integer(
            speech_embedding_dim,
            name="speech_embedding_dim",
        )
        self.physiology_embedding_dim = _positive_integer(
            physiology_embedding_dim,
            name="physiology_embedding_dim",
        )
        self.fusion_dim = _positive_integer(fusion_dim, name="fusion_dim")
        self.gate_hidden_dim = _positive_integer(
            gate_hidden_dim,
            name="gate_hidden_dim",
        )
        self.dropout = _dropout(dropout)
        self.max_logit_correction = _bounded_real(
            max_logit_correction,
            name="max_logit_correction",
        )
        self.fusion_policy = _FUSION_POLICY
        self.speech_projection = _projection(
            self.speech_embedding_dim,
            self.fusion_dim,
            self.dropout,
        )
        self.physiology_projection = _projection(
            self.physiology_embedding_dim,
            self.fusion_dim,
            self.dropout,
        )
        gate_input_dim = 2 * self.fusion_dim + 2
        self.arousal_gate = _gate(
            gate_input_dim,
            self.gate_hidden_dim,
            self.dropout,
        )
        self.valence_gate = _gate(
            gate_input_dim,
            self.gate_hidden_dim,
            self.dropout,
        )

    def get_extra_state(self) -> dict[str, object]:
        """Return the complete task-adaptive fusion fingerprint."""

        return {
            "state_version": _STATE_VERSION,
            "variant": "lightweight_task_adaptive",
            "speech_embedding_dim": self.speech_embedding_dim,
            "physiology_embedding_dim": self.physiology_embedding_dim,
            "fusion_dim": self.fusion_dim,
            "gate_hidden_dim": self.gate_hidden_dim,
            "dropout": self.dropout,
            "max_logit_correction": self.max_logit_correction,
            "fusion_policy": self.fusion_policy,
            "modality_order": ("speech", "physiology"),
            "task_order": ("arousal", "valence"),
        }

    def set_extra_state(self, state: object) -> None:
        """Reject checkpoints from a different fusion configuration."""

        if not isinstance(state, Mapping) or dict(state) != self.get_extra_state():
            raise RuntimeError(
                "Task-adaptive fusion checkpoint configuration does not match."
            )

    def _reference(self) -> Tensor:
        linear = self.speech_projection[1]
        if not isinstance(linear, nn.Linear):
            raise RuntimeError("speech projection Linear is missing.")
        return linear.weight

    def _task_weights(
        self,
        gate: nn.Sequential,
        gate_input: Tensor,
        modality_available: Tensor,
    ) -> tuple[Tensor, Tensor]:
        raw = gate(gate_input)
        bounded = self.max_logit_correction * torch.tanh(raw)
        corrections = torch.where(
            modality_available,
            bounded,
            torch.zeros_like(bounded),
        )
        weights = safe_masked_softmax(
            corrections,
            modality_available,
            dim=1,
        )
        return corrections, weights

    def forward(
        self,
        scheduled_outputs: ScheduledModalityOutputs,
    ) -> ReliabilityAwareFusionOutput:
        """Fuse scheduled ``[B,Ds]``/``[B,Dp]`` embeddings into two ``[B,F]``."""

        if not isinstance(scheduled_outputs, ScheduledModalityOutputs):
            raise TypeError("scheduled_outputs must be ScheduledModalityOutputs.")
        availability = scheduled_outputs.availability
        batch_size = len(scheduled_outputs.batch.records)
        reference = self._reference()
        speech_available = availability.speech_available.to(device=reference.device)
        physiology_available = availability.physiology_available.to(
            device=reference.device
        )
        modality_available = torch.stack(
            (speech_available, physiology_available),
            dim=1,
        )
        if scheduled_outputs.speech is None:
            speech_embedding = reference.new_zeros(
                (batch_size, self.speech_embedding_dim)
            )
        else:
            speech_embedding = scheduled_outputs.speech.embedding
        if scheduled_outputs.physiology is None:
            physiology_embedding = reference.new_zeros(
                (batch_size, self.physiology_embedding_dim)
            )
        else:
            physiology_embedding = scheduled_outputs.physiology.embedding
        if tuple(speech_embedding.shape) != (
            batch_size,
            self.speech_embedding_dim,
        ) or tuple(physiology_embedding.shape) != (
            batch_size,
            self.physiology_embedding_dim,
        ):
            raise ValueError("scheduled embedding dimensions do not match fusion.")
        if (
            speech_embedding.dtype != reference.dtype
            or speech_embedding.device != reference.device
            or physiology_embedding.dtype != reference.dtype
            or physiology_embedding.device != reference.device
        ):
            raise ValueError("scheduled embeddings must match fusion dtype/device.")

        safe_speech = torch.where(
            speech_available.unsqueeze(1),
            speech_embedding,
            torch.zeros_like(speech_embedding),
        )
        safe_physiology = torch.where(
            physiology_available.unsqueeze(1),
            physiology_embedding,
            torch.zeros_like(physiology_embedding),
        )
        projected_speech = torch.where(
            speech_available.unsqueeze(1),
            self.speech_projection(safe_speech),
            reference.new_zeros((batch_size, self.fusion_dim)),
        )
        projected_physiology = torch.where(
            physiology_available.unsqueeze(1),
            self.physiology_projection(safe_physiology),
            reference.new_zeros((batch_size, self.fusion_dim)),
        )
        availability_features = modality_available.to(dtype=reference.dtype)
        gate_input = torch.cat(
            (
                projected_speech,
                projected_physiology,
                availability_features,
            ),
            dim=1,
        )
        arousal_corrections, arousal_weights = self._task_weights(
            self.arousal_gate,
            gate_input,
            modality_available,
        )
        valence_corrections, valence_weights = self._task_weights(
            self.valence_gate,
            gate_input,
            modality_available,
        )
        arousal_fused = (
            arousal_weights[:, 0:1] * projected_speech
            + arousal_weights[:, 1:2] * projected_physiology
        )
        valence_fused = (
            valence_weights[:, 0:1] * projected_speech
            + valence_weights[:, 1:2] * projected_physiology
        )
        shared_weights = (arousal_weights + valence_weights) / 2.0
        shared_corrections = (
            arousal_corrections + valence_corrections
        ) / 2.0
        shared_fused = (
            shared_weights[:, 0:1] * projected_speech
            + shared_weights[:, 1:2] * projected_physiology
        )
        sample_valid = (
            availability.speech_available | availability.physiology_available
        )
        base_gate_scores = availability_features
        return ReliabilityAwareFusionOutput(
            fused_embedding=shared_fused,
            projected_speech_embedding=projected_speech,
            projected_physiology_embedding=projected_physiology,
            base_gate_scores=base_gate_scores,
            learned_logit_corrections=shared_corrections,
            modality_weights=shared_weights,
            sample_valid=sample_valid,
            availability=availability,
            scheduled_outputs=scheduled_outputs,
            fusion_policy=self.fusion_policy,
            arousal_fused_embedding=arousal_fused,
            valence_fused_embedding=valence_fused,
            arousal_modality_weights=arousal_weights,
            valence_modality_weights=valence_weights,
            arousal_logit_corrections=arousal_corrections,
            valence_logit_corrections=valence_corrections,
        )


__all__ = ["TaskAdaptiveMultimodalFusion"]
