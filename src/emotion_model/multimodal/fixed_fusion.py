"""Fixed availability-aware lightweight multimodal fusion."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn

from emotion_model.multimodal.reliability_fusion import (
    ReliabilityAwareFusionOutput,
)
from emotion_model.multimodal.routing import ScheduledModalityOutputs

_FUSION_POLICY = "fixed_availability_average"
_STATE_VERSION = 1


def _positive_integer(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, not bool.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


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


class FixedAvailabilityMultimodalFusion(nn.Module):
    """Project embeddings and fuse using only modality availability.

    Args:
        speech_embedding_dim: Speech input width ``Ds``.
        physiology_embedding_dim: Physiology input width ``Dp``.
        fusion_dim: Shared output width ``F``.
        dropout: Projection dropout in ``[0, 1)``.

    Forward consumes :class:`ScheduledModalityOutputs` and returns the common
    :class:`ReliabilityAwareFusionOutput` contract. Its weights are exactly
    ``[.5,.5]``, ``[1,0]``, ``[0,1]``, or ``[0,0]`` for both, speech-only,
    physiology-only, or neither availability, respectively. The compatibility
    correction diagnostic is exact zero and has no trainable network.
    """

    def __init__(
        self,
        speech_embedding_dim: int,
        physiology_embedding_dim: int,
        fusion_dim: int,
        *,
        dropout: float = 0.3,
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
        self.dropout = _dropout(dropout)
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

    def get_extra_state(self) -> dict[str, object]:
        """Return the complete fixed-fusion checkpoint fingerprint."""
        return {
            "state_version": _STATE_VERSION,
            "variant": "lightweight_noise_conditioned",
            "speech_embedding_dim": self.speech_embedding_dim,
            "physiology_embedding_dim": self.physiology_embedding_dim,
            "fusion_dim": self.fusion_dim,
            "dropout": self.dropout,
            "fusion_policy": self.fusion_policy,
            "modality_order": ("speech", "physiology"),
        }

    def set_extra_state(self, state: object) -> None:
        """Reject a checkpoint whose fixed-fusion architecture differs."""
        if not isinstance(state, Mapping) or dict(state) != self.get_extra_state():
            raise RuntimeError("Fixed fusion checkpoint configuration does not match.")

    def _reference(self) -> Tensor:
        linear = self.speech_projection[1]
        if not isinstance(linear, nn.Linear):
            raise RuntimeError("speech projection Linear is missing.")
        return linear.weight

    def forward(
        self,
        scheduled_outputs: ScheduledModalityOutputs,
    ) -> ReliabilityAwareFusionOutput:
        """Fuse scheduled embeddings ``[B,Ds]`` and ``[B,Dp]`` to ``[B,F]``."""
        if not isinstance(scheduled_outputs, ScheduledModalityOutputs):
            raise TypeError("scheduled_outputs must be ScheduledModalityOutputs.")
        availability = scheduled_outputs.availability
        batch_size = len(scheduled_outputs.batch.records)
        reference = self._reference()
        speech_available = availability.speech_available.to(device=reference.device)
        physiology_available = availability.physiology_available.to(
            device=reference.device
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
        if (
            tuple(speech_embedding.shape)
            != (batch_size, self.speech_embedding_dim)
            or tuple(physiology_embedding.shape)
            != (batch_size, self.physiology_embedding_dim)
        ):
            raise ValueError("scheduled embedding dimensions do not match fusion.")
        if (
            speech_embedding.device != reference.device
            or physiology_embedding.device != reference.device
            or speech_embedding.dtype != reference.dtype
            or physiology_embedding.dtype != reference.dtype
        ):
            raise ValueError("scheduled embeddings must match fusion dtype/device.")
        if not bool(torch.isfinite(speech_embedding[speech_available]).all()):
            raise ValueError("available speech embeddings must be finite.")
        if not bool(torch.isfinite(physiology_embedding[physiology_available]).all()):
            raise ValueError("available physiology embeddings must be finite.")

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
        base_gate_scores = torch.stack(
            (speech_available, physiology_available),
            dim=1,
        ).to(dtype=reference.dtype)
        available_count = base_gate_scores.sum(dim=1, keepdim=True)
        modality_weights = torch.where(
            available_count > 0,
            base_gate_scores / available_count.clamp_min(1.0),
            torch.zeros_like(base_gate_scores),
        )
        learned_corrections = torch.zeros_like(modality_weights)
        sample_valid = (
            availability.speech_available | availability.physiology_available
        )
        fused = (
            modality_weights[:, 0:1] * projected_speech
            + modality_weights[:, 1:2] * projected_physiology
        )
        fused = torch.where(
            sample_valid.to(device=reference.device).unsqueeze(1),
            fused,
            torch.zeros_like(fused),
        )
        return ReliabilityAwareFusionOutput(
            fused_embedding=fused,
            projected_speech_embedding=projected_speech,
            projected_physiology_embedding=projected_physiology,
            base_gate_scores=base_gate_scores,
            learned_logit_corrections=learned_corrections,
            modality_weights=modality_weights,
            sample_valid=sample_valid,
            availability=availability,
            scheduled_outputs=scheduled_outputs,
            fusion_policy=self.fusion_policy,
        )


__all__ = ["FixedAvailabilityMultimodalFusion"]
