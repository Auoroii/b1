"""Mask-aware physiology-only emotion classification."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emotion_model.common import (
    derive_quadrant_probabilities,
    safe_masked_softmax,
    validate_sequence_mask,
)
from emotion_model.physiology.physiology_branch import (
    PhysiologicalEmotionBranch,
    PhysiologicalEmotionBranchOutput,
)


@dataclass(frozen=True)
class PhysioEmotionClassifierOutput:
    """Outputs from the physiology-only emotion classifier.

    Attributes:
        arousal_logits: Arousal logits ``[B, 2]`` in ``[low, high]`` order.
            Fully missing samples contain exact zeros.
        valence_logits: Valence logits ``[B, 2]`` in ``[low, high]`` order.
            Fully missing samples contain exact zeros.
        arousal_probabilities: Softmax probabilities ``[B, 2]`` for valid
            samples and exact zeros for fully missing samples. An invalid row
            is an unavailable sentinel and intentionally does not sum to one.
        valence_probabilities: Softmax probabilities ``[B, 2]`` for valid
            samples and exact zeros for fully missing samples. An invalid row
            is an unavailable sentinel and intentionally does not sum to one.
        quadrant_probabilities: Derived probabilities ``[B, 4]`` ordered as
            ``[LALV, HALV, LAHV, HAHV]``. Invalid rows are unavailable,
            exact-zero sentinels and intentionally do not sum to one.
        physio_embedding: Attention-pooled representation
            ``[B, physio_hidden_dim]``. Invalid rows are exact zeros.
        temporal_attention_weights: Mask-aware weights ``[B, T]``. Invalid
            times are zero, valid rows sum to one, and fully missing rows are
            all zero.
        sample_valid: Boolean tensor ``[B]`` with ``True=valid``.
        physiology_branch_output: The exact dependency-injected branch output
            used by the classifier, including reliability diagnostics.
        quadrant_logits: Optional independent ablation logits ``[B, 4]``;
            ``None`` by default and exact zero for invalid samples when enabled.
    """

    arousal_logits: Tensor
    valence_logits: Tensor
    arousal_probabilities: Tensor
    valence_probabilities: Tensor
    quadrant_probabilities: Tensor
    physio_embedding: Tensor
    temporal_attention_weights: Tensor
    sample_valid: Tensor
    physiology_branch_output: PhysiologicalEmotionBranchOutput
    quadrant_logits: Tensor | None


class _TemporalAttentionPooling(nn.Module):
    """Learn mask-safe temporal weights and pool ``[B, T, H]`` to ``[B, H]``."""

    def __init__(
        self,
        feature_dim: int,
        attention_hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        input_normalization: nn.Module
        if feature_dim == 1:
            input_normalization = nn.Identity()
        else:
            input_normalization = nn.LayerNorm(feature_dim)
        self.score_network = nn.Sequential(
            input_normalization,
            nn.Linear(feature_dim, attention_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(attention_hidden_dim, 1),
        )

    def forward(
        self,
        sequence: Tensor,
        valid_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Pool a physiology sequence without inventing valid time points.

        Args:
            sequence: Floating tensor ``[B, T, feature_dim]``.
            valid_mask: Boolean tensor ``[B, T]`` with ``True=valid``.

        Returns:
            Tuple ``(embedding, weights)`` with shapes ``[B, feature_dim]`` and
            ``[B, T]``. Fully missing rows return exact finite zeros.

        Raises:
            TypeError: If sequence or mask dtypes/types are invalid.
            ValueError: If shapes, devices, hidden size, parameter
                compatibility, or valid-value finiteness are invalid.
            RuntimeError: If finite valid inputs produce non-finite outputs.

        Invalid placeholders are removed with ``torch.where`` before scoring.
        The public safe masked softmax is applied along time dimension one.
        Inputs are not modified or detached.
        """
        if not isinstance(sequence, Tensor):
            raise TypeError("sequence must be a Tensor.")
        if sequence.ndim != 3:
            raise ValueError(
                "sequence must have exact shape [B, T, H]; "
                f"received {tuple(sequence.shape)}."
            )
        if not sequence.is_floating_point():
            raise TypeError(
                f"sequence must be floating point; received {sequence.dtype}."
            )
        if sequence.shape[-1] != self.feature_dim:
            raise ValueError(
                "sequence hidden size must match feature_dim; "
                f"expected {self.feature_dim}, received {sequence.shape[-1]}."
            )
        if not isinstance(valid_mask, Tensor):
            raise TypeError("valid_mask must be a Tensor.")
        validate_sequence_mask(sequence, valid_mask)
        parameters = tuple(self.parameters())
        for parameter in parameters:
            if parameter.device != sequence.device:
                raise ValueError(
                    "Temporal attention parameters and sequence must share a "
                    "device."
                )
            if parameter.dtype != sequence.dtype:
                raise ValueError(
                    "Temporal attention parameters and sequence must share "
                    f"dtype; received {parameter.dtype} and {sequence.dtype}."
                )
        expanded_mask = valid_mask.unsqueeze(-1)
        valid_values = sequence[expanded_mask.expand_as(sequence)]
        if not bool(torch.isfinite(valid_values).all()):
            raise ValueError(
                "sequence valid positions must contain only finite values."
            )
        safe_sequence = torch.where(
            expanded_mask,
            sequence,
            torch.zeros_like(sequence),
        )
        temporal_logits = self.score_network(safe_sequence).squeeze(-1)
        weights = safe_masked_softmax(
            temporal_logits,
            valid_mask,
            dim=1,
        )
        embedding = torch.sum(weights.unsqueeze(-1) * safe_sequence, dim=1)
        if not bool(torch.isfinite(weights).all()) or not bool(
            torch.isfinite(embedding).all()
        ):
            raise RuntimeError(
                "Physiology temporal attention pooling produced NaN or Inf."
            )
        return embedding, weights


class PhysioEmotionClassifier(nn.Module):
    """Classify arousal and valence from a physiology representation branch.

    Args:
        physiology_branch: Dependency-injected
            :class:`PhysiologicalEmotionBranch`.
        physio_hidden_dim: Positive hidden size ``H`` of branch sequence
            ``[B, T, H]``. It must match the branch temporal encoder.
        classifier_hidden_dim: Optional positive compact attention/trunk width.
            It defaults to ``physio_hidden_dim``.
        dropout: Dropout probability in the half-open interval ``[0, 1)``.
        enable_independent_quadrant_head: Whether to create an optional
            four-class ablation head. Derived quadrant probabilities remain the
            primary quadrant output.

    Raises:
        TypeError: If the branch or a configuration type is invalid.
        ValueError: If a dimension, dropout, or injected branch dimension is
            incompatible.

    The branch is called exactly once. Reliability is retained only inside the
    returned branch output and never scales the embedding, attention, logits,
    probabilities, or sample validity. Without a quality prior, the branch
    reliability field remains only a learned gate score, not a calibrated
    probability. This classifier accepts no labels and computes no loss.
    """

    _EXTRA_STATE_VERSION = 1
    _POOLING_POLICY_VERSION = "mask_safe_temporal_attention_v1"
    _INVALID_SAMPLE_OUTPUT_POLICY = "all_zero"

    def __init__(
        self,
        physiology_branch: PhysiologicalEmotionBranch,
        physio_hidden_dim: int,
        *,
        classifier_hidden_dim: int | None = None,
        dropout: float = 0.1,
        enable_independent_quadrant_head: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(physiology_branch, PhysiologicalEmotionBranch):
            raise TypeError(
                "physiology_branch must be PhysiologicalEmotionBranch; "
                f"received {type(physiology_branch).__name__}."
            )
        self._validate_positive_integer(
            physio_hidden_dim,
            name="physio_hidden_dim",
        )
        if classifier_hidden_dim is not None:
            self._validate_positive_integer(
                classifier_hidden_dim,
                name="classifier_hidden_dim",
            )
        dropout_value = self._validate_dropout(dropout)
        if not isinstance(enable_independent_quadrant_head, bool):
            raise TypeError(
                "enable_independent_quadrant_head must be boolean."
            )
        branch_hidden_dim = physiology_branch.temporal_encoder.temporal_dim
        if physio_hidden_dim != branch_hidden_dim:
            raise ValueError(
                "physio_hidden_dim must match the injected branch temporal "
                f"dimension; expected {branch_hidden_dim}, received "
                f"{physio_hidden_dim}."
            )
        resolved_classifier_dim = classifier_hidden_dim or physio_hidden_dim

        self.physiology_branch = physiology_branch
        self.physio_hidden_dim = physio_hidden_dim
        self.classifier_hidden_dim = resolved_classifier_dim
        self.dropout = dropout_value
        self.enable_independent_quadrant_head = (
            enable_independent_quadrant_head
        )
        self.pooling_policy_version = self._POOLING_POLICY_VERSION
        self.invalid_sample_output_policy = self._INVALID_SAMPLE_OUTPUT_POLICY

        self._temporal_attention_pooling = _TemporalAttentionPooling(
            physio_hidden_dim,
            resolved_classifier_dim,
            dropout_value,
        )
        trunk_normalization: nn.Module
        if physio_hidden_dim == 1:
            trunk_normalization = nn.Identity()
        else:
            trunk_normalization = nn.LayerNorm(physio_hidden_dim)
        self.classifier_trunk = nn.Sequential(
            trunk_normalization,
            nn.Linear(physio_hidden_dim, resolved_classifier_dim),
            nn.GELU(),
            nn.Dropout(dropout_value),
        )
        self.arousal_head = nn.Linear(resolved_classifier_dim, 2)
        self.valence_head = nn.Linear(resolved_classifier_dim, 2)
        self.quadrant_head = (
            nn.Linear(resolved_classifier_dim, 4)
            if enable_independent_quadrant_head
            else None
        )

    @staticmethod
    def _validate_positive_integer(value: int, *, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer; received {value!r}.")
        if value <= 0:
            raise ValueError(f"{name} must be > 0; received {value}.")

    @staticmethod
    def _validate_dropout(value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"dropout must be a real number; received {value!r}."
            )
        numeric = float(value)
        if not math.isfinite(numeric) or not 0.0 <= numeric < 1.0:
            raise ValueError("dropout must be finite and in [0, 1).")
        return numeric

    def get_extra_state(self) -> dict[str, object]:
        """Return the classifier construction and output-policy fingerprint.

        Returns:
            Mapping containing dimensions, dropout, quadrant configuration,
            pooling policy, invalid-sample policy, and state version. It
            contains no input ``[B,T,C]``, mask, quality input, prior, label,
            local path, prediction, or learned feature.
        """
        return {
            "state_version": self._EXTRA_STATE_VERSION,
            "physio_hidden_dim": self.physio_hidden_dim,
            "classifier_hidden_dim": self.classifier_hidden_dim,
            "dropout": self.dropout,
            "enable_independent_quadrant_head": (
                self.enable_independent_quadrant_head
            ),
            "pooling_policy_version": self.pooling_policy_version,
            "invalid_sample_output_policy": self.invalid_sample_output_policy,
        }

    def set_extra_state(self, state: object) -> None:
        """Validate loaded state without replacing constructor configuration.

        Args:
            state: Extra state emitted by :meth:`get_extra_state`.

        Returns:
            ``None``.

        Raises:
            RuntimeError: If state is malformed or differs from the target
                classifier construction or output policy.
        """
        if not isinstance(state, Mapping):
            raise RuntimeError(
                "PhysioEmotionClassifier extra state must be a mapping."
            )
        if dict(state) != self.get_extra_state():
            raise RuntimeError(
                "PhysioEmotionClassifier state configuration does not match "
                "the constructed architecture or output policy."
            )

    def _validate_branch_output(
        self,
        output: PhysiologicalEmotionBranchOutput,
        *,
        batch_size: int,
    ) -> None:
        sequence = output.physio_sequence
        mask = output.physio_time_mask
        if not isinstance(sequence, Tensor):
            raise RuntimeError(
                "physiology_branch.physio_sequence must be a Tensor."
            )
        if (
            sequence.ndim != 3
            or sequence.shape[0] != batch_size
            or sequence.shape[-1] != self.physio_hidden_dim
        ):
            received_shape = (
                tuple(sequence.shape)
                if isinstance(sequence, Tensor)
                else type(sequence).__name__
            )
            raise RuntimeError(
                "physiology_branch.physio_sequence must have shape "
                f"[{batch_size}, T, {self.physio_hidden_dim}]; received "
                f"{received_shape}."
            )
        if not sequence.is_floating_point():
            raise RuntimeError(
                "physiology_branch.physio_sequence must be floating point."
            )
        if not isinstance(mask, Tensor):
            raise RuntimeError(
                "physiology_branch.physio_time_mask must be a Tensor."
            )
        try:
            validate_sequence_mask(sequence, mask)
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                "physiology_branch.physio_time_mask must be bool [B, T] with "
                "True=valid and match physio_sequence."
            ) from error
        sample_valid = output.sample_valid
        expected_valid = mask.any(dim=1)
        if (
            not isinstance(sample_valid, Tensor)
            or sample_valid.dtype != torch.bool
            or tuple(sample_valid.shape) != (batch_size,)
            or sample_valid.device != sequence.device
            or not torch.equal(sample_valid, expected_valid)
        ):
            raise RuntimeError(
                "physiology_branch.sample_valid must be bool [B] equal to "
                "physio_time_mask.any(dim=1)."
            )
        expanded_mask = mask.unsqueeze(-1).expand_as(sequence)
        if not bool(torch.isfinite(sequence[expanded_mask]).all()):
            raise RuntimeError(
                "physiology_branch.physio_sequence contains NaN or Inf at "
                "valid positions."
            )
        invalid_values = sequence[~expanded_mask]
        if not torch.equal(invalid_values, torch.zeros_like(invalid_values)):
            raise RuntimeError(
                "physiology_branch.physio_sequence must be exact zero at "
                "invalid positions."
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
    ) -> PhysioEmotionClassifierOutput:
        """Run physiology representation, temporal pooling, and emotion heads.

        Args:
            physio_input: Floating physiology tensor ``[B, T, C]`` on the
                configured common latent timeline.
            physio_valid_mask: Boolean tensor ``[B, T, C]`` with
                ``True=valid``.
            channel_names: Non-string sequence of ``C`` configured names in
                exact semantic order.
            physio_time_mask: Optional boolean tensor ``[B, T]``.
            physio_channel_mask: Optional boolean tensor ``[B, C]``.
            physio_quality_features: Optional observable quality tensor
                ``[B, Q]`` forwarded unchanged to the branch.
            physio_quality_prior: Optional observable prior ``[B, 1]``
                forwarded unchanged to the branch.

        Returns:
            :class:`PhysioEmotionClassifierOutput` with arousal/valence logits
            and probabilities ``[B, 2]``, derived quadrant probabilities
            ``[B, 4]``, attention embedding ``[B, physio_hidden_dim]``,
            temporal weights ``[B, T]``, sample validity ``[B]``, the original
            branch output, and optional quadrant logits ``[B, 4]`` or ``None``.
            Every public classification tensor is exact zero for a fully
            missing sample; callers must ignore its labels in any loss.

        Raises:
            TypeError: If inputs violate a child contract.
            ValueError: If input shapes, masks, names, or optional quality
                inputs violate a child contract.
            RuntimeError: If the branch returns the wrong output type or an
                inconsistent/non-finite/nonzero-padded primary sequence, or if
                finite inputs produce non-finite classifier outputs.

        The branch executes exactly once and receives every caller input
        unchanged. Reliability diagnostics are retained but excluded from the
        classification formula. No labels, loss, pooling outside this learned
        attention, data loading, or cross-modal operation occurs here.
        """
        branch_output = self.physiology_branch(
            physio_input,
            physio_valid_mask,
            channel_names=channel_names,
            physio_time_mask=physio_time_mask,
            physio_channel_mask=physio_channel_mask,
            physio_quality_features=physio_quality_features,
            physio_quality_prior=physio_quality_prior,
        )
        if not isinstance(branch_output, PhysiologicalEmotionBranchOutput):
            raise RuntimeError(
                "physiology_branch must return "
                "PhysiologicalEmotionBranchOutput; received "
                f"{type(branch_output).__name__}."
            )
        if not isinstance(physio_input, Tensor) or physio_input.ndim < 1:
            raise RuntimeError(
                "physiology_branch accepted an input without a valid "
                "physiology batch."
            )
        self._validate_branch_output(
            branch_output,
            batch_size=physio_input.shape[0],
        )

        physio_embedding, attention_weights = (
            self._temporal_attention_pooling(
                branch_output.physio_sequence,
                branch_output.physio_time_mask,
            )
        )
        classifier_feature = self.classifier_trunk(physio_embedding)
        sample_valid = branch_output.sample_valid
        valid_rows = sample_valid.unsqueeze(1)
        raw_arousal_logits = self.arousal_head(classifier_feature)
        raw_valence_logits = self.valence_head(classifier_feature)
        arousal_logits = torch.where(
            valid_rows,
            raw_arousal_logits,
            torch.zeros_like(raw_arousal_logits),
        )
        valence_logits = torch.where(
            valid_rows,
            raw_valence_logits,
            torch.zeros_like(raw_valence_logits),
        )
        raw_arousal_probabilities = torch.softmax(arousal_logits, dim=-1)
        raw_valence_probabilities = torch.softmax(valence_logits, dim=-1)
        arousal_probabilities = torch.where(
            valid_rows,
            raw_arousal_probabilities,
            torch.zeros_like(raw_arousal_probabilities),
        )
        valence_probabilities = torch.where(
            valid_rows,
            raw_valence_probabilities,
            torch.zeros_like(raw_valence_probabilities),
        )
        valid_indices = sample_valid.nonzero(as_tuple=False).flatten()
        valid_quadrant_probabilities = derive_quadrant_probabilities(
            arousal_probabilities.index_select(0, valid_indices),
            valence_probabilities.index_select(0, valid_indices),
        )
        quadrant_probabilities = arousal_probabilities.new_zeros(
            (arousal_probabilities.shape[0], 4)
        ).index_copy(
            0,
            valid_indices,
            valid_quadrant_probabilities,
        )
        quadrant_logits: Tensor | None
        if self.quadrant_head is None:
            quadrant_logits = None
        else:
            raw_quadrant_logits = self.quadrant_head(classifier_feature)
            quadrant_logits = torch.where(
                valid_rows,
                raw_quadrant_logits,
                torch.zeros_like(raw_quadrant_logits),
            )

        public_tensors: tuple[Tensor, ...] = (
            physio_embedding,
            attention_weights,
            arousal_logits,
            valence_logits,
            arousal_probabilities,
            valence_probabilities,
            quadrant_probabilities,
        )
        if quadrant_logits is not None:
            public_tensors += (quadrant_logits,)
        if not all(
            bool(torch.isfinite(tensor).all()) for tensor in public_tensors
        ):
            raise RuntimeError("PhysioEmotionClassifier produced NaN or Inf.")

        return PhysioEmotionClassifierOutput(
            arousal_logits=arousal_logits,
            valence_logits=valence_logits,
            arousal_probabilities=arousal_probabilities,
            valence_probabilities=valence_probabilities,
            quadrant_probabilities=quadrant_probabilities,
            physio_embedding=physio_embedding,
            temporal_attention_weights=attention_weights,
            sample_valid=sample_valid,
            physiology_branch_output=branch_output,
            quadrant_logits=quadrant_logits,
        )


__all__ = [
    "PhysioEmotionClassifier",
    "PhysioEmotionClassifierOutput",
]
