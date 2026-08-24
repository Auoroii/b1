"""Mask-aware speech-only emotion classification."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emotion_model.common import (
    derive_quadrant_probabilities,
    safe_masked_softmax,
    validate_sequence_mask,
)
from emotion_model.speech.speech_branch import (
    AntiNoiseSpeechBranch,
    AntiNoiseSpeechBranchOutput,
)


@dataclass(frozen=True)
class SpeechEmotionClassifierOutput:
    """Outputs from the speech-only emotion classifier.

    Attributes:
        arousal_logits: Arousal logits with shape ``[B, 2]`` in
            ``[low, high]`` order.
        valence_logits: Valence logits with shape ``[B, 2]`` in
            ``[low, high]`` order.
        arousal_probabilities: Softmax probabilities with shape ``[B, 2]``.
        valence_probabilities: Softmax probabilities with shape ``[B, 2]``.
        quadrant_probabilities: Derived probabilities with shape ``[B, 4]``
            ordered as ``[LALV, HALV, LAHV, HAHV]``.
        speech_embedding: Attention-pooled speech representation with shape
            ``[B, speech_hidden_dim]``.
        temporal_attention_weights: Mask-aware weights with shape ``[B, T_s]``.
            Invalid positions are zero and valid rows sum to one.
        speech_branch_output: The exact dependency-injected branch output used
            by the classifier.
        quadrant_logits: Optional independent ablation-head logits with shape
            ``[B, 4]``; ``None`` in the default derived-quadrant configuration.
    """

    arousal_logits: Tensor
    valence_logits: Tensor
    arousal_probabilities: Tensor
    valence_probabilities: Tensor
    quadrant_probabilities: Tensor
    speech_embedding: Tensor
    temporal_attention_weights: Tensor
    speech_branch_output: AntiNoiseSpeechBranchOutput
    quadrant_logits: Tensor | None


class _TemporalAttentionPooling(nn.Module):
    """Learn mask-safe temporal weights and pool ``[B, T, H]`` to ``[B, H]``."""

    def __init__(self, feature_dim: int, attention_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.score_network = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, attention_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(attention_hidden_dim, 1),
        )

    def forward(self, sequence: Tensor, valid_mask: Tensor) -> tuple[Tensor, Tensor]:
        """Pool a sequence while preserving project mask semantics.

        Args:
            sequence: Floating-point tensor with shape ``[B, T, H]``.
            valid_mask: Boolean tensor with shape ``[B, T]`` where
                ``True`` denotes a valid time position.

        Returns:
            ``(embedding, weights)`` with shapes ``[B, H]`` and ``[B, T]``.
            A fully padded row returns finite zeros for both outputs.

        Raises:
            TypeError: If ``sequence`` is not floating point or the mask is not
                boolean.
            ValueError: If shapes/devices differ, the hidden size is wrong, or
                a valid sequence position contains NaN or Inf.

        Padding values are sanitized on a new tensor before scoring. Inputs are
        not modified, and attention remains connected to autograd.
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
        expanded_mask = valid_mask.unsqueeze(-1)
        if not bool(torch.isfinite(sequence[expanded_mask.expand_as(sequence)]).all()):
            raise ValueError("sequence valid positions must contain only finite values.")

        sanitized_sequence = torch.where(
            expanded_mask,
            sequence,
            torch.zeros_like(sequence),
        )
        temporal_logits = self.score_network(sanitized_sequence).squeeze(-1)
        weights = safe_masked_softmax(temporal_logits, valid_mask, dim=1)
        embedding = torch.sum(weights.unsqueeze(-1) * sanitized_sequence, dim=1)
        if not bool(torch.isfinite(weights).all()) or not bool(
            torch.isfinite(embedding).all()
        ):
            raise RuntimeError("temporal attention pooling produced NaN or Inf.")
        return embedding, weights


class SpeechEmotionClassifier(nn.Module):
    """Classify arousal and valence from an anti-noise speech representation.

    Args:
        speech_branch: Dependency-injected :class:`AntiNoiseSpeechBranch`.
        speech_hidden_dim: Hidden size ``H`` of the branch sequence; must be
            positive and match the branch's public fusion output dimension.
        classifier_hidden_dim: Optional positive hidden size for the shared
            classification trunk. When omitted, the trunk remains width ``H``.
        dropout: Dropout probability in ``[0, 1]``.
        enable_independent_quadrant_head: If ``True``, create an independent
            four-class ablation head. Derived quadrant probabilities remain the
            primary output in either configuration.

    Raises:
        TypeError: If the branch or configuration value has an invalid type.
        ValueError: If a dimension is non-positive, dropout is invalid, or the
            declared speech hidden size conflicts with the injected branch.

    All modules are created eagerly. Construction and forward perform no
    pretrained lookup or network access. The classifier does not accept labels
    or compute losses; callers reuse the project's existing loss functions.
    """

    def __init__(
        self,
        speech_branch: AntiNoiseSpeechBranch,
        speech_hidden_dim: int,
        *,
        classifier_hidden_dim: int | None = None,
        dropout: float = 0.1,
        enable_independent_quadrant_head: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(speech_branch, AntiNoiseSpeechBranch):
            raise TypeError(
                "speech_branch must be AntiNoiseSpeechBranch; "
                f"received {type(speech_branch).__name__}."
            )
        self._validate_positive_integer(speech_hidden_dim, name="speech_hidden_dim")
        if classifier_hidden_dim is not None:
            self._validate_positive_integer(
                classifier_hidden_dim,
                name="classifier_hidden_dim",
            )
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise TypeError(f"dropout must be a real number; received {dropout!r}.")
        dropout_value = float(dropout)
        if not math.isfinite(dropout_value) or not 0.0 <= dropout_value <= 1.0:
            raise ValueError(
                f"dropout must be finite and in [0, 1]; received {dropout!r}."
            )
        if not isinstance(enable_independent_quadrant_head, bool):
            raise TypeError("enable_independent_quadrant_head must be boolean.")
        branch_hidden_dim = speech_branch.hierarchical_fusion.speech_hidden_dim
        if speech_hidden_dim != branch_hidden_dim:
            raise ValueError(
                "speech_hidden_dim must match the injected branch output dimension; "
                f"expected {branch_hidden_dim}, received {speech_hidden_dim}."
            )

        self.speech_branch = speech_branch
        self.speech_hidden_dim = speech_hidden_dim
        self.classifier_hidden_dim = classifier_hidden_dim
        self.enable_independent_quadrant_head = enable_independent_quadrant_head
        attention_hidden_dim = classifier_hidden_dim or speech_hidden_dim
        self._temporal_attention_pooling = _TemporalAttentionPooling(
            speech_hidden_dim,
            attention_hidden_dim,
            dropout_value,
        )

        trunk_output_dim = classifier_hidden_dim or speech_hidden_dim
        trunk_layers: list[nn.Module] = [nn.LayerNorm(speech_hidden_dim)]
        if classifier_hidden_dim is not None:
            trunk_layers.append(nn.Linear(speech_hidden_dim, classifier_hidden_dim))
        trunk_layers.extend((nn.GELU(), nn.Dropout(dropout_value)))
        self.classifier_trunk = nn.Sequential(*trunk_layers)
        self.arousal_head = nn.Linear(trunk_output_dim, 2)
        self.valence_head = nn.Linear(trunk_output_dim, 2)
        self.quadrant_head = (
            nn.Linear(trunk_output_dim, 4)
            if enable_independent_quadrant_head
            else None
        )

    @staticmethod
    def _validate_positive_integer(value: int, *, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer; received {value!r}.")
        if value <= 0:
            raise ValueError(f"{name} must be > 0; received {value}.")

    def _validate_branch_output(
        self,
        output: AntiNoiseSpeechBranchOutput,
        *,
        batch_size: int,
    ) -> None:
        sequence = output.speech_sequence
        mask = output.speech_mask
        if not isinstance(sequence, Tensor):
            raise RuntimeError("speech_branch speech_sequence must be a Tensor.")
        if (
            sequence.ndim != 3
            or sequence.shape[0] != batch_size
            or sequence.shape[-1] != self.speech_hidden_dim
        ):
            raise RuntimeError(
                "speech_branch speech_sequence must have shape "
                f"[{batch_size}, T_s, {self.speech_hidden_dim}]; "
                f"received {tuple(sequence.shape)}."
            )
        if not sequence.is_floating_point():
            raise RuntimeError("speech_branch speech_sequence must be floating point.")
        if not isinstance(mask, Tensor):
            raise RuntimeError("speech_branch speech_mask must be a Tensor.")
        try:
            validate_sequence_mask(sequence, mask)
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                "speech_branch speech_mask must be bool [B, T_s] with True=valid."
            ) from error

        expected_valid = mask.any(dim=1)
        sample_valid = output.sample_valid
        if (
            not isinstance(sample_valid, Tensor)
            or sample_valid.dtype != torch.bool
            or tuple(sample_valid.shape) != (batch_size,)
            or sample_valid.device != sequence.device
            or not torch.equal(sample_valid, expected_valid)
        ):
            raise RuntimeError(
                "speech_branch sample_valid must equal speech_mask.any(dim=1)."
            )
        if not bool(sample_valid.all()):
            raise RuntimeError(
                "SpeechEmotionClassifier requires valid speech for every sample; "
                "missing speech must be handled by a future multimodal scheduler."
            )
        expanded_mask = mask.unsqueeze(-1).expand_as(sequence)
        if not bool(torch.isfinite(sequence[expanded_mask]).all()):
            raise RuntimeError(
                "speech_branch speech_sequence contains NaN or Inf at valid positions."
            )
        invalid_values = sequence[~expanded_mask]
        if not torch.equal(invalid_values, torch.zeros_like(invalid_values)):
            raise RuntimeError(
                "speech_branch speech_sequence must be exactly zero at invalid positions."
            )

    def forward(
        self,
        waveform: Tensor,
        speech_attention_mask: Tensor,
        *,
        sample_rate: int | None = None,
        speech_quality_features: Tensor | None = None,
        speech_quality_prior: Tensor | None = None,
    ) -> SpeechEmotionClassifierOutput:
        """Run speech representation, temporal pooling, and emotion heads.

        Args:
            waveform: Floating-point raw speech tensor with shape ``[B, L]``.
            speech_attention_mask: Boolean right-padding mask with shape
                ``[B, L]`` and project semantics ``True=valid``.
            sample_rate: Optional rate validated by the injected WavLM encoder.
            speech_quality_features: Optional observable features ``[B, Q_s]``
                forwarded unchanged to the speech branch.
            speech_quality_prior: Optional observable prior ``[B, 1]``
                forwarded unchanged to the speech branch.

        Returns:
            :class:`SpeechEmotionClassifierOutput` with binary logits and
            probabilities ``[B, 2]``, derived quadrant probabilities ``[B, 4]``,
            embedding ``[B, H]``, and temporal weights ``[B, T_s]``. The
            optional independent quadrant logits are ``[B, 4]`` or ``None``.

        Raises:
            TypeError: If raw inputs violate the injected branch contract.
            ValueError: If raw shapes, masks, sample rate, or quality inputs
                violate the branch contract.
            RuntimeError: If the branch returns the wrong output type or an
                inconsistent, invalid, non-finite, or nonzero-padded sequence.

        The branch is invoked exactly once. Inputs and branch outputs are not
        modified. No labels, loss calculation, time interpolation, or extra
        WavLM execution occurs in this method.
        """
        branch_output = self.speech_branch(
            waveform,
            speech_attention_mask,
            sample_rate=sample_rate,
            speech_quality_features=speech_quality_features,
            speech_quality_prior=speech_quality_prior,
        )
        if not isinstance(branch_output, AntiNoiseSpeechBranchOutput):
            raise RuntimeError(
                "speech_branch must return AntiNoiseSpeechBranchOutput; "
                f"received {type(branch_output).__name__}."
            )
        if not isinstance(waveform, Tensor) or waveform.ndim < 1:
            raise RuntimeError(
                "speech_branch accepted an input without a valid waveform batch."
            )
        self._validate_branch_output(branch_output, batch_size=waveform.shape[0])

        speech_embedding, attention_weights = self._temporal_attention_pooling(
            branch_output.speech_sequence,
            branch_output.speech_mask,
        )
        classifier_feature = self.classifier_trunk(speech_embedding)
        arousal_logits = self.arousal_head(classifier_feature)
        valence_logits = self.valence_head(classifier_feature)
        arousal_probabilities = torch.softmax(arousal_logits, dim=-1)
        valence_probabilities = torch.softmax(valence_logits, dim=-1)
        quadrant_probabilities = derive_quadrant_probabilities(
            arousal_probabilities,
            valence_probabilities,
        )
        quadrant_logits = (
            self.quadrant_head(classifier_feature)
            if self.quadrant_head is not None
            else None
        )
        public_tensors: tuple[Tensor, ...] = (
            speech_embedding,
            attention_weights,
            arousal_logits,
            valence_logits,
            arousal_probabilities,
            valence_probabilities,
            quadrant_probabilities,
        )
        if quadrant_logits is not None:
            public_tensors += (quadrant_logits,)
        if not all(bool(torch.isfinite(tensor).all()) for tensor in public_tensors):
            raise RuntimeError("SpeechEmotionClassifier produced NaN or Inf.")

        return SpeechEmotionClassifierOutput(
            arousal_logits=arousal_logits,
            valence_logits=valence_logits,
            arousal_probabilities=arousal_probabilities,
            valence_probabilities=valence_probabilities,
            quadrant_probabilities=quadrant_probabilities,
            speech_embedding=speech_embedding,
            temporal_attention_weights=attention_weights,
            speech_branch_output=branch_output,
            quadrant_logits=quadrant_logits,
        )
