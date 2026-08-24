"""Mask-safe physiology reliability and learned gate score estimation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emotion_model.common import masked_mean_std

_QUALITY_ADJUSTED_RELIABILITY = "quality_adjusted_reliability"
_LEARNED_GATE_SCORE = "learned_gate_score"


@dataclass(frozen=True)
class PhysioReliabilityOutput:
    """Physiology gate output with an explicit score interpretation.

    Attributes:
        physio_reliability: Floating tensor ``[B, 1]``. Fully missing samples
            contain finite exact zeros.
        learned_correction: Floating tensor ``[B, 1]`` bounded by the
            estimator's ``max_logit_correction``. Without a quality prior this
            is diagnostic only, not an applied correction to an observed
            prior.
        quality_prior: Caller-provided tensor ``[B, 1]``, or ``None``. Public
            boundary values zero and one are preserved exactly.
        sample_valid: Boolean tensor ``[B]`` indicating whether each sample
            has at least one valid physiology time point.
        score_type: ``"quality_adjusted_reliability"`` when a prior is
            supplied, otherwise ``"learned_gate_score"``.
    """

    physio_reliability: Tensor
    learned_correction: Tensor
    quality_prior: Tensor | None
    sample_valid: Tensor
    score_type: str


class PhysioReliabilityEstimator(nn.Module):
    """Estimate a physiology gate or quality-adjusted reliability score.

    With an explicit observable ``physio_quality_prior`` in ``[0, 1]``, this
    module applies a bounded learned correction in logit space. The resulting
    quality-adjusted physiology reliability score is not claimed to be
    calibrated, a true reliability probability, medical-grade signal quality,
    or a diagnostic judgment.

    Without a prior, the sigmoid output is only a learned physiology gate
    score. No synthetic 0.5 prior is created. ``channel_coverage`` is an
    observable valid-channel availability fraction, not reliability.

    Args:
        temporal_dim: Positive final dimension ``H`` of
            ``physio_sequence [B, T, H]``.
        quality_feature_dim: Optional positive quality-feature dimension
            ``Q``. When configured but omitted from a forward call, the
            quality projection is skipped and only sequence/coverage
            statistics are used.
        hidden_dim: Positive compact context width. Defaults to
            ``temporal_dim``.
        dropout: Context dropout probability in ``[0, 1)``.
        max_logit_correction: Finite positive bound used as
            ``bound * tanh(raw_logit)``.
        prior_epsilon: Numerical protection in ``(0, 0.5)`` used only for
            internal prior-logit computation.

    Raises:
        TypeError: If a configuration value has an invalid type.
        ValueError: If a dimension or numeric value violates its range.

    The final output layer is initialized to zero. Initially, valid samples
    without a prior score exactly 0.5, interior priors pass through unchanged,
    and learned correction is zero. Priors at zero or one remain unchanged in
    the public output but are epsilon-protected internally. On the first
    backward pass, the output layer can receive nonzero gradient while earlier
    context layers and inputs normally receive zero gradient. Once the output
    weight changes, gradient reaches the full context path.
    """

    _EXTRA_STATE_VERSION = 1
    _SCORE_POLICY_VERSION = "logit_prior_plus_bounded_correction_v1"

    def __init__(
        self,
        temporal_dim: int,
        *,
        quality_feature_dim: int | None = None,
        hidden_dim: int | None = None,
        dropout: float = 0.1,
        max_logit_correction: float = 2.0,
        prior_epsilon: float = 1e-4,
    ) -> None:
        super().__init__()
        self._validate_positive_integer(temporal_dim, name="temporal_dim")
        if quality_feature_dim is not None:
            self._validate_positive_integer(
                quality_feature_dim,
                name="quality_feature_dim",
            )
        if hidden_dim is None:
            resolved_hidden_dim = temporal_dim
        else:
            self._validate_positive_integer(hidden_dim, name="hidden_dim")
            resolved_hidden_dim = hidden_dim
        dropout_value = self._validate_dropout(dropout)
        correction_bound = self._validate_positive_real(
            max_logit_correction,
            name="max_logit_correction",
        )
        epsilon = self._validate_prior_epsilon(prior_epsilon)

        self.temporal_dim = temporal_dim
        self.quality_feature_dim = quality_feature_dim
        self.hidden_dim = resolved_hidden_dim
        self.dropout = dropout_value
        self.max_logit_correction = correction_bound
        self.prior_epsilon = epsilon
        self.score_policy_version = self._SCORE_POLICY_VERSION
        self.base_context_dim = 2 * temporal_dim + 2

        self.base_context_network = nn.Sequential(
            nn.LayerNorm(self.base_context_dim),
            nn.Linear(self.base_context_dim, resolved_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_value),
        )
        if quality_feature_dim is None:
            self.quality_projection: nn.Sequential | None = None
        else:
            quality_normalization: nn.Module
            if quality_feature_dim == 1:
                quality_normalization = nn.Identity()
            else:
                quality_normalization = nn.LayerNorm(quality_feature_dim)
            self.quality_projection = nn.Sequential(
                quality_normalization,
                nn.Linear(quality_feature_dim, resolved_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout_value),
            )
        self.output_layer = nn.Linear(resolved_hidden_dim, 1)
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    @staticmethod
    def _validate_positive_integer(value: int, *, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer; received {value!r}.")
        if value <= 0:
            raise ValueError(f"{name} must be > 0; received {value}.")

    @staticmethod
    def _validate_dropout(value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"dropout must be a real number; received {value!r}.")
        numeric = float(value)
        if not math.isfinite(numeric) or not 0.0 <= numeric < 1.0:
            raise ValueError("dropout must be finite and in [0, 1).")
        return numeric

    @staticmethod
    def _validate_positive_real(value: float, *, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number; received {value!r}.")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0.0:
            raise ValueError(f"{name} must be finite and > 0.")
        return numeric

    @staticmethod
    def _validate_prior_epsilon(value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"prior_epsilon must be a real number; received {value!r}."
            )
        numeric = float(value)
        if not math.isfinite(numeric) or not 0.0 < numeric < 0.5:
            raise ValueError("prior_epsilon must be finite and in (0, 0.5).")
        return numeric

    def _configuration_fingerprint(self) -> tuple[object, ...]:
        return (
            self._EXTRA_STATE_VERSION,
            self.temporal_dim,
            self.quality_feature_dim,
            self.hidden_dim,
            self.dropout,
            self.max_logit_correction,
            self.prior_epsilon,
            self.score_policy_version,
        )

    def get_extra_state(self) -> dict[str, object]:
        """Return construction semantics for strict checkpoint validation.

        Returns:
            Mapping containing dimensions, dropout, correction/prior policy,
            and state versions. It contains no sequence, mask, coverage,
            quality feature, prior, path, or learned context value.
        """
        (
            state_version,
            temporal_dim,
            quality_feature_dim,
            hidden_dim,
            dropout,
            max_logit_correction,
            prior_epsilon,
            score_policy_version,
        ) = self._configuration_fingerprint()
        return {
            "state_version": state_version,
            "temporal_dim": temporal_dim,
            "quality_feature_dim": quality_feature_dim,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "max_logit_correction": max_logit_correction,
            "prior_epsilon": prior_epsilon,
            "score_policy_version": score_policy_version,
        }

    def set_extra_state(self, state: object) -> None:
        """Validate loaded state without replacing constructor configuration.

        Args:
            state: Extra state emitted by :meth:`get_extra_state`.

        Returns:
            ``None``.

        Raises:
            RuntimeError: If state is malformed or configuration differs.
        """
        if not isinstance(state, Mapping):
            raise RuntimeError(
                "PhysioReliabilityEstimator extra state must be a mapping."
            )
        if dict(state) != self.get_extra_state():
            raise RuntimeError(
                "PhysioReliabilityEstimator state configuration does not "
                "match the constructed score policy or architecture."
            )

    def _validate_parameter_compatibility(self, physio_sequence: Tensor) -> None:
        parameters = tuple(self.parameters())
        if not parameters:
            raise RuntimeError(
                "PhysioReliabilityEstimator unexpectedly has no parameters."
            )
        for parameter in parameters:
            if parameter.device != physio_sequence.device:
                raise ValueError(
                    "PhysioReliabilityEstimator parameters and "
                    "physio_sequence must share a device."
                )
            if parameter.dtype != physio_sequence.dtype:
                raise ValueError(
                    "PhysioReliabilityEstimator parameters and "
                    "physio_sequence must share dtype; received "
                    f"{parameter.dtype} and {physio_sequence.dtype}."
                )

    def _validate_quality_features(
        self,
        quality_features: Tensor | None,
        *,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if self.quality_feature_dim is None:
            if quality_features is not None:
                raise ValueError(
                    "physio_quality_features must be None when "
                    "quality_feature_dim is not configured."
                )
            return
        if quality_features is None:
            return
        if not isinstance(quality_features, Tensor):
            raise TypeError(
                "physio_quality_features must be a floating Tensor with shape "
                "[B, quality_feature_dim]."
            )
        expected_shape = (batch_size, self.quality_feature_dim)
        if quality_features.ndim != 2 or tuple(
            quality_features.shape
        ) != expected_shape:
            raise ValueError(
                "physio_quality_features must have exact shape "
                f"{expected_shape}; received {tuple(quality_features.shape)}."
            )
        if not quality_features.is_floating_point():
            raise TypeError(
                "physio_quality_features must be floating point; "
                f"received {quality_features.dtype}."
            )
        if quality_features.dtype != dtype:
            raise TypeError(
                "physio_quality_features and physio_sequence must share dtype; "
                f"received {quality_features.dtype} and {dtype}."
            )
        if quality_features.device != device:
            raise ValueError(
                "physio_quality_features and physio_sequence must share a "
                "device."
            )
        if not bool(torch.isfinite(quality_features).all()):
            raise ValueError(
                "physio_quality_features must contain only finite values."
            )

    @staticmethod
    def _validate_quality_prior(
        quality_prior: Tensor | None,
        *,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if quality_prior is None:
            return
        if not isinstance(quality_prior, Tensor):
            raise TypeError(
                "physio_quality_prior must be a floating Tensor with shape "
                "[B, 1]."
            )
        expected_shape = (batch_size, 1)
        if quality_prior.ndim != 2 or tuple(
            quality_prior.shape
        ) != expected_shape:
            raise ValueError(
                "physio_quality_prior must have exact shape "
                f"{expected_shape}; received {tuple(quality_prior.shape)}."
            )
        if not quality_prior.is_floating_point():
            raise TypeError(
                "physio_quality_prior must be floating point; "
                f"received {quality_prior.dtype}."
            )
        if quality_prior.dtype != dtype:
            raise TypeError(
                "physio_quality_prior and physio_sequence must share dtype; "
                f"received {quality_prior.dtype} and {dtype}."
            )
        if quality_prior.device != device:
            raise ValueError(
                "physio_quality_prior and physio_sequence must share a device."
            )
        if not bool(torch.isfinite(quality_prior).all()):
            raise ValueError(
                "physio_quality_prior must contain only finite values."
            )
        if bool(((quality_prior < 0.0) | (quality_prior > 1.0)).any()):
            raise ValueError(
                "physio_quality_prior values must lie in the closed interval "
                "[0, 1]."
            )

    def forward(
        self,
        physio_sequence: Tensor,
        physio_time_mask: Tensor,
        channel_coverage: Tensor,
        physio_quality_features: Tensor | None = None,
        physio_quality_prior: Tensor | None = None,
    ) -> PhysioReliabilityOutput:
        """Estimate a mask-safe physiology gate or quality-adjusted score.

        Args:
            physio_sequence: Floating tensor ``[B, T, temporal_dim]``. Values
                at valid positions must be finite; invalid placeholders may be
                arbitrary.
            physio_time_mask: Boolean tensor ``[B, T]`` with ``True=valid``.
            channel_coverage: Floating availability fraction ``[B, T, 1]`` in
                ``[0, 1]`` at valid times, matching sequence dtype/device.
            physio_quality_features: Optional finite tensor
                ``[B, quality_feature_dim]``. When configured but omitted, its
                projection is skipped rather than replaced by a claimed
                observation.
            physio_quality_prior: Optional finite tensor ``[B, 1]`` in
                ``[0, 1]``. It is used only after learned context scoring.

        Returns:
            :class:`PhysioReliabilityOutput`. Reliability and correction have
            shape ``[B, 1]``; sample validity has shape ``[B]``. Fully missing
            samples return exact zero reliability and correction. A supplied
            prior is returned without clamp or modification.

        Raises:
            TypeError: If tensor or dtype contracts are invalid.
            ValueError: If ranks, shapes, devices, parameter compatibility,
                valid-value ranges, or optional-input contracts are invalid.
            RuntimeError: If statistics disagree on validity or validated
                finite inputs produce non-finite public outputs.

        Sequence and coverage statistics use the common masked population
        mean/std utility. Invalid placeholders are first removed with
        ``torch.where``; inputs are never modified, detached, moved to CPU, or
        converted to NumPy.
        """
        if not isinstance(physio_sequence, Tensor):
            raise TypeError("physio_sequence must be a Tensor.")
        if physio_sequence.ndim != 3:
            raise ValueError(
                "physio_sequence must have exact shape [B, T, temporal_dim]; "
                f"received {tuple(physio_sequence.shape)}."
            )
        if not physio_sequence.is_floating_point():
            raise TypeError(
                "physio_sequence must be floating point; "
                f"received {physio_sequence.dtype}."
            )
        batch_size, time_steps, hidden_dim = physio_sequence.shape
        if batch_size <= 0:
            raise ValueError("physio_sequence batch size B must be > 0.")
        if time_steps <= 0:
            raise ValueError("physio_sequence time size T must be > 0.")
        if hidden_dim != self.temporal_dim:
            raise ValueError(
                "physio_sequence hidden size must match temporal_dim; "
                f"expected {self.temporal_dim}, received {hidden_dim}."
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
        if not isinstance(channel_coverage, Tensor):
            raise TypeError("channel_coverage must be a Tensor.")
        expected_coverage_shape = (batch_size, time_steps, 1)
        if channel_coverage.ndim != 3 or tuple(
            channel_coverage.shape
        ) != expected_coverage_shape:
            raise ValueError(
                "channel_coverage must have exact shape "
                f"{expected_coverage_shape}; received "
                f"{tuple(channel_coverage.shape)}."
            )
        if not channel_coverage.is_floating_point():
            raise TypeError(
                "channel_coverage must be floating point; "
                f"received {channel_coverage.dtype}."
            )
        if physio_time_mask.device != physio_sequence.device:
            raise ValueError(
                "physio_time_mask and physio_sequence must share a device."
            )
        if channel_coverage.device != physio_sequence.device:
            raise ValueError(
                "channel_coverage and physio_sequence must share a device."
            )
        if channel_coverage.dtype != physio_sequence.dtype:
            raise TypeError(
                "channel_coverage and physio_sequence must share dtype; "
                f"received {channel_coverage.dtype} and "
                f"{physio_sequence.dtype}."
            )
        self._validate_parameter_compatibility(physio_sequence)

        valid_sequence = physio_sequence[physio_time_mask]
        if not bool(torch.isfinite(valid_sequence).all()):
            raise ValueError(
                "physio_sequence at valid positions must contain only finite "
                "values."
            )
        valid_coverage = channel_coverage[physio_time_mask]
        if not bool(torch.isfinite(valid_coverage).all()):
            raise ValueError(
                "channel_coverage at valid positions must contain only finite "
                "values."
            )
        if bool(((valid_coverage < 0.0) | (valid_coverage > 1.0)).any()):
            raise ValueError(
                "channel_coverage at valid positions must lie in [0, 1]."
            )
        self._validate_quality_features(
            physio_quality_features,
            batch_size=batch_size,
            dtype=physio_sequence.dtype,
            device=physio_sequence.device,
        )
        self._validate_quality_prior(
            physio_quality_prior,
            batch_size=batch_size,
            dtype=physio_sequence.dtype,
            device=physio_sequence.device,
        )

        expanded_mask = physio_time_mask.unsqueeze(-1)
        safe_sequence = torch.where(
            expanded_mask,
            physio_sequence,
            torch.zeros_like(physio_sequence),
        )
        safe_coverage = torch.where(
            expanded_mask,
            channel_coverage,
            torch.zeros_like(channel_coverage),
        )
        sequence_statistics, sample_valid = masked_mean_std(
            safe_sequence,
            physio_time_mask,
        )
        coverage_statistics, coverage_sample_valid = masked_mean_std(
            safe_coverage,
            physio_time_mask,
        )
        if not torch.equal(sample_valid, coverage_sample_valid):
            raise RuntimeError(
                "Sequence and coverage statistics returned inconsistent "
                "sample validity."
            )
        base_context = torch.cat(
            (sequence_statistics, coverage_statistics),
            dim=-1,
        )
        context_hidden = self.base_context_network(base_context)
        if physio_quality_features is not None:
            if self.quality_projection is None:
                raise RuntimeError(
                    "Quality projection is unavailable despite validated "
                    "quality features."
                )
            context_hidden = context_hidden + self.quality_projection(
                physio_quality_features
            )
        raw_learned_logit = self.output_layer(context_hidden)
        learned_correction = self.max_logit_correction * torch.tanh(
            raw_learned_logit
        )

        if physio_quality_prior is None:
            physio_reliability = torch.sigmoid(raw_learned_logit)
            quality_prior = None
            score_type = _LEARNED_GATE_SCORE
        else:
            computational_prior = physio_quality_prior.clamp(
                min=self.prior_epsilon,
                max=1.0 - self.prior_epsilon,
            )
            prior_logit = torch.log(computational_prior) - torch.log1p(
                -computational_prior
            )
            physio_reliability = torch.sigmoid(
                prior_logit + learned_correction
            )
            quality_prior = physio_quality_prior
            score_type = _QUALITY_ADJUSTED_RELIABILITY

        valid_rows = sample_valid.unsqueeze(1)
        physio_reliability = torch.where(
            valid_rows,
            physio_reliability,
            torch.zeros_like(physio_reliability),
        )
        learned_correction = torch.where(
            valid_rows,
            learned_correction,
            torch.zeros_like(learned_correction),
        )
        expected_output_shape = (batch_size, 1)
        if tuple(physio_reliability.shape) != expected_output_shape:
            raise RuntimeError(
                "physio_reliability shape mismatch; expected "
                f"{expected_output_shape}, received "
                f"{tuple(physio_reliability.shape)}."
            )
        if tuple(learned_correction.shape) != expected_output_shape:
            raise RuntimeError(
                "learned_correction shape mismatch; expected "
                f"{expected_output_shape}, received "
                f"{tuple(learned_correction.shape)}."
            )
        if not bool(torch.isfinite(physio_reliability).all()):
            raise RuntimeError(
                "PhysioReliabilityEstimator produced non-finite reliability."
            )
        if not bool(torch.isfinite(learned_correction).all()):
            raise RuntimeError(
                "PhysioReliabilityEstimator produced non-finite correction."
            )

        return PhysioReliabilityOutput(
            physio_reliability=physio_reliability,
            learned_correction=learned_correction,
            quality_prior=quality_prior,
            sample_valid=sample_valid,
            score_type=score_type,
        )


__all__ = ["PhysioReliabilityEstimator", "PhysioReliabilityOutput"]
