"""Mask-safe speech reliability and learned gate score estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emotion_model.common import masked_mean_std, validate_sequence_mask

_QUALITY_ADJUSTED_RELIABILITY = "quality_adjusted_reliability"
_LEARNED_GATE_SCORE = "learned_gate_score"


def _validate_positive_int(value: int, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer; received {value!r}.")
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero; received {value}.")


def _validate_real(value: float, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number; received {value!r}.")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite; received {normalized}.")
    return normalized


@dataclass(frozen=True)
class SpeechReliabilityOutput:
    """Speech gate output with an explicit score interpretation.

    Attributes:
        speech_reliability: Floating-point tensor with shape ``[B, 1]``.
            Fully padded samples are exact finite zeros.
        learned_correction: Floating-point tensor with shape ``[B, 1]`` and
            values bounded by ``max_logit_correction``. Without a quality
            prior, this is diagnostic only and is not an applied correction.
        quality_prior: The caller-provided tensor with shape ``[B, 1]``, or
            ``None`` when no observable prior was supplied. Boundary values
            zero and one are preserved in this public output.
        sample_valid: Boolean tensor with shape ``[B]``. ``True`` means the
            sample contains at least one valid speech frame.
        score_type: ``"quality_adjusted_reliability"`` when a prior was
            supplied, otherwise ``"learned_gate_score"``.
    """

    speech_reliability: Tensor
    learned_correction: Tensor
    quality_prior: Tensor | None
    sample_valid: Tensor
    score_type: str


class SpeechReliabilityEstimator(nn.Module):
    """Estimate a quality-adjusted score or a learned speech gate score.

    With an explicit observable ``speech_quality_prior`` in ``[0, 1]``, the
    module applies a bounded learned correction in logit space and returns a
    quality-adjusted speech reliability score. This score is not claimed to be
    calibrated without separate calibration experiments. Without a prior, the
    sigmoid output is only a learned speech gate score, not true or calibrated
    reliability. The module performs no speech enhancement or waveform
    recovery.

    Args:
        speech_hidden_dim: Final dimension H of ``speech_sequence [B, T_s, H]``.
        condition_dim: Dimension C of ``noise_condition [B, C]``.
        quality_feature_dim: Optional quality-feature dimension Q. If
            configured but omitted in a forward call, its context segment is
            internally zero so only sequence statistics and condition are
            used; this is not presented as an observed quality vector.
        hidden_dim: Width of the compact context MLP. Defaults to
            ``speech_hidden_dim``.
        dropout: MLP dropout probability in ``[0, 1]``.
        max_logit_correction: Positive bound applied as
            ``max_logit_correction * tanh(raw_learned_logit)``.
        prior_epsilon: Numerical protection in ``(0, 0.5)`` used only when
            computing the logit of a supplied prior.

    Raises:
        TypeError: If a constructor argument has an invalid type.
        ValueError: If a dimension or numeric range is invalid.

    The raw-logit output layer is initialized to zero. Initially, valid samples
    without a prior score exactly 0.5, while interior priors pass through
    unchanged and the learned correction is zero. Priors equal to zero or one
    are epsilon-protected only for internal logit computation. On the first
    backward pass the output layer can receive gradient, while earlier MLP
    layers and context inputs receive zero gradient because the output weight
    is zero. Once that weight changes, gradients reach the full context path.
    """

    def __init__(
        self,
        speech_hidden_dim: int,
        condition_dim: int,
        *,
        quality_feature_dim: int | None = None,
        hidden_dim: int | None = None,
        dropout: float = 0.1,
        max_logit_correction: float = 2.0,
        prior_epsilon: float = 1e-4,
    ) -> None:
        super().__init__()
        _validate_positive_int(speech_hidden_dim, name="speech_hidden_dim")
        _validate_positive_int(condition_dim, name="condition_dim")
        if quality_feature_dim is not None:
            _validate_positive_int(
                quality_feature_dim,
                name="quality_feature_dim",
            )
        if hidden_dim is None:
            hidden_dim = speech_hidden_dim
        else:
            _validate_positive_int(hidden_dim, name="hidden_dim")
        dropout_probability = _validate_real(dropout, name="dropout")
        if not 0.0 <= dropout_probability <= 1.0:
            raise ValueError(
                "dropout must be between 0 and 1 inclusive; "
                f"received {dropout_probability}."
            )
        correction_bound = _validate_real(
            max_logit_correction,
            name="max_logit_correction",
        )
        if correction_bound <= 0.0:
            raise ValueError(
                "max_logit_correction must be greater than zero; "
                f"received {correction_bound}."
            )
        epsilon = _validate_real(prior_epsilon, name="prior_epsilon")
        if not 0.0 < epsilon < 0.5:
            raise ValueError(
                "prior_epsilon must lie strictly between 0 and 0.5; "
                f"received {epsilon}."
            )

        self.speech_hidden_dim = speech_hidden_dim
        self.condition_dim = condition_dim
        self.quality_feature_dim = quality_feature_dim
        self.hidden_dim = hidden_dim
        self.max_logit_correction = correction_bound
        self.prior_epsilon = epsilon
        self.context_dim = (
            2 * speech_hidden_dim
            + condition_dim
            + (quality_feature_dim if quality_feature_dim is not None else 0)
        )

        self.context_network = nn.Sequential(
            nn.LayerNorm(self.context_dim),
            nn.Linear(self.context_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_probability),
            nn.Linear(hidden_dim, 1),
        )
        output_layer = self.context_network[-1]
        if not isinstance(output_layer, nn.Linear):
            raise RuntimeError("Reliability output layer is not linear.")
        nn.init.zeros_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)

    def _validate_noise_condition(
        self,
        noise_condition: Tensor,
        *,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if not isinstance(noise_condition, Tensor):
            raise TypeError(
                "noise_condition must be a floating-point Tensor with shape "
                "[B, condition_dim]."
            )
        expected_shape = (batch_size, self.condition_dim)
        if noise_condition.ndim != 2 or tuple(noise_condition.shape) != expected_shape:
            raise ValueError(
                "noise_condition must have exact shape "
                f"{expected_shape}; received {tuple(noise_condition.shape)}."
            )
        if not noise_condition.is_floating_point():
            raise TypeError(
                "noise_condition must be floating point; "
                f"received {noise_condition.dtype}."
            )
        if noise_condition.dtype != dtype:
            raise TypeError(
                "noise_condition and speech_sequence must have the same dtype; "
                f"received {noise_condition.dtype} and {dtype}."
            )
        if noise_condition.device != device:
            raise ValueError(
                "noise_condition and speech_sequence must be on the same device; "
                f"received {noise_condition.device} and {device}."
            )
        if not bool(torch.isfinite(noise_condition).all()):
            raise ValueError("noise_condition must contain only finite values.")

    def _validate_quality_features(
        self,
        speech_quality_features: Tensor | None,
        *,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if self.quality_feature_dim is None:
            if speech_quality_features is not None:
                raise ValueError(
                    "speech_quality_features must be None when "
                    "quality_feature_dim is not configured."
                )
            return
        if speech_quality_features is None:
            return
        if not isinstance(speech_quality_features, Tensor):
            raise TypeError(
                "speech_quality_features must be a floating-point Tensor with "
                "shape [B, quality_feature_dim]."
            )
        expected_shape = (batch_size, self.quality_feature_dim)
        if (
            speech_quality_features.ndim != 2
            or tuple(speech_quality_features.shape) != expected_shape
        ):
            raise ValueError(
                "speech_quality_features must have exact shape "
                f"{expected_shape}; received "
                f"{tuple(speech_quality_features.shape)}."
            )
        if not speech_quality_features.is_floating_point():
            raise TypeError(
                "speech_quality_features must be floating point; "
                f"received {speech_quality_features.dtype}."
            )
        if speech_quality_features.dtype != dtype:
            raise TypeError(
                "speech_quality_features and speech_sequence must have the same "
                f"dtype; received {speech_quality_features.dtype} and {dtype}."
            )
        if speech_quality_features.device != device:
            raise ValueError(
                "speech_quality_features and speech_sequence must be on the same "
                f"device; received {speech_quality_features.device} and {device}."
            )
        if not bool(torch.isfinite(speech_quality_features).all()):
            raise ValueError(
                "speech_quality_features must contain only finite values."
            )

    def _validate_quality_prior(
        self,
        speech_quality_prior: Tensor | None,
        *,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if speech_quality_prior is None:
            return
        if not isinstance(speech_quality_prior, Tensor):
            raise TypeError(
                "speech_quality_prior must be a floating-point Tensor with "
                "shape [B, 1]."
            )
        expected_shape = (batch_size, 1)
        if (
            speech_quality_prior.ndim != 2
            or tuple(speech_quality_prior.shape) != expected_shape
        ):
            raise ValueError(
                "speech_quality_prior must have exact shape "
                f"{expected_shape}; received {tuple(speech_quality_prior.shape)}."
            )
        if not speech_quality_prior.is_floating_point():
            raise TypeError(
                "speech_quality_prior must be floating point; "
                f"received {speech_quality_prior.dtype}."
            )
        if speech_quality_prior.dtype != dtype:
            raise TypeError(
                "speech_quality_prior and speech_sequence must have the same dtype; "
                f"received {speech_quality_prior.dtype} and {dtype}."
            )
        if speech_quality_prior.device != device:
            raise ValueError(
                "speech_quality_prior and speech_sequence must be on the same "
                f"device; received {speech_quality_prior.device} and {device}."
            )
        if not bool(torch.isfinite(speech_quality_prior).all()):
            raise ValueError("speech_quality_prior must contain only finite values.")
        if bool(
            ((speech_quality_prior < 0.0) | (speech_quality_prior > 1.0)).any()
        ):
            raise ValueError(
                "speech_quality_prior values must lie in the closed interval [0, 1]."
            )

    def forward(
        self,
        speech_sequence: Tensor,
        noise_condition: Tensor,
        speech_mask: Tensor,
        speech_quality_features: Tensor | None = None,
        speech_quality_prior: Tensor | None = None,
    ) -> SpeechReliabilityOutput:
        """Estimate a mask-safe speech gate or quality-adjusted score.

        Args:
            speech_sequence: Floating-point tensor with exact shape
                ``[B, T_s, speech_hidden_dim]``. Values at valid positions must
                be finite; padding may contain arbitrary values.
            noise_condition: Finite floating-point tensor with exact shape
                ``[B, condition_dim]`` and the same dtype/device as the
                sequence.
            speech_mask: Boolean tensor with exact shape ``[B, T_s]`` where
                ``True`` means valid and ``False`` means padding.
            speech_quality_features: Optional finite tensor with shape
                ``[B, quality_feature_dim]`` and matching dtype/device.
            speech_quality_prior: Optional finite tensor with shape ``[B, 1]``,
                matching dtype/device, and values in ``[0, 1]``.

        Returns:
            :class:`SpeechReliabilityOutput`. Reliability and correction have
            shape ``[B, 1]``; ``sample_valid`` has shape ``[B]``. A fully
            padded sample returns exact zero reliability and correction. The
            original prior tensor is returned unchanged when supplied.

        Raises:
            TypeError: If tensor or dtype contracts are violated.
            ValueError: If ranks, shapes, devices, finite-value requirements,
                optional-feature configuration, or prior range are invalid.
            RuntimeError: If finite validated inputs produce non-finite public
                scores.

        Statistics are computed with masked population mean/std. Padding is
        removed with ``torch.where`` inside that common utility, so NaN and Inf
        padding cannot contaminate the context and inputs are not modified.
        """
        if not isinstance(speech_sequence, Tensor):
            raise TypeError(
                "speech_sequence must be a floating-point Tensor with shape "
                "[B, T_s, speech_hidden_dim]."
            )
        if speech_sequence.ndim != 3:
            raise ValueError(
                "speech_sequence must have exact shape "
                "[B, T_s, speech_hidden_dim]; "
                f"received {tuple(speech_sequence.shape)}."
            )
        if not speech_sequence.is_floating_point():
            raise TypeError(
                "speech_sequence must be floating point; "
                f"received {speech_sequence.dtype}."
            )
        if speech_sequence.shape[-1] != self.speech_hidden_dim:
            raise ValueError(
                "speech_sequence hidden dimension must equal "
                f"speech_hidden_dim={self.speech_hidden_dim}; "
                f"received {speech_sequence.shape[-1]}."
            )
        if not isinstance(speech_mask, Tensor):
            raise TypeError(
                "speech_mask must be a boolean Tensor with shape [B, T_s]."
            )
        validate_sequence_mask(speech_sequence, speech_mask)
        valid_value_mask = speech_mask.unsqueeze(-1).expand_as(speech_sequence)
        if bool((valid_value_mask & ~torch.isfinite(speech_sequence)).any()):
            raise ValueError(
                "speech_sequence contains NaN or Inf at a valid time position."
            )

        batch_size = speech_sequence.shape[0]
        self._validate_noise_condition(
            noise_condition,
            batch_size=batch_size,
            dtype=speech_sequence.dtype,
            device=speech_sequence.device,
        )
        self._validate_quality_features(
            speech_quality_features,
            batch_size=batch_size,
            dtype=speech_sequence.dtype,
            device=speech_sequence.device,
        )
        self._validate_quality_prior(
            speech_quality_prior,
            batch_size=batch_size,
            dtype=speech_sequence.dtype,
            device=speech_sequence.device,
        )

        speech_statistics, sample_valid = masked_mean_std(
            speech_sequence,
            speech_mask,
        )
        context_parts = [speech_statistics, noise_condition]
        if self.quality_feature_dim is not None:
            quality_context = (
                speech_quality_features
                if speech_quality_features is not None
                else speech_statistics.new_zeros(
                    (batch_size, self.quality_feature_dim)
                )
            )
            context_parts.append(quality_context)
        context = torch.cat(context_parts, dim=-1)
        raw_learned_logit = self.context_network(context)
        learned_correction = self.max_logit_correction * torch.tanh(
            raw_learned_logit
        )

        if speech_quality_prior is None:
            speech_reliability = torch.sigmoid(raw_learned_logit)
            quality_prior = None
            score_type = _LEARNED_GATE_SCORE
        else:
            computational_prior = speech_quality_prior.clamp(
                min=self.prior_epsilon,
                max=1.0 - self.prior_epsilon,
            )
            prior_logit = torch.logit(computational_prior)
            speech_reliability = torch.sigmoid(
                prior_logit + learned_correction
            )
            quality_prior = speech_quality_prior
            score_type = _QUALITY_ADJUSTED_RELIABILITY

        valid_rows = sample_valid.unsqueeze(1)
        speech_reliability = torch.where(
            valid_rows,
            speech_reliability,
            torch.zeros_like(speech_reliability),
        )
        learned_correction = torch.where(
            valid_rows,
            learned_correction,
            torch.zeros_like(learned_correction),
        )
        if not bool(torch.isfinite(speech_reliability).all()):
            raise RuntimeError("speech_reliability contains NaN or Inf.")
        if not bool(torch.isfinite(learned_correction).all()):
            raise RuntimeError("learned_correction contains NaN or Inf.")
        return SpeechReliabilityOutput(
            speech_reliability=speech_reliability,
            learned_correction=learned_correction,
            quality_prior=quality_prior,
            sample_valid=sample_valid,
            score_type=score_type,
        )
