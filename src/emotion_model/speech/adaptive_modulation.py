"""FiLM-style adaptive modulation for temporal speech features."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emotion_model.common import apply_query_mask, validate_sequence_mask


def _validate_positive_int(value: int, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer; received {value!r}.")
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero; received {value}.")


def _validate_dropout(dropout: float) -> float:
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
        raise TypeError(f"dropout must be a real number; received {dropout!r}.")
    normalized_dropout = float(dropout)
    if not 0.0 <= normalized_dropout <= 1.0:
        raise ValueError(
            "dropout must be between 0 and 1 inclusive; "
            f"received {normalized_dropout}."
        )
    return normalized_dropout


def _validate_residual_scale(residual_scale_init: float) -> float:
    if isinstance(residual_scale_init, bool) or not isinstance(
        residual_scale_init,
        (int, float),
    ):
        raise TypeError(
            "residual_scale_init must be a real number; "
            f"received {residual_scale_init!r}."
        )
    normalized_scale = float(residual_scale_init)
    if not math.isfinite(normalized_scale) or not 0.0 <= normalized_scale <= 1.0:
        raise ValueError(
            "residual_scale_init must be finite and between 0 and 1 inclusive; "
            f"received {normalized_scale}."
        )
    return normalized_scale


def _zero_initialize_output_layer(module: nn.Sequential) -> None:
    output_layer = module[-1]
    if not isinstance(output_layer, nn.Linear):
        raise RuntimeError("Condition MLP must end with nn.Linear.")
    nn.init.zeros_(output_layer.weight)
    nn.init.zeros_(output_layer.bias)


@dataclass(frozen=True)
class AdaptiveFeatureModulationOutput:
    """FiLM-style temporal feature modulation outputs.

    Attributes:
        modulated_feature: Floating-point tensor with shape
            ``[B, T_s, feature_dim]``. Invalid time positions are exact finite
            zeros.
        gamma: Floating-point tensor with shape ``[B, feature_dim]``.
        beta: Floating-point tensor with shape ``[B, feature_dim]``.

    Gamma and beta are diagnostic condition-dependent coefficients. The input
    feature mask remains the sole authority for temporal validity.
    """

    modulated_feature: Tensor
    gamma: Tensor
    beta: Tensor


class AdaptiveFeatureModulation(nn.Module):
    """Apply residual FiLM modulation from a continuous acoustic condition.

    Args:
        feature_dim: Temporal emotion feature dimension in
            ``[B, T_s, feature_dim]``.
        condition_dim: Continuous acoustic/noise condition dimension in
            ``[B, condition_dim]``.
        hidden_dim: Hidden width of each compact condition MLP. Defaults to
            ``feature_dim``.
        dropout: Dropout probability in the condition MLPs and residual
            modulation, in ``[0, 1]``.
        residual_scale_init: Initial residual modulation scale. It must be
            finite and in ``[0, 1]``; the default is ``0.1``.

    Raises:
        TypeError: If numeric arguments have invalid types.
        ValueError: If dimensions are not positive or probability/scale values
            are outside their legal ranges.

    The gamma and beta output layers are zero initialized, so initial output is
    exactly the mask-cleared input. On the first backward pass, the output
    layers receive gradients, while earlier condition-MLP layers and the
    condition input have zero gradients because both output weights are zero.
    The learnable ``residual_scale`` also has an exactly zero first gradient
    because the initial modulation itself is zero. After the output layers
    update, subsequent steps propagate condition-dependent gradients through
    the full path and can update the residual scale. This module does not
    change temporal validity or reconstruct audio.
    """

    def __init__(
        self,
        feature_dim: int,
        condition_dim: int,
        *,
        hidden_dim: int | None = None,
        dropout: float = 0.1,
        residual_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        _validate_positive_int(feature_dim, name="feature_dim")
        _validate_positive_int(condition_dim, name="condition_dim")
        if hidden_dim is None:
            hidden_dim = feature_dim
        else:
            _validate_positive_int(hidden_dim, name="hidden_dim")
        dropout_probability = _validate_dropout(dropout)
        normalized_residual_scale = _validate_residual_scale(residual_scale_init)

        self.feature_dim = feature_dim
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim

        self.feature_norm = nn.LayerNorm(feature_dim)
        self.gamma_mlp = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_probability),
            nn.Linear(hidden_dim, feature_dim),
        )
        self.beta_mlp = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_probability),
            nn.Linear(hidden_dim, feature_dim),
        )
        _zero_initialize_output_layer(self.gamma_mlp)
        _zero_initialize_output_layer(self.beta_mlp)
        self.modulation_dropout = nn.Dropout(dropout_probability)
        self.residual_scale = nn.Parameter(torch.tensor(normalized_residual_scale))

    def _validate_inputs(
        self,
        emotion_feature: Tensor,
        noise_condition: Tensor,
        feature_attention_mask: Tensor,
    ) -> None:
        if not isinstance(emotion_feature, Tensor):
            raise TypeError(
                "emotion_feature must be a floating-point Tensor with shape "
                "[B, T_s, feature_dim]."
            )
        if emotion_feature.ndim != 3:
            raise ValueError(
                "emotion_feature must have exact shape [B, T_s, feature_dim]; "
                f"received {tuple(emotion_feature.shape)}."
            )
        if not emotion_feature.is_floating_point():
            raise TypeError(
                "emotion_feature must be floating point; "
                f"received {emotion_feature.dtype}."
            )
        if emotion_feature.shape[-1] != self.feature_dim:
            raise ValueError(
                "emotion_feature hidden dimension must match feature_dim; "
                f"expected {self.feature_dim}, received {emotion_feature.shape[-1]}."
            )
        if not isinstance(feature_attention_mask, Tensor):
            raise TypeError(
                "feature_attention_mask must be a boolean Tensor with shape [B, T_s]."
            )
        validate_sequence_mask(emotion_feature, feature_attention_mask)

        if not isinstance(noise_condition, Tensor):
            raise TypeError(
                "noise_condition must be a floating-point Tensor with shape "
                "[B, condition_dim]."
            )
        expected_condition_shape = (
            emotion_feature.shape[0],
            self.condition_dim,
        )
        if noise_condition.ndim != 2 or tuple(
            noise_condition.shape
        ) != expected_condition_shape:
            raise ValueError(
                "noise_condition must have exact shape "
                f"{expected_condition_shape}; received {tuple(noise_condition.shape)}."
            )
        if not noise_condition.is_floating_point():
            raise TypeError(
                "noise_condition must be floating point; "
                f"received {noise_condition.dtype}."
            )
        if noise_condition.dtype != emotion_feature.dtype:
            raise TypeError(
                "noise_condition and emotion_feature must have the same dtype; "
                f"received {noise_condition.dtype} and {emotion_feature.dtype}."
            )
        if noise_condition.device != emotion_feature.device:
            raise ValueError(
                "noise_condition and emotion_feature must be on the same device; "
                f"received {noise_condition.device} and {emotion_feature.device}."
            )
        if not bool(torch.isfinite(noise_condition).all()):
            raise ValueError("noise_condition must contain only finite values.")

        valid_element_mask = feature_attention_mask.unsqueeze(-1).expand_as(
            emotion_feature
        )
        nonfinite_valid_values = valid_element_mask & ~torch.isfinite(emotion_feature)
        if bool(nonfinite_valid_values.any()):
            raise ValueError(
                "emotion_feature contains NaN or Inf at a valid feature position."
            )

    def forward(
        self,
        emotion_feature: Tensor,
        noise_condition: Tensor,
        feature_attention_mask: Tensor,
    ) -> AdaptiveFeatureModulationOutput:
        """Modulate temporal emotion features using a continuous condition.

        Args:
            emotion_feature: Floating-point tensor with exact shape
                ``[B, T_s, feature_dim]``. Padding positions may contain
                arbitrary values, including NaN and Inf.
            noise_condition: Finite floating-point tensor with exact shape
                ``[B, condition_dim]`` and the same dtype/device as
                ``emotion_feature``.
            feature_attention_mask: Boolean tensor with exact shape
                ``[B, T_s]`` where ``True`` marks valid feature positions.

        Returns:
            :class:`AdaptiveFeatureModulationOutput` containing
            ``modulated_feature`` shaped ``[B, T_s, feature_dim]`` and
            diagnostic ``gamma``/``beta`` tensors each shaped
            ``[B, feature_dim]``. Invalid time positions are exact zeros.
            Gamma and beta remain finite condition outputs even for fully
            padded samples; the mask alone determines temporal validity.

        Raises:
            TypeError: If tensors have invalid dtypes or argument types.
            ValueError: If ranks, shapes, devices, dimensions, or finite-value
                requirements do not match.
            RuntimeError: If finite valid inputs produce non-finite outputs.

        Inputs are never modified. Padding is cleared in a new tensor before
        normalization. The formula is
        ``x + residual_scale * Dropout(LN(x) * tanh(gamma) + beta)``, followed
        by strict query masking.
        """
        self._validate_inputs(
            emotion_feature,
            noise_condition,
            feature_attention_mask,
        )
        sanitized_feature = torch.where(
            feature_attention_mask.unsqueeze(-1),
            emotion_feature,
            torch.zeros_like(emotion_feature),
        )
        normalized_feature = self.feature_norm(sanitized_feature)
        gamma = self.gamma_mlp(noise_condition)
        beta = self.beta_mlp(noise_condition)
        modulation = (
            normalized_feature * torch.tanh(gamma).unsqueeze(1)
            + beta.unsqueeze(1)
        )
        modulated_feature = (
            sanitized_feature
            + self.residual_scale * self.modulation_dropout(modulation)
        )
        modulated_feature = apply_query_mask(
            modulated_feature,
            feature_attention_mask,
        )

        if not bool(torch.isfinite(gamma).all()):
            raise RuntimeError("gamma contains NaN or Inf.")
        if not bool(torch.isfinite(beta).all()):
            raise RuntimeError("beta contains NaN or Inf.")
        if not bool(torch.isfinite(modulated_feature).all()):
            raise RuntimeError("modulated_feature contains NaN or Inf.")
        return AdaptiveFeatureModulationOutput(
            modulated_feature=modulated_feature,
            gamma=gamma,
            beta=beta,
        )
