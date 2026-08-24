"""Hierarchical fusion of WavLM layers with modulated emotion features."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emotion_model.common import (
    apply_query_mask,
    safe_masked_softmax,
    validate_sequence_mask,
)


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


@dataclass(frozen=True)
class HierarchicalFeatureFusionOutput:
    """Mask-safe hierarchical speech sequence outputs.

    Attributes:
        speech_sequence: Floating-point tensor with shape
            ``[B, T_s, speech_hidden_dim]``. Invalid time positions and fully
            padded samples are exact finite zeros.
        speech_layer_weights: Floating-point tensor with shape ``[B, 12]``.
            Valid samples have non-negative weights summing to one over the 12
            WavLM Transformer layers; fully padded samples have exact zero
            weights.
        feature_attention_mask: Boolean tensor with shape ``[B, T_s]`` using
            project semantics: ``True`` is valid and ``False`` is padding.
        sample_valid: Boolean tensor with shape ``[B]`` indicating whether a
            sample contains at least one valid speech frame.
    """

    speech_sequence: Tensor
    speech_layer_weights: Tensor
    feature_attention_mask: Tensor
    sample_valid: Tensor


class HierarchicalFeatureFusion(nn.Module):
    """Fuse independently projected WavLM layers into a speech sequence.

    Args:
        wavlm_dim: Hidden dimension of each WavLM layer tensor
            ``[B, T_s, wavlm_dim]``.
        speech_hidden_dim: Output and modulated-feature dimension.
        condition_dim: Continuous acoustic/noise-condition dimension.
        expected_num_layers: Required WavLM layer count. It must be 12 so the
            input contract remains exactly H1--H12.
        weighting_mode: ``"global"`` for dataset-shared trainable logits or
            ``"dynamic"`` for sample-specific logits generated from the
            continuous condition.
        fusion_hidden_dim: Hidden width of the compact residual fusion FFN and
            dynamic weighting MLP. Defaults to ``speech_hidden_dim``.
        dropout: Dropout probability in dynamic weighting and residual fusion,
            in ``[0, 1]``.
        residual_scale_init: Initial learnable residual-fusion scale, finite
            and in ``[0, 1]``. The default is ``0.1``.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If dimensions are not positive, mode is unsupported, or
            dropout/scale values are outside their legal ranges.

    Each WavLM layer has an independent projection because Transformer layers
    need not share one representation space. The implementation never
    concatenates all raw WavLM hidden dimensions and never pools time.
    ``global`` mode validates an optionally supplied condition but does not use
    it to generate weights. ``dynamic`` mode treats the condition only as a
    continuous acoustic/noise representation, not a noise-class label. Scalar
    conditions use identity normalization because ``LayerNorm(1)`` would erase
    all sample-to-sample variation.
    """

    def __init__(
        self,
        wavlm_dim: int,
        speech_hidden_dim: int,
        condition_dim: int,
        *,
        expected_num_layers: int = 12,
        weighting_mode: str = "global",
        fusion_hidden_dim: int | None = None,
        dropout: float = 0.1,
        residual_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        _validate_positive_int(wavlm_dim, name="wavlm_dim")
        _validate_positive_int(speech_hidden_dim, name="speech_hidden_dim")
        _validate_positive_int(condition_dim, name="condition_dim")
        _validate_positive_int(expected_num_layers, name="expected_num_layers")
        if expected_num_layers != 12:
            raise ValueError(
                "expected_num_layers must be 12 for the WavLM H1-H12 contract; "
                f"received {expected_num_layers}."
            )
        if not isinstance(weighting_mode, str):
            raise TypeError(
                "weighting_mode must be a string; "
                f"received {type(weighting_mode).__name__}."
            )
        if weighting_mode not in {"global", "dynamic"}:
            raise ValueError(
                "weighting_mode must be 'global' or 'dynamic'; "
                f"received {weighting_mode!r}."
            )
        if fusion_hidden_dim is None:
            fusion_hidden_dim = speech_hidden_dim
        else:
            _validate_positive_int(fusion_hidden_dim, name="fusion_hidden_dim")
        dropout_probability = _validate_dropout(dropout)
        normalized_residual_scale = _validate_residual_scale(residual_scale_init)

        self.wavlm_dim = wavlm_dim
        self.speech_hidden_dim = speech_hidden_dim
        self.condition_dim = condition_dim
        self.expected_num_layers = expected_num_layers
        self.weighting_mode = weighting_mode
        self.fusion_hidden_dim = fusion_hidden_dim

        self.layer_projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(wavlm_dim),
                    nn.Linear(wavlm_dim, speech_hidden_dim),
                    nn.GELU(),
                )
                for _ in range(expected_num_layers)
            ]
        )

        self.global_layer_logits: nn.Parameter | None
        self.dynamic_weighting: nn.Module | None
        if weighting_mode == "global":
            self.global_layer_logits = nn.Parameter(
                torch.zeros(expected_num_layers)
            )
            self.dynamic_weighting = None
        else:
            self.global_layer_logits = None
            condition_normalization: nn.Module = (
                nn.LayerNorm(condition_dim) if condition_dim > 1 else nn.Identity()
            )
            self.dynamic_weighting = nn.Sequential(
                condition_normalization,
                nn.Linear(condition_dim, fusion_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout_probability),
                nn.Linear(fusion_hidden_dim, expected_num_layers),
            )

        self.fusion_network = nn.Sequential(
            nn.LayerNorm(2 * speech_hidden_dim),
            nn.Linear(2 * speech_hidden_dim, fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_probability),
            nn.Linear(fusion_hidden_dim, speech_hidden_dim),
        )
        self.residual_scale = nn.Parameter(torch.tensor(normalized_residual_scale))

    def _validate_hidden_states(
        self,
        hidden_states: object,
    ) -> tuple[tuple[Tensor, ...], tuple[int, int, int], torch.dtype, torch.device]:
        if isinstance(hidden_states, (str, bytes)) or not isinstance(
            hidden_states,
            Sequence,
        ):
            raise TypeError(
                "hidden_states must be a repeatable non-string sequence of "
                "[B, T_s, wavlm_dim] tensors."
            )
        if len(hidden_states) != self.expected_num_layers:
            raise ValueError(
                "hidden_states must contain exactly "
                f"{self.expected_num_layers} WavLM layers; "
                f"received {len(hidden_states)}."
            )

        validated_states: list[Tensor] = []
        reference_shape: tuple[int, int, int] | None = None
        reference_dtype: torch.dtype | None = None
        reference_device: torch.device | None = None
        for layer_index, hidden_state in enumerate(hidden_states, start=1):
            if not isinstance(hidden_state, Tensor):
                raise TypeError(
                    f"hidden_states layer {layer_index} must be a Tensor; "
                    f"received {type(hidden_state).__name__}."
                )
            if hidden_state.ndim != 3:
                raise ValueError(
                    "Every hidden state must have exact shape "
                    f"[B, T_s, wavlm_dim]; layer {layer_index} received "
                    f"{tuple(hidden_state.shape)}."
                )
            if not hidden_state.is_floating_point():
                raise TypeError(
                    f"hidden_states layer {layer_index} must be floating point; "
                    f"received {hidden_state.dtype}."
                )
            if hidden_state.shape[-1] != self.wavlm_dim:
                raise ValueError(
                    f"hidden_states layer {layer_index} has hidden dimension "
                    f"{hidden_state.shape[-1]}; expected wavlm_dim={self.wavlm_dim}."
                )
            current_shape = (
                hidden_state.shape[0],
                hidden_state.shape[1],
                hidden_state.shape[2],
            )
            if reference_shape is None:
                reference_shape = current_shape
                reference_dtype = hidden_state.dtype
                reference_device = hidden_state.device
            else:
                if current_shape != reference_shape:
                    raise ValueError(
                        "All hidden states must have identical [B, T_s, D] shapes; "
                        f"layer 1 has {reference_shape}, layer {layer_index} has "
                        f"{current_shape}."
                    )
                if hidden_state.dtype != reference_dtype:
                    raise TypeError(
                        "All hidden states must have the same dtype; "
                        f"layer 1 has {reference_dtype}, layer {layer_index} has "
                        f"{hidden_state.dtype}."
                    )
                if hidden_state.device != reference_device:
                    raise ValueError(
                        "All hidden states must be on the same device; "
                        f"layer 1 is on {reference_device}, layer {layer_index} is "
                        f"on {hidden_state.device}."
                    )
            validated_states.append(hidden_state)

        if (
            reference_shape is None
            or reference_dtype is None
            or reference_device is None
        ):
            raise RuntimeError("Validated hidden_states unexpectedly contained no layers.")
        return (
            tuple(validated_states),
            reference_shape,
            reference_dtype,
            reference_device,
        )

    def _validate_condition(
        self,
        noise_condition: Tensor | None,
        *,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if noise_condition is None:
            if self.weighting_mode == "dynamic":
                raise ValueError(
                    "noise_condition is required when weighting_mode='dynamic'."
                )
            return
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
                "noise_condition and speech features must have the same dtype; "
                f"received {noise_condition.dtype} and {dtype}."
            )
        if noise_condition.device != device:
            raise ValueError(
                "noise_condition and speech features must be on the same device; "
                f"received {noise_condition.device} and {device}."
            )
        if not bool(torch.isfinite(noise_condition).all()):
            raise ValueError("noise_condition must contain only finite values.")

    def _layer_weights(
        self,
        sample_valid: Tensor,
        noise_condition: Tensor | None,
    ) -> Tensor:
        batch_size = sample_valid.shape[0]
        layer_valid_mask = sample_valid.unsqueeze(1).expand(
            batch_size,
            self.expected_num_layers,
        )
        if self.weighting_mode == "global":
            global_layer_logits = self.global_layer_logits
            if global_layer_logits is None:
                raise RuntimeError("Global weighting parameters are not configured.")
            shared_weights = torch.softmax(global_layer_logits, dim=0)
            expanded_weights = shared_weights.unsqueeze(0).expand(
                batch_size,
                self.expected_num_layers,
            )
            return torch.where(
                layer_valid_mask,
                expanded_weights,
                torch.zeros_like(expanded_weights),
            )

        dynamic_weighting = self.dynamic_weighting
        if dynamic_weighting is None or noise_condition is None:
            raise RuntimeError("Dynamic weighting inputs or parameters are unavailable.")
        dynamic_logits = dynamic_weighting(noise_condition)
        return safe_masked_softmax(
            dynamic_logits,
            layer_valid_mask,
            dim=1,
        )

    def forward(
        self,
        hidden_states: Sequence[Tensor],
        modulated_feature: Tensor,
        feature_attention_mask: Tensor,
        noise_condition: Tensor | None = None,
    ) -> HierarchicalFeatureFusionOutput:
        """Fuse WavLM layers and modulated emotion features without pooling.

        Args:
            hidden_states: Repeatable non-string sequence of exactly 12
                floating-point tensors, each with shape
                ``[B, T_s, wavlm_dim]`` and identical dtype/device.
            modulated_feature: Floating-point tensor with exact shape
                ``[B, T_s, speech_hidden_dim]`` and the same dtype/device as
                every WavLM layer.
            feature_attention_mask: Boolean tensor with exact shape
                ``[B, T_s]`` where ``True`` marks valid time positions.
            noise_condition: Optional finite tensor with shape
                ``[B, condition_dim]``. It is required in ``dynamic`` mode.
                In ``global`` mode it is validated when supplied but does not
                affect the shared layer weights or output.

        Returns:
            :class:`HierarchicalFeatureFusionOutput` with
            ``speech_sequence`` shaped ``[B, T_s, speech_hidden_dim]``,
            ``speech_layer_weights`` shaped ``[B, 12]``, boolean
            ``feature_attention_mask`` shaped ``[B, T_s]``, and boolean
            ``sample_valid`` shaped ``[B]``. Fully padded samples return exact
            finite zeros for sequence and weights.

        Raises:
            TypeError: If sequences, tensors, or dtypes have invalid types.
            ValueError: If layer counts, ranks, shapes, devices, dimensions, or
                finite-value requirements violate the contract.
            RuntimeError: If configured weighting components are unavailable
                or finite valid inputs produce non-finite public outputs.

        Padding values may contain NaN or Inf. Every input sequence is cleared
        in a new tensor before projection, projected bias is cleared again,
        and the final residual result is query-masked. Inputs are not modified.
        """
        (
            validated_states,
            reference_shape,
            reference_dtype,
            reference_device,
        ) = self._validate_hidden_states(hidden_states)
        batch_size, time_steps, _ = reference_shape

        if not isinstance(modulated_feature, Tensor):
            raise TypeError(
                "modulated_feature must be a floating-point Tensor with shape "
                "[B, T_s, speech_hidden_dim]."
            )
        expected_modulated_shape = (
            batch_size,
            time_steps,
            self.speech_hidden_dim,
        )
        if modulated_feature.ndim != 3 or tuple(
            modulated_feature.shape
        ) != expected_modulated_shape:
            raise ValueError(
                "modulated_feature must have exact shape "
                f"{expected_modulated_shape}; "
                f"received {tuple(modulated_feature.shape)}."
            )
        if not modulated_feature.is_floating_point():
            raise TypeError(
                "modulated_feature must be floating point; "
                f"received {modulated_feature.dtype}."
            )
        if modulated_feature.dtype != reference_dtype:
            raise TypeError(
                "modulated_feature and hidden_states must have the same dtype; "
                f"received {modulated_feature.dtype} and {reference_dtype}."
            )
        if modulated_feature.device != reference_device:
            raise ValueError(
                "modulated_feature and hidden_states must be on the same device; "
                f"received {modulated_feature.device} and {reference_device}."
            )
        if not isinstance(feature_attention_mask, Tensor):
            raise TypeError(
                "feature_attention_mask must be a boolean Tensor with shape [B, T_s]."
            )
        validate_sequence_mask(modulated_feature, feature_attention_mask)

        valid_modulated_mask = feature_attention_mask.unsqueeze(-1).expand_as(
            modulated_feature
        )
        if bool((valid_modulated_mask & ~torch.isfinite(modulated_feature)).any()):
            raise ValueError(
                "modulated_feature contains NaN or Inf at a valid time position."
            )
        valid_hidden_mask = feature_attention_mask.unsqueeze(-1).expand_as(
            validated_states[0]
        )
        for layer_index, hidden_state in enumerate(validated_states, start=1):
            if bool((valid_hidden_mask & ~torch.isfinite(hidden_state)).any()):
                raise ValueError(
                    f"hidden_states layer {layer_index} contains NaN or Inf "
                    "at a valid time position."
                )

        self._validate_condition(
            noise_condition,
            batch_size=batch_size,
            dtype=reference_dtype,
            device=reference_device,
        )
        sample_valid = feature_attention_mask.any(dim=1)

        projected_layer_list: list[Tensor] = []
        for projection, hidden_state in zip(
            self.layer_projections,
            validated_states,
            strict=True,
        ):
            sanitized_hidden_state = torch.where(
                feature_attention_mask.unsqueeze(-1),
                hidden_state,
                torch.zeros_like(hidden_state),
            )
            projected_layer = projection(sanitized_hidden_state)
            projected_layer_list.append(
                apply_query_mask(projected_layer, feature_attention_mask)
            )
        projected_layers = torch.stack(projected_layer_list, dim=1)

        speech_layer_weights = self._layer_weights(
            sample_valid,
            noise_condition,
        )
        hierarchical_feature = torch.sum(
            speech_layer_weights[:, :, None, None] * projected_layers,
            dim=1,
        )
        hierarchical_feature = apply_query_mask(
            hierarchical_feature,
            feature_attention_mask,
        )
        sanitized_modulated_feature = torch.where(
            feature_attention_mask.unsqueeze(-1),
            modulated_feature,
            torch.zeros_like(modulated_feature),
        )
        fusion_input = torch.cat(
            (hierarchical_feature, sanitized_modulated_feature),
            dim=-1,
        )
        fusion_residual = self.fusion_network(fusion_input)
        speech_sequence = (
            sanitized_modulated_feature
            + self.residual_scale * fusion_residual
        )
        speech_sequence = apply_query_mask(
            speech_sequence,
            feature_attention_mask,
        )

        if not bool(torch.isfinite(speech_layer_weights).all()):
            raise RuntimeError("speech_layer_weights contains NaN or Inf.")
        if not bool(torch.isfinite(speech_sequence).all()):
            raise RuntimeError("speech_sequence contains NaN or Inf.")
        return HierarchicalFeatureFusionOutput(
            speech_sequence=speech_sequence,
            speech_layer_weights=speech_layer_weights,
            feature_attention_mask=feature_attention_mask,
            sample_valid=sample_valid,
        )
