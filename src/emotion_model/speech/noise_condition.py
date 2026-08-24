"""Continuous acoustic/noise-condition encoding from WavLM layer statistics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emotion_model.common import (
    masked_mean_std,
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


@dataclass(frozen=True)
class NoiseConditionOutput:
    """Continuous acoustic/noise-condition outputs.

    Attributes:
        noise_condition: Tensor with shape ``[B, noise_dim]``. Invalid samples
            are finite exact zeros.
        noise_layer_weights: Tensor with shape ``[B, H]``. For valid samples,
            weights are non-negative and sum to one over the H WavLM layers.
            Invalid samples have exact zero weights.
        sample_valid: Boolean tensor with shape ``[B]`` using project mask
            semantics. ``True`` means the sample has at least one valid speech
            feature frame.

    Without noise-type supervision, ``noise_condition`` is a learned
    continuous acoustic/noise condition. It is not a calibrated noise class or
    true noise-intensity estimate. This output does not perform speech
    enhancement or waveform recovery.
    """

    noise_condition: Tensor
    noise_layer_weights: Tensor
    sample_valid: Tensor


class NoiseConditionEncoder(nn.Module):
    """Aggregate masked WavLM layer statistics into a continuous condition.

    Each of H WavLM Transformer states is summarized by masked mean and
    population standard deviation, mapped through one shared projection, and
    combined by learned layer attention. Optional externally supplied,
    observable speech-quality features can contribute through a small
    learnable scale initialized to ``0.01``.

    Args:
        input_dim: WavLM hidden dimension D in each ``[B, T_s, D]`` layer.
        noise_dim: Output continuous condition dimension.
        expected_num_layers: Required number H of Transformer states. The
            default is 12.
        quality_feature_dim: Optional quality-feature dimension Q. If ``None``,
            passing quality features to :meth:`forward` is an error. If set,
            omitting them at runtime uses only the learned WavLM condition and
            does not fabricate quality observations.
        projection_hidden_dim: Optional hidden width for a two-linear shared
            statistics projection. If omitted, a compact single-linear
            projection maps ``2 * input_dim`` directly to ``noise_dim``.
        dropout: Dropout probability in the shared statistics projection,
            between 0 and 1 inclusive.

    Raises:
        TypeError: If numeric dimensions or dropout have invalid types.
        ValueError: If dimensions are not positive or dropout is outside its
            legal range.

    Without explicit supervision, the result is not a calibrated noise label
    or physical noise level. The module performs no speech enhancement,
    waveform reconstruction, or noise-type classification.
    """

    def __init__(
        self,
        input_dim: int,
        noise_dim: int,
        *,
        expected_num_layers: int = 12,
        quality_feature_dim: int | None = None,
        projection_hidden_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        _validate_positive_int(input_dim, name="input_dim")
        _validate_positive_int(noise_dim, name="noise_dim")
        _validate_positive_int(expected_num_layers, name="expected_num_layers")
        if quality_feature_dim is not None:
            _validate_positive_int(quality_feature_dim, name="quality_feature_dim")
        if projection_hidden_dim is not None:
            _validate_positive_int(
                projection_hidden_dim,
                name="projection_hidden_dim",
            )
        dropout_probability = _validate_dropout(dropout)

        self.input_dim = input_dim
        self.noise_dim = noise_dim
        self.expected_num_layers = expected_num_layers
        self.quality_feature_dim = quality_feature_dim
        self.projection_hidden_dim = projection_hidden_dim

        statistics_dim = 2 * input_dim
        projection_layers: list[nn.Module] = [nn.LayerNorm(statistics_dim)]
        if projection_hidden_dim is None:
            projection_layers.extend(
                [
                    nn.Linear(statistics_dim, noise_dim),
                    nn.GELU(),
                    nn.Dropout(dropout_probability),
                ]
            )
        else:
            projection_layers.extend(
                [
                    nn.Linear(statistics_dim, projection_hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout_probability),
                    nn.Linear(projection_hidden_dim, noise_dim),
                ]
            )
        self.layer_projection = nn.Sequential(*projection_layers)
        self.layer_attention = nn.Linear(noise_dim, 1)

        self.quality_projection: nn.Module | None
        self.quality_scale: nn.Parameter | None
        if quality_feature_dim is None:
            self.quality_projection = None
            self.quality_scale = None
        else:
            self.quality_projection = nn.Sequential(
                nn.LayerNorm(quality_feature_dim),
                nn.Linear(quality_feature_dim, noise_dim),
                nn.Tanh(),
            )
            self.quality_scale = nn.Parameter(torch.tensor(0.01))

    def _validate_hidden_states(
        self,
        hidden_states: object,
        feature_attention_mask: Tensor,
    ) -> tuple[int, torch.dtype, torch.device]:
        if isinstance(hidden_states, (str, bytes)):
            raise TypeError(
                "hidden_states must be a non-string sequence of floating-point "
                "[B, T_s, input_dim] tensors."
            )
        if not isinstance(hidden_states, Sequence):
            raise TypeError(
                "hidden_states must be a non-string sequence of floating-point "
                "[B, T_s, input_dim] tensors."
            )
        if len(hidden_states) != self.expected_num_layers:
            raise ValueError(
                "hidden_states must contain exactly "
                f"{self.expected_num_layers} Transformer layers; "
                f"received {len(hidden_states)}."
            )

        reference_shape: tuple[int, ...] | None = None
        reference_dtype: torch.dtype | None = None
        reference_device: torch.device | None = None
        tensor_hidden_states: list[Tensor] = []
        for layer_index, hidden_state in enumerate(hidden_states, start=1):
            if not isinstance(hidden_state, Tensor):
                raise TypeError(
                    f"hidden_states layer {layer_index} must be a Tensor; "
                    f"received {type(hidden_state).__name__}."
                )
            if hidden_state.ndim != 3:
                raise ValueError(
                    "Every hidden state must have exact shape "
                    f"[B, T_s, input_dim]; layer {layer_index} received "
                    f"{tuple(hidden_state.shape)}."
                )
            if not hidden_state.is_floating_point():
                raise TypeError(
                    f"hidden_states layer {layer_index} must be floating point; "
                    f"received {hidden_state.dtype}."
                )
            if hidden_state.shape[-1] != self.input_dim:
                raise ValueError(
                    f"hidden_states layer {layer_index} has hidden dimension "
                    f"{hidden_state.shape[-1]}; expected input_dim={self.input_dim}."
                )

            current_shape = tuple(hidden_state.shape)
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
            tensor_hidden_states.append(hidden_state)

        if (
            reference_shape is None
            or reference_dtype is None
            or reference_device is None
        ):
            raise RuntimeError("Validated hidden_states unexpectedly contained no layers.")
        if not isinstance(feature_attention_mask, Tensor):
            raise TypeError(
                "feature_attention_mask must be a boolean Tensor with shape [B, T_s]."
            )
        validate_sequence_mask(tensor_hidden_states[0], feature_attention_mask)

        valid_element_mask = feature_attention_mask.unsqueeze(-1).expand_as(
            tensor_hidden_states[0]
        )
        for layer_index, hidden_state in enumerate(tensor_hidden_states, start=1):
            nonfinite_valid_values = valid_element_mask & ~torch.isfinite(hidden_state)
            if bool(nonfinite_valid_values.any()):
                raise ValueError(
                    f"hidden_states layer {layer_index} contains NaN or Inf "
                    "at a valid feature position."
                )
        return reference_shape[0], reference_dtype, reference_device

    def _validate_quality_features(
        self,
        speech_quality_features: Tensor | None,
        *,
        batch_size: int,
        hidden_dtype: torch.dtype,
        hidden_device: torch.device,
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
                "speech_quality_features must be a floating-point Tensor "
                "with shape [B, quality_feature_dim]."
            )
        expected_shape = (batch_size, self.quality_feature_dim)
        if speech_quality_features.ndim != 2 or tuple(
            speech_quality_features.shape
        ) != expected_shape:
            raise ValueError(
                "speech_quality_features must have exact shape "
                f"{expected_shape}; received {tuple(speech_quality_features.shape)}."
            )
        if not speech_quality_features.is_floating_point():
            raise TypeError(
                "speech_quality_features must be floating point; "
                f"received {speech_quality_features.dtype}."
            )
        if speech_quality_features.dtype != hidden_dtype:
            raise TypeError(
                "speech_quality_features and hidden_states must have the same dtype; "
                f"received {speech_quality_features.dtype} and {hidden_dtype}."
            )
        if speech_quality_features.device != hidden_device:
            raise ValueError(
                "speech_quality_features and hidden_states must be on the same device; "
                f"received {speech_quality_features.device} and {hidden_device}."
            )
        if not bool(torch.isfinite(speech_quality_features).all()):
            raise ValueError("speech_quality_features must contain only finite values.")

    def forward(
        self,
        hidden_states: Sequence[Tensor],
        feature_attention_mask: Tensor,
        speech_quality_features: Tensor | None = None,
    ) -> NoiseConditionOutput:
        """Encode WavLM layers as a continuous acoustic/noise condition.

        Args:
            hidden_states: Non-string sequence of exactly H floating-point
                tensors. Every layer has identical shape
                ``[B, T_s, input_dim]``, dtype, and device.
            feature_attention_mask: Boolean tensor with exact shape
                ``[B, T_s]`` using ``True`` for valid WavLM frames and
                ``False`` for padding. Padding hidden-state values may be
                arbitrary, including NaN and Inf, because masked statistics
                exclude them.
            speech_quality_features: Optional finite floating-point tensor with
                shape ``[B, quality_feature_dim]`` and the same dtype/device as
                the hidden states. When quality support is configured but this
                argument is ``None``, only the learned condition is used; no
                quality observation is fabricated.

        Returns:
            :class:`NoiseConditionOutput` with ``noise_condition`` shaped
            ``[B, noise_dim]``, ``noise_layer_weights`` shaped ``[B, H]``, and
            boolean ``sample_valid`` shaped ``[B]``. Fully padded samples
            return exact finite zeros for both floating outputs and ``False``
            validity, even if quality features were supplied.

        Raises:
            TypeError: If sequences, tensors, dtypes, or configured input
                types violate the contract.
            ValueError: If layer counts, shapes, devices, masks, finite-value
                requirements, or quality-feature configuration do not match.
            RuntimeError: If shared masked pooling produces inconsistent
                validity states or a nominally valid computation produces
                non-finite outputs.

        Inputs are never modified and hidden states remain attached to
        autograd. The result is a continuous learned condition, not a
        calibrated noise class or physical intensity, and no waveform
        enhancement or recovery is performed.
        """
        batch_size, hidden_dtype, hidden_device = self._validate_hidden_states(
            hidden_states,
            feature_attention_mask,
        )
        self._validate_quality_features(
            speech_quality_features,
            batch_size=batch_size,
            hidden_dtype=hidden_dtype,
            hidden_device=hidden_device,
        )

        layer_statistics: list[Tensor] = []
        sample_valid: Tensor | None = None
        for layer_index, hidden_state in enumerate(hidden_states, start=1):
            statistics, current_sample_valid = masked_mean_std(
                hidden_state,
                feature_attention_mask,
            )
            if sample_valid is None:
                sample_valid = current_sample_valid
            elif not torch.equal(current_sample_valid, sample_valid):
                raise RuntimeError(
                    "Masked pooling returned inconsistent sample validity for "
                    f"WavLM layer {layer_index}."
                )
            layer_statistics.append(statistics)

        if sample_valid is None:
            raise RuntimeError("Masked pooling unexpectedly produced no validity state.")
        stacked_statistics = torch.stack(layer_statistics, dim=1)
        layer_representations = self.layer_projection(stacked_statistics)
        layer_logits = self.layer_attention(layer_representations).squeeze(-1)
        layer_valid_mask = sample_valid.unsqueeze(1).expand(
            batch_size,
            self.expected_num_layers,
        )
        noise_layer_weights = safe_masked_softmax(
            layer_logits,
            layer_valid_mask,
            dim=1,
        )
        learned_condition = torch.sum(
            noise_layer_weights.unsqueeze(-1) * layer_representations,
            dim=1,
        )

        fused_condition = learned_condition
        if speech_quality_features is not None:
            quality_projection = self.quality_projection
            quality_scale = self.quality_scale
            if quality_projection is None or quality_scale is None:
                raise RuntimeError(
                    "Quality features passed validation without configured quality modules."
                )
            fused_condition = (
                fused_condition
                + quality_scale * quality_projection(speech_quality_features)
            )
        noise_condition = torch.where(
            sample_valid.unsqueeze(-1),
            fused_condition,
            torch.zeros_like(fused_condition),
        )

        if not bool(torch.isfinite(noise_layer_weights).all()):
            raise RuntimeError("noise_layer_weights contains NaN or Inf.")
        if not bool(torch.isfinite(noise_condition).all()):
            raise RuntimeError("noise_condition contains NaN or Inf.")
        return NoiseConditionOutput(
            noise_condition=noise_condition,
            noise_layer_weights=noise_layer_weights,
            sample_valid=sample_valid,
        )
