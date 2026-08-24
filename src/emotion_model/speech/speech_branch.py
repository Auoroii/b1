"""Composition of the complete mask-safe anti-noise speech representation branch."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emotion_model.speech.adaptive_modulation import (
    AdaptiveFeatureModulation,
    AdaptiveFeatureModulationOutput,
)
from emotion_model.speech.emotion_representation import (
    EmotionRepresentationLearner,
    EmotionRepresentationOutput,
)
from emotion_model.speech.hierarchical_fusion import (
    HierarchicalFeatureFusion,
    HierarchicalFeatureFusionOutput,
)
from emotion_model.speech.noise_condition import (
    NoiseConditionEncoder,
    NoiseConditionOutput,
)
from emotion_model.speech.reliability_estimator import (
    SpeechReliabilityEstimator,
    SpeechReliabilityOutput,
)
from emotion_model.speech.wavlm_encoder import WavLMEncoder, WavLMEncoderOutput

_VALID_RELIABILITY_SCORE_TYPES = {
    "quality_adjusted_reliability",
    "learned_gate_score",
}


@dataclass(frozen=True)
class AntiNoiseSpeechBranchOutput:
    """Compact outputs from the complete speech representation branch.

    Attributes:
        speech_sequence: Fused speech tensor with shape
            ``[B, T_s, speech_hidden_dim]``. Invalid feature frames are zero.
        speech_mask: Boolean feature mask with shape ``[B, T_s]`` using
            ``True=valid`` project semantics.
        noise_condition: Continuous acoustic/noise-condition tensor with shape
            ``[B, noise_dim]``. It is not a noise class or calibrated level.
        speech_reliability: Tensor with shape ``[B, 1]``. Its interpretation is
            given by ``reliability_score_type``.
        speech_layer_weights: Hierarchical WavLM weights with shape ``[B, 12]``.
        noise_layer_weights: Noise-condition layer weights with shape ``[B, 12]``.
        sample_valid: Boolean tensor with shape ``[B]``. Legal WavLM inputs in
            this branch produce ``True`` for every sample.
        reliability_score_type: Either ``"quality_adjusted_reliability"`` when
            an observable prior was supplied or ``"learned_gate_score"``.
            Neither value asserts that the score is calibrated.
        reliability_correction: Bounded diagnostic or applied correction with
            shape ``[B, 1]``.
        quality_prior: Caller-provided observable prior with shape ``[B, 1]``,
            or ``None``. It is never synthesized by this branch.
    """

    speech_sequence: Tensor
    speech_mask: Tensor
    noise_condition: Tensor
    speech_reliability: Tensor
    speech_layer_weights: Tensor
    noise_layer_weights: Tensor
    sample_valid: Tensor
    reliability_score_type: str
    reliability_correction: Tensor
    quality_prior: Tensor | None


class AntiNoiseSpeechBranch(nn.Module):
    """Compose the previously implemented speech representation components.

    Args:
        wavlm_encoder: Dependency-injected WavLM H1--H12 encoder.
        noise_condition_encoder: Continuous acoustic/noise condition encoder.
        emotion_representation_learner: Time-preserving H12 emotion learner.
        adaptive_modulation: Condition-driven feature modulation module.
        hierarchical_fusion: H1--H12 hierarchical time-sequence fusion module.
        reliability_estimator: Speech gate or quality-adjusted score estimator.

    Raises:
        TypeError: If any dependency is not the required module type.
        ValueError: If public component dimensions, layer counts, or quality
            feature configurations are incompatible.

    Construction performs no pretrained lookup or network access and creates
    no replacement modules. The branch preserves the feature time dimension,
    uses the WavLM feature mask unchanged, and does not expose waveforms,
    embeddings, or all hidden states in its compact output. A fully padded raw
    speech sample is rejected by the injected :class:`WavLMEncoder`; future
    missing-modality scheduling must skip this branch instead of fabricating a
    padded waveform.
    """

    def __init__(
        self,
        wavlm_encoder: WavLMEncoder,
        noise_condition_encoder: NoiseConditionEncoder,
        emotion_representation_learner: EmotionRepresentationLearner,
        adaptive_modulation: AdaptiveFeatureModulation,
        hierarchical_fusion: HierarchicalFeatureFusion,
        reliability_estimator: SpeechReliabilityEstimator,
    ) -> None:
        super().__init__()
        dependencies: tuple[tuple[str, object, type[nn.Module]], ...] = (
            ("wavlm_encoder", wavlm_encoder, WavLMEncoder),
            (
                "noise_condition_encoder",
                noise_condition_encoder,
                NoiseConditionEncoder,
            ),
            (
                "emotion_representation_learner",
                emotion_representation_learner,
                EmotionRepresentationLearner,
            ),
            (
                "adaptive_modulation",
                adaptive_modulation,
                AdaptiveFeatureModulation,
            ),
            (
                "hierarchical_fusion",
                hierarchical_fusion,
                HierarchicalFeatureFusion,
            ),
            (
                "reliability_estimator",
                reliability_estimator,
                SpeechReliabilityEstimator,
            ),
        )
        for name, component, expected_type in dependencies:
            if not isinstance(component, expected_type):
                raise TypeError(
                    f"{name} must be {expected_type.__name__}; "
                    f"received {type(component).__name__}."
                )

        wavlm_dim = int(wavlm_encoder.model.config.hidden_size)
        if wavlm_encoder.expected_num_hidden_layers != 12:
            raise ValueError(
                "wavlm_encoder must expose exactly 12 Transformer layers; "
                f"received {wavlm_encoder.expected_num_hidden_layers}."
            )
        if noise_condition_encoder.expected_num_layers != 12:
            raise ValueError(
                "noise_condition_encoder must expect 12 WavLM layers; "
                f"received {noise_condition_encoder.expected_num_layers}."
            )
        if hierarchical_fusion.expected_num_layers != 12:
            raise ValueError(
                "hierarchical_fusion must expect 12 WavLM layers; "
                f"received {hierarchical_fusion.expected_num_layers}."
            )
        dimension_checks = (
            (
                "noise_condition_encoder.input_dim",
                noise_condition_encoder.input_dim,
                wavlm_dim,
            ),
            (
                "emotion_representation_learner.input_dim",
                emotion_representation_learner.input_dim,
                wavlm_dim,
            ),
            ("hierarchical_fusion.wavlm_dim", hierarchical_fusion.wavlm_dim, wavlm_dim),
            (
                "adaptive_modulation.feature_dim",
                adaptive_modulation.feature_dim,
                emotion_representation_learner.speech_hidden_dim,
            ),
            (
                "hierarchical_fusion.speech_hidden_dim",
                hierarchical_fusion.speech_hidden_dim,
                emotion_representation_learner.speech_hidden_dim,
            ),
            (
                "reliability_estimator.speech_hidden_dim",
                reliability_estimator.speech_hidden_dim,
                hierarchical_fusion.speech_hidden_dim,
            ),
            (
                "adaptive_modulation.condition_dim",
                adaptive_modulation.condition_dim,
                noise_condition_encoder.noise_dim,
            ),
            (
                "hierarchical_fusion.condition_dim",
                hierarchical_fusion.condition_dim,
                noise_condition_encoder.noise_dim,
            ),
            (
                "reliability_estimator.condition_dim",
                reliability_estimator.condition_dim,
                noise_condition_encoder.noise_dim,
            ),
        )
        for name, actual, expected in dimension_checks:
            if actual != expected:
                raise ValueError(
                    f"Incompatible {name}: expected {expected}, received {actual}."
                )
        if (
            noise_condition_encoder.quality_feature_dim
            != reliability_estimator.quality_feature_dim
        ):
            raise ValueError(
                "noise_condition_encoder and reliability_estimator must use the "
                "same quality_feature_dim; received "
                f"{noise_condition_encoder.quality_feature_dim} and "
                f"{reliability_estimator.quality_feature_dim}."
            )

        self.wavlm_encoder = wavlm_encoder
        self.noise_condition_encoder = noise_condition_encoder
        self.emotion_representation_learner = emotion_representation_learner
        self.adaptive_modulation = adaptive_modulation
        self.hierarchical_fusion = hierarchical_fusion
        self.reliability_estimator = reliability_estimator

    @staticmethod
    def _validate_batch_inputs(
        waveform: Tensor,
        speech_attention_mask: Tensor,
        speech_quality_features: Tensor | None,
        speech_quality_prior: Tensor | None,
    ) -> None:
        if not isinstance(waveform, Tensor):
            raise TypeError("waveform must be a Tensor with shape [B, L].")
        if not isinstance(speech_attention_mask, Tensor):
            raise TypeError(
                "speech_attention_mask must be a boolean Tensor with shape [B, L]."
            )
        if waveform.ndim < 1:
            raise ValueError(
                "waveform must include a batch dimension; "
                f"received {tuple(waveform.shape)}."
            )
        if speech_attention_mask.ndim < 1:
            raise ValueError(
                "speech_attention_mask must include a batch dimension; "
                f"received {tuple(speech_attention_mask.shape)}."
            )
        batch_size = waveform.shape[0]
        if speech_attention_mask.shape[0] != batch_size:
            raise ValueError(
                "speech_attention_mask batch size must match waveform exactly; "
                f"received {speech_attention_mask.shape[0]} and {batch_size}."
            )
        for name, optional_input in (
            ("speech_quality_features", speech_quality_features),
            ("speech_quality_prior", speech_quality_prior),
        ):
            if optional_input is None:
                continue
            if not isinstance(optional_input, Tensor):
                raise TypeError(f"{name} must be a Tensor when supplied.")
            if optional_input.ndim < 1:
                raise ValueError(
                    f"{name} must include a batch dimension; "
                    f"received {tuple(optional_input.shape)}."
                )
            if optional_input.shape[0] != batch_size:
                raise ValueError(
                    f"{name} batch size must match waveform exactly; "
                    f"received {optional_input.shape[0]} and {batch_size}."
                )

    @staticmethod
    def _validate_mask_contract(
        name: str,
        actual_mask: Tensor,
        expected_mask: Tensor,
    ) -> None:
        if (
            not isinstance(actual_mask, Tensor)
            or actual_mask.dtype != torch.bool
            or tuple(actual_mask.shape) != tuple(expected_mask.shape)
            or actual_mask.device != expected_mask.device
            or not torch.equal(actual_mask, expected_mask)
        ):
            raise RuntimeError(
                f"{name} returned a feature mask inconsistent with WavLMEncoder."
            )

    @staticmethod
    def _validate_sample_valid_contract(
        name: str,
        actual_valid: Tensor,
        expected_valid: Tensor,
    ) -> None:
        if (
            not isinstance(actual_valid, Tensor)
            or actual_valid.dtype != torch.bool
            or tuple(actual_valid.shape) != tuple(expected_valid.shape)
            or actual_valid.device != expected_valid.device
            or not torch.equal(actual_valid, expected_valid)
        ):
            raise RuntimeError(
                f"{name} returned sample_valid inconsistent with the feature mask."
            )

    def _validate_wavlm_output(
        self,
        output: WavLMEncoderOutput,
        *,
        batch_size: int,
    ) -> tuple[int, int, torch.dtype, torch.device]:
        if len(output.hidden_states) != 12:
            raise RuntimeError(
                "WavLMEncoder must return exactly 12 Transformer hidden states; "
                f"received {len(output.hidden_states)}."
            )
        if not isinstance(output.feature_attention_mask, Tensor):
            raise RuntimeError("WavLMEncoder feature_attention_mask must be a Tensor.")
        mask = output.feature_attention_mask
        if mask.ndim != 2 or mask.dtype != torch.bool or mask.shape[0] != batch_size:
            raise RuntimeError(
                "WavLMEncoder feature_attention_mask must have shape [B, T_s] "
                "and dtype torch.bool."
            )
        first_hidden_state = output.hidden_states[0]
        if not isinstance(first_hidden_state, Tensor):
            raise RuntimeError("WavLMEncoder hidden states must be tensors.")
        reference_shape = tuple(first_hidden_state.shape)
        if len(reference_shape) != 3:
            raise RuntimeError(
                "WavLMEncoder hidden states must have shape [B, T_s, D_wavlm]."
            )
        expected_shape = (
            batch_size,
            mask.shape[1],
            int(self.wavlm_encoder.model.config.hidden_size),
        )
        if reference_shape != expected_shape:
            raise RuntimeError(
                "WavLMEncoder hidden-state shape is incompatible with its mask "
                f"and config: expected {expected_shape}, received {reference_shape}."
            )
        reference_dtype = first_hidden_state.dtype
        reference_device = first_hidden_state.device
        for layer_index, hidden_state in enumerate(output.hidden_states, start=1):
            if (
                not isinstance(hidden_state, Tensor)
                or tuple(hidden_state.shape) != expected_shape
                or hidden_state.dtype != reference_dtype
                or hidden_state.device != reference_device
            ):
                raise RuntimeError(
                    "WavLMEncoder layer outputs must share shape, dtype, and device; "
                    f"layer {layer_index} violated the contract."
                )
            if not bool(torch.isfinite(hidden_state).all()):
                raise RuntimeError(
                    f"WavLMEncoder layer {layer_index} contains NaN or Inf."
                )
        if mask.device != reference_device:
            raise RuntimeError(
                "WavLMEncoder feature mask and hidden states must share a device."
            )
        return (
            expected_shape[1],
            expected_shape[2],
            reference_dtype,
            reference_device,
        )

    @staticmethod
    def _validate_floating_output(
        name: str,
        tensor: Tensor,
        *,
        expected_shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if (
            not isinstance(tensor, Tensor)
            or tuple(tensor.shape) != expected_shape
            or not tensor.is_floating_point()
            or tensor.dtype != dtype
            or tensor.device != device
        ):
            raise RuntimeError(
                f"{name} must be a floating-point tensor with shape "
                f"{expected_shape}, dtype {dtype}, and device {device}."
            )
        if not bool(torch.isfinite(tensor).all()):
            raise RuntimeError(f"{name} contains NaN or Inf.")

    def forward(
        self,
        waveform: Tensor,
        speech_attention_mask: Tensor,
        *,
        sample_rate: int | None = None,
        speech_quality_features: Tensor | None = None,
        speech_quality_prior: Tensor | None = None,
    ) -> AntiNoiseSpeechBranchOutput:
        """Run the fixed H1--H12 anti-noise speech representation data flow.

        Args:
            waveform: Floating-point raw speech tensor with shape ``[B, L]``.
            speech_attention_mask: Boolean tensor with shape ``[B, L]`` using
                ``True=valid`` right-padding semantics.
            sample_rate: Optional sample rate that must match the injected
                WavLM encoder configuration.
            speech_quality_features: Optional observable feature tensor with
                shape ``[B, Q_s]``. The same tensor is passed unchanged to the
                noise-condition and reliability components.
            speech_quality_prior: Optional observable prior with shape
                ``[B, 1]``. It is passed only to the reliability estimator.

        Returns:
            :class:`AntiNoiseSpeechBranchOutput` containing a fused sequence
            ``[B, T_s, speech_hidden_dim]``, boolean mask ``[B, T_s]``,
            condition ``[B, noise_dim]``, reliability ``[B, 1]``, two layer
            weight tensors ``[B, 12]``, and explicit validity and reliability
            semantics. No raw waveform or WavLM hidden-state tuple is returned.

        Raises:
            TypeError: If branch-level inputs are not tensors.
            ValueError: If branch-level batch sizes differ, or when an injected
                component rejects its own input contract. Fully padded or too
                short waveforms are rejected by :class:`WavLMEncoder`.
            RuntimeError: If component outputs disagree on shapes, masks,
                validity, dtypes, devices, score semantics, or finite values.

        The branch does not modify inputs, recompute feature masks, pool time,
        reconstruct waveforms, or create missing quality observations.
        """
        self._validate_batch_inputs(
            waveform,
            speech_attention_mask,
            speech_quality_features,
            speech_quality_prior,
        )
        batch_size = waveform.shape[0]
        wavlm_output = self.wavlm_encoder(
            waveform,
            speech_attention_mask,
            sample_rate=sample_rate,
        )
        if not isinstance(wavlm_output, WavLMEncoderOutput):
            raise RuntimeError(
                "WavLMEncoder must return WavLMEncoderOutput; "
                f"received {type(wavlm_output).__name__}."
            )
        time_steps, _, dtype, device = self._validate_wavlm_output(
            wavlm_output,
            batch_size=batch_size,
        )
        feature_mask = wavlm_output.feature_attention_mask
        expected_valid = feature_mask.any(dim=1)
        if not bool(expected_valid.all()):
            raise RuntimeError(
                "WavLMEncoder produced an invalid feature row for legal raw speech; "
                "missing speech must skip AntiNoiseSpeechBranch."
            )

        noise_output = self.noise_condition_encoder(
            wavlm_output.hidden_states,
            feature_mask,
            speech_quality_features,
        )
        if not isinstance(noise_output, NoiseConditionOutput):
            raise RuntimeError(
                "NoiseConditionEncoder must return NoiseConditionOutput; "
                f"received {type(noise_output).__name__}."
            )
        self._validate_floating_output(
            "NoiseConditionEncoder.noise_condition",
            noise_output.noise_condition,
            expected_shape=(batch_size, self.noise_condition_encoder.noise_dim),
            dtype=dtype,
            device=device,
        )
        self._validate_floating_output(
            "NoiseConditionEncoder.noise_layer_weights",
            noise_output.noise_layer_weights,
            expected_shape=(batch_size, 12),
            dtype=dtype,
            device=device,
        )
        self._validate_sample_valid_contract(
            "NoiseConditionEncoder",
            noise_output.sample_valid,
            expected_valid,
        )

        emotion_output = self.emotion_representation_learner(
            wavlm_output.last_hidden_state,
            feature_mask,
        )
        if not isinstance(emotion_output, EmotionRepresentationOutput):
            raise RuntimeError(
                "EmotionRepresentationLearner must return "
                "EmotionRepresentationOutput; "
                f"received {type(emotion_output).__name__}."
            )
        self._validate_floating_output(
            "EmotionRepresentationLearner.emotion_feature",
            emotion_output.emotion_feature,
            expected_shape=(
                batch_size,
                time_steps,
                self.emotion_representation_learner.speech_hidden_dim,
            ),
            dtype=dtype,
            device=device,
        )
        self._validate_mask_contract(
            "EmotionRepresentationLearner",
            emotion_output.feature_attention_mask,
            feature_mask,
        )
        self._validate_sample_valid_contract(
            "EmotionRepresentationLearner",
            emotion_output.sample_valid,
            expected_valid,
        )

        modulation_output = self.adaptive_modulation(
            emotion_output.emotion_feature,
            noise_output.noise_condition,
            feature_mask,
        )
        if not isinstance(
            modulation_output,
            AdaptiveFeatureModulationOutput,
        ):
            raise RuntimeError(
                "AdaptiveFeatureModulation must return "
                "AdaptiveFeatureModulationOutput; "
                f"received {type(modulation_output).__name__}."
            )
        self._validate_floating_output(
            "AdaptiveFeatureModulation.modulated_feature",
            modulation_output.modulated_feature,
            expected_shape=tuple(emotion_output.emotion_feature.shape),
            dtype=dtype,
            device=device,
        )
        invalid_features = ~feature_mask
        if not torch.equal(
            modulation_output.modulated_feature[invalid_features],
            torch.zeros_like(
                modulation_output.modulated_feature[invalid_features]
            ),
        ):
            raise RuntimeError(
                "AdaptiveFeatureModulation returned nonzero invalid feature frames."
            )

        fusion_output = self.hierarchical_fusion(
            wavlm_output.hidden_states,
            modulation_output.modulated_feature,
            feature_mask,
            noise_output.noise_condition,
        )
        if not isinstance(
            fusion_output,
            HierarchicalFeatureFusionOutput,
        ):
            raise RuntimeError(
                "HierarchicalFeatureFusion must return "
                "HierarchicalFeatureFusionOutput; "
                f"received {type(fusion_output).__name__}."
            )
        self._validate_floating_output(
            "HierarchicalFeatureFusion.speech_sequence",
            fusion_output.speech_sequence,
            expected_shape=(
                batch_size,
                time_steps,
                self.hierarchical_fusion.speech_hidden_dim,
            ),
            dtype=dtype,
            device=device,
        )
        self._validate_floating_output(
            "HierarchicalFeatureFusion.speech_layer_weights",
            fusion_output.speech_layer_weights,
            expected_shape=(batch_size, 12),
            dtype=dtype,
            device=device,
        )
        self._validate_mask_contract(
            "HierarchicalFeatureFusion",
            fusion_output.feature_attention_mask,
            feature_mask,
        )
        self._validate_sample_valid_contract(
            "HierarchicalFeatureFusion",
            fusion_output.sample_valid,
            expected_valid,
        )
        if not torch.equal(
            fusion_output.speech_sequence[invalid_features],
            torch.zeros_like(fusion_output.speech_sequence[invalid_features]),
        ):
            raise RuntimeError(
                "HierarchicalFeatureFusion returned nonzero invalid feature frames."
            )

        reliability_output = self.reliability_estimator(
            fusion_output.speech_sequence,
            noise_output.noise_condition,
            feature_mask,
            speech_quality_features,
            speech_quality_prior,
        )
        if not isinstance(reliability_output, SpeechReliabilityOutput):
            raise RuntimeError(
                "SpeechReliabilityEstimator must return SpeechReliabilityOutput; "
                f"received {type(reliability_output).__name__}."
            )
        self._validate_floating_output(
            "SpeechReliabilityEstimator.speech_reliability",
            reliability_output.speech_reliability,
            expected_shape=(batch_size, 1),
            dtype=dtype,
            device=device,
        )
        self._validate_floating_output(
            "SpeechReliabilityEstimator.learned_correction",
            reliability_output.learned_correction,
            expected_shape=(batch_size, 1),
            dtype=dtype,
            device=device,
        )
        self._validate_sample_valid_contract(
            "SpeechReliabilityEstimator",
            reliability_output.sample_valid,
            expected_valid,
        )
        if reliability_output.score_type not in _VALID_RELIABILITY_SCORE_TYPES:
            raise RuntimeError(
                "SpeechReliabilityEstimator returned unknown score_type "
                f"{reliability_output.score_type!r}."
            )
        expected_score_type = (
            "learned_gate_score"
            if speech_quality_prior is None
            else "quality_adjusted_reliability"
        )
        if reliability_output.score_type != expected_score_type:
            raise RuntimeError(
                "SpeechReliabilityEstimator score_type is inconsistent with "
                "quality-prior presence: expected "
                f"{expected_score_type!r}, received "
                f"{reliability_output.score_type!r}."
            )
        if speech_quality_prior is None:
            if reliability_output.quality_prior is not None:
                raise RuntimeError(
                    "SpeechReliabilityEstimator synthesized an unexpected quality prior."
                )
        elif (
            reliability_output.quality_prior is None
            or not torch.equal(
                reliability_output.quality_prior,
                speech_quality_prior,
            )
        ):
            raise RuntimeError(
                "SpeechReliabilityEstimator did not preserve the supplied quality prior."
            )
        if bool(
            (
                (reliability_output.speech_reliability < 0.0)
                | (reliability_output.speech_reliability > 1.0)
            ).any()
        ):
            raise RuntimeError(
                "SpeechReliabilityEstimator returned a score outside [0, 1]."
            )

        return AntiNoiseSpeechBranchOutput(
            speech_sequence=fusion_output.speech_sequence,
            speech_mask=feature_mask,
            noise_condition=noise_output.noise_condition,
            speech_reliability=reliability_output.speech_reliability,
            speech_layer_weights=fusion_output.speech_layer_weights,
            noise_layer_weights=noise_output.noise_layer_weights,
            sample_valid=expected_valid,
            reliability_score_type=reliability_output.score_type,
            reliability_correction=reliability_output.learned_correction,
            quality_prior=reliability_output.quality_prior,
        )
