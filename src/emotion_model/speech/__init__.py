"""Speech-modality components for emotion recognition."""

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
from emotion_model.speech.lightweight_noise_conditioned import (
    LightweightNoiseConditionedSpeechClassifier,
    LightweightSpeechClassifierOutput,
)
from emotion_model.speech.noise_condition import (
    NoiseConditionEncoder,
    NoiseConditionOutput,
)
from emotion_model.speech.reliability_estimator import (
    SpeechReliabilityEstimator,
    SpeechReliabilityOutput,
)
from emotion_model.speech.speech_branch import (
    AntiNoiseSpeechBranch,
    AntiNoiseSpeechBranchOutput,
)
from emotion_model.speech.speech_classifier import (
    SpeechEmotionClassifier,
    SpeechEmotionClassifierOutput,
)
from emotion_model.speech.wavlm_encoder import WavLMEncoder, WavLMEncoderOutput

__all__ = [
    "AdaptiveFeatureModulation",
    "AdaptiveFeatureModulationOutput",
    "AntiNoiseSpeechBranch",
    "AntiNoiseSpeechBranchOutput",
    "EmotionRepresentationLearner",
    "EmotionRepresentationOutput",
    "HierarchicalFeatureFusion",
    "HierarchicalFeatureFusionOutput",
    "LightweightNoiseConditionedSpeechClassifier",
    "LightweightSpeechClassifierOutput",
    "NoiseConditionEncoder",
    "NoiseConditionOutput",
    "SpeechReliabilityEstimator",
    "SpeechReliabilityOutput",
    "SpeechEmotionClassifier",
    "SpeechEmotionClassifierOutput",
    "WavLMEncoder",
    "WavLMEncoderOutput",
]
