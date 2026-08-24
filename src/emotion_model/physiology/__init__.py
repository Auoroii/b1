"""Physiology channel contracts, preprocessing, and feature modules."""

from emotion_model.physiology.channel_embedding import (
    PhysioChannelEmbedding,
    PhysioChannelEmbeddingOutput,
)
from emotion_model.physiology.channel_fusion import (
    PhysioChannelFusion,
    PhysioChannelFusionOutput,
)
from emotion_model.physiology.channel_metadata import (
    PhysioChannelSpec,
    PhysioChannelWindow,
    PhysioSignalKind,
)
from emotion_model.physiology.lightweight import (
    LightweightPhysioClassifierOutput,
    LightweightPhysioEmotionClassifier,
)
from emotion_model.physiology.multiscale_conv import (
    MultiScalePhysioConv,
    MultiScalePhysioConvOutput,
)
from emotion_model.physiology.normalization import (
    ChannelNormalizationStats,
    ChannelwiseZScoreNormalizer,
    NormalizationFitScope,
    NormalizationKey,
)
from emotion_model.physiology.physio_classifier import (
    PhysioEmotionClassifier,
    PhysioEmotionClassifierOutput,
)
from emotion_model.physiology.physiology_branch import (
    PhysiologicalEmotionBranch,
    PhysiologicalEmotionBranchOutput,
)
from emotion_model.physiology.preprocessing import (
    PhysioFilter,
    apply_channel_filter,
    combine_invalid_masks,
    detect_flatline_mask,
    detect_robust_outlier_mask,
    resample_channel_to_timeline,
    zero_invalid_values,
)
from emotion_model.physiology.quality import (
    PhysioChannelQuality,
    compute_channel_quality,
)
from emotion_model.physiology.reliability_estimator import (
    PhysioReliabilityEstimator,
    PhysioReliabilityOutput,
)
from emotion_model.physiology.residual_conv import (
    PhysioResidualConvBlock,
    PhysioResidualConvOutput,
)
from emotion_model.physiology.temporal_encoder import (
    PhysioRecurrentType,
    PhysioTemporalEncoder,
    PhysioTemporalEncoderOutput,
)

__all__ = [
    "ChannelNormalizationStats",
    "ChannelwiseZScoreNormalizer",
    "MultiScalePhysioConv",
    "MultiScalePhysioConvOutput",
    "LightweightPhysioClassifierOutput",
    "LightweightPhysioEmotionClassifier",
    "NormalizationFitScope",
    "NormalizationKey",
    "PhysioChannelEmbedding",
    "PhysioChannelEmbeddingOutput",
    "PhysioChannelFusion",
    "PhysioChannelFusionOutput",
    "PhysioChannelQuality",
    "PhysioChannelSpec",
    "PhysioChannelWindow",
    "PhysioEmotionClassifier",
    "PhysioEmotionClassifierOutput",
    "PhysioFilter",
    "PhysioResidualConvBlock",
    "PhysioResidualConvOutput",
    "PhysioRecurrentType",
    "PhysioReliabilityEstimator",
    "PhysioReliabilityOutput",
    "PhysioSignalKind",
    "PhysioTemporalEncoder",
    "PhysioTemporalEncoderOutput",
    "PhysiologicalEmotionBranch",
    "PhysiologicalEmotionBranchOutput",
    "apply_channel_filter",
    "combine_invalid_masks",
    "compute_channel_quality",
    "detect_flatline_mask",
    "detect_robust_outlier_mask",
    "resample_channel_to_timeline",
    "zero_invalid_values",
]
