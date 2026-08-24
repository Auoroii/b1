"""Top-level multimodal emotion recognition components."""

from emotion_model.multimodal.classifier import (
    MultimodalEmotionClassifier,
    MultimodalEmotionClassifierOutput,
)
from emotion_model.multimodal.fixed_fusion import (
    FixedAvailabilityMultimodalFusion,
)
from emotion_model.multimodal.losses import (
    class_weighted_cross_entropy,
    multiclass_focal_loss,
)
from emotion_model.multimodal.reliability_fusion import (
    ReliabilityAwareFusionOutput,
    ReliabilityAwareMultimodalFusion,
)
from emotion_model.multimodal.routing import (
    ModalityAvailabilityMasks,
    MultimodalBatchScheduler,
    ScatteredModalityPrediction,
    ScheduledModalityOutputs,
    scatter_compact_rows,
)
from emotion_model.multimodal.task_adaptive_fusion import (
    TaskAdaptiveMultimodalFusion,
)

__all__ = [
    "ModalityAvailabilityMasks",
    "FixedAvailabilityMultimodalFusion",
    "MultimodalBatchScheduler",
    "MultimodalEmotionClassifier",
    "MultimodalEmotionClassifierOutput",
    "ReliabilityAwareFusionOutput",
    "ReliabilityAwareMultimodalFusion",
    "ScatteredModalityPrediction",
    "ScheduledModalityOutputs",
    "TaskAdaptiveMultimodalFusion",
    "class_weighted_cross_entropy",
    "multiclass_focal_loss",
    "scatter_compact_rows",
]
