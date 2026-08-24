"""Final public-API integration and import audit."""

from __future__ import annotations

import copy
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from emotion_model.common import LabelProtocol
from emotion_model.data import (
    AlignedMultimodalDataset,
    DatasetPartition,
    EmotionScores,
    MultimodalManifest,
    MultimodalWindowRecord,
    ParticipantSplit,
    PhysioChannelSourceRef,
    SpeechSourceData,
    TimedSourceRef,
    TimeInterval,
    collate_aligned_multimodal_samples,
    partition_manifest_by_participant,
)
from emotion_model.evaluation import (
    ModalityPattern,
    ParticipantEvaluationScope,
    evaluate_participant_independent,
)
from emotion_model.multimodal import (
    MultimodalBatchScheduler,
    MultimodalEmotionClassifier,
    ReliabilityAwareMultimodalFusion,
)
from emotion_model.physiology import (
    MultiScalePhysioConv,
    PhysioChannelEmbedding,
    PhysioChannelFusion,
    PhysioChannelSpec,
    PhysioChannelWindow,
    PhysioEmotionClassifier,
    PhysiologicalEmotionBranch,
    PhysioReliabilityEstimator,
    PhysioResidualConvBlock,
    PhysioSignalKind,
    PhysioTemporalEncoder,
)
from emotion_model.training import (
    MultimodalObjectiveConfig,
    MultimodalTrainingObjective,
    MultimodalTrainingState,
    load_multimodal_checkpoint,
    run_multimodal_validation_epoch,
    save_multimodal_checkpoint,
    train_multimodal_batch,
)
from tests.test_multimodal_routing import TinySpeechClassifier


class _MemorySpeechAdapter:
    """Return immutable-contract speech sources held in memory."""

    def __init__(self, sources: dict[str, SpeechSourceData]) -> None:
        self.sources = sources
        self.calls: list[TimedSourceRef] = []

    def load_speech(self, source: TimedSourceRef) -> SpeechSourceData:
        """Load one source as a CPU waveform ``[L]``."""
        self.calls.append(source)
        return self.sources[source.source_id]


class _MemoryPhysioAdapter:
    """Return explicitly timed physiology sources held in memory."""

    def __init__(self, sources: dict[str, PhysioChannelWindow]) -> None:
        self.sources = sources
        self.calls: list[PhysioChannelSourceRef] = []

    def load_physio(
        self,
        source: PhysioChannelSourceRef,
        spec: PhysioChannelSpec,
    ) -> PhysioChannelWindow:
        """Load one explicit channel window ``[T]``."""
        self.calls.append(source)
        loaded = self.sources[source.source.source_id]
        assert loaded.spec == spec
        return loaded


def _record(
    sample_id: str,
    participant_id: str,
    session_id: str,
    start: float,
    scores: tuple[float, float],
    *,
    speech_source_id: str | None,
    physio_sources: tuple[tuple[str, str], ...],
) -> MultimodalWindowRecord:
    """Build one one-second logical record without loading its sources."""
    interval = TimeInterval(start, start + 1.0)
    speech = (
        None
        if speech_source_id is None
        else TimedSourceRef(speech_source_id, interval)
    )
    physiology = tuple(
        PhysioChannelSourceRef(
            channel_name,
            TimedSourceRef(source_id, interval),
        )
        for channel_name, source_id in physio_sources
    )
    return MultimodalWindowRecord(
        sample_id,
        participant_id,
        session_id,
        interval,
        EmotionScores(*scores),
        speech,
        physiology,
    )


def _physio_window(
    spec: PhysioChannelSpec,
    start: float,
    values: tuple[float, float, float, float],
    mask: tuple[bool, bool, bool, bool],
) -> PhysioChannelWindow:
    """Build one four-point explicitly timed channel source."""
    return PhysioChannelWindow(
        spec,
        torch.tensor(values, dtype=torch.float32),
        torch.tensor(mask, dtype=torch.bool),
        start + torch.arange(4, dtype=torch.float64) / 4.0,
    )


def _build_public_pipeline() -> tuple[
    MultimodalManifest,
    ParticipantSplit,
    _MemorySpeechAdapter,
    _MemoryPhysioAdapter,
]:
    """Create an in-memory participant-independent multimodal fixture."""
    eda = PhysioChannelSpec(
        "eda",
        PhysioSignalKind.EDA,
        4.0,
        "uS",
    )
    temperature = PhysioChannelSpec(
        "temperature",
        PhysioSignalKind.TEMPERATURE,
        4.0,
        "degC",
    )
    records = (
        _record(
            "train-both",
            "participant-train",
            "session-train",
            0.0,
            (1.0, 5.0),
            speech_source_id="speech-train",
            physio_sources=(("eda", "eda-train"),),
        ),
        _record(
            "validation-both",
            "participant-validation",
            "session-validation",
            0.0,
            (5.0, 1.0),
            speech_source_id="speech-validation",
            physio_sources=(("temperature", "temperature-validation"),),
        ),
        _record(
            "test-both",
            "participant-test-1",
            "session-a",
            0.0,
            (1.0, 4.0),
            speech_source_id="speech-test-both",
            physio_sources=(("eda", "eda-test-gap"),),
        ),
        _record(
            "test-speech-only",
            "participant-test-1",
            "session-b",
            1.0,
            (5.0, 2.0),
            speech_source_id="speech-test-only",
            physio_sources=(),
        ),
        _record(
            "test-physiology-only",
            "participant-test-2",
            "session-a",
            0.0,
            (3.0, 5.0),
            speech_source_id=None,
            physio_sources=(("temperature", "temperature-test-only"),),
        ),
        _record(
            "test-neither",
            "participant-test-2",
            "session-b",
            1.0,
            (2.0, 3.0),
            speech_source_id=None,
            physio_sources=(("eda", "eda-test-invalid"),),
        ),
    )
    speech_sources = {
        source_id: SpeechSourceData(
            torch.linspace(-0.8, 0.9, 8, dtype=torch.float32)
            + index / 20.0,
            8,
            start,
        )
        for index, (source_id, start) in enumerate(
            (
                ("speech-train", 0.0),
                ("speech-validation", 0.0),
                ("speech-test-both", 0.0),
                ("speech-test-only", 1.0),
            )
        )
    }
    physiology_sources = {
        "eda-train": _physio_window(
            eda,
            0.0,
            (0.2, 0.4, 0.7, 0.5),
            (True, True, True, True),
        ),
        "temperature-validation": _physio_window(
            temperature,
            0.0,
            (36.1, 36.2, 36.3, 36.4),
            (True, True, True, True),
        ),
        "eda-test-gap": _physio_window(
            eda,
            0.0,
            (0.3, float("nan"), 0.8, 0.6),
            (True, False, True, True),
        ),
        "temperature-test-only": _physio_window(
            temperature,
            0.0,
            (35.9, 36.0, 36.1, 36.2),
            (True, True, True, True),
        ),
        "eda-test-invalid": _physio_window(
            eda,
            1.0,
            (
                float("nan"),
                float("inf"),
                float("-inf"),
                float("nan"),
            ),
            (False, False, False, False),
        ),
    }
    manifest = MultimodalManifest((eda, temperature), records)
    split = ParticipantSplit(
        ("participant-train",),
        ("participant-validation",),
        ("participant-test-1", "participant-test-2"),
    )
    return (
        manifest,
        split,
        _MemorySpeechAdapter(speech_sources),
        _MemoryPhysioAdapter(physiology_sources),
    )


def _dataset(
    records: tuple[MultimodalWindowRecord, ...],
    manifest: MultimodalManifest,
    speech_adapter: _MemorySpeechAdapter,
    physiology_adapter: _MemoryPhysioAdapter,
) -> AlignedMultimodalDataset:
    """Build one lazy CPU dataset for an already selected partition."""
    return AlignedMultimodalDataset(
        records,
        manifest.channel_specs,
        label_protocol=LabelProtocol.STRICT_DROP_MID,
        speech_adapter=speech_adapter,
        physio_adapter=physiology_adapter,
        required_speech_sample_rate_hz=8,
        physio_target_sample_rate_hz=4.0,
    )


def _model() -> MultimodalEmotionClassifier:
    """Build a fully registered tiny classifier with nonzero dropout."""
    specs = (
        PhysioChannelSpec("eda", PhysioSignalKind.EDA, 4.0, "uS"),
        PhysioChannelSpec(
            "temperature",
            PhysioSignalKind.TEMPERATURE,
            4.0,
            "degC",
        ),
    )
    physiology_branch = PhysiologicalEmotionBranch(
        PhysioChannelEmbedding(
            specs,
            2,
            dropout=0.2,
            use_channel_identity_embedding=True,
        ),
        MultiScalePhysioConv(
            specs,
            2,
            branch_dim=2,
            scales=((3, 1), (3, 2)),
            dropout=0.2,
        ),
        PhysioChannelFusion(
            specs,
            2,
            3,
            attention_hidden_dim=3,
            refinement_hidden_dim=3,
            dropout=0.2,
        ),
        PhysioResidualConvBlock(
            3,
            hidden_dim=3,
            kernel_size=3,
            dilations=(1, 2),
            dropout=0.2,
        ),
        PhysioTemporalEncoder(
            3,
            4,
            num_layers=1,
            bidirectional=True,
            dropout=0.2,
        ),
        PhysioReliabilityEstimator(
            4,
            quality_feature_dim=12,
            hidden_dim=4,
            dropout=0.2,
        ),
    )
    physiology_classifier = PhysioEmotionClassifier(
        physiology_branch,
        4,
        classifier_hidden_dim=5,
        dropout=0.2,
    )
    scheduler = MultimodalBatchScheduler(
        TinySpeechClassifier(3),
        physiology_classifier,
    )
    fusion = ReliabilityAwareMultimodalFusion(
        3,
        4,
        5,
        dropout=0.2,
    )
    return MultimodalEmotionClassifier(
        scheduler,
        fusion,
        5,
        classifier_hidden_dim=6,
        dropout=0.2,
        enable_independent_quadrant_head=True,
    )


def _assert_nested_equal(left: Any, right: Any) -> None:
    """Compare checkpoint-relevant nested basic objects exactly."""
    if isinstance(left, Tensor):
        assert isinstance(right, Tensor)
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert isinstance(right, dict)
        assert left.keys() == right.keys()
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert isinstance(right, type(left))
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right, strict=True):
            _assert_nested_equal(left_item, right_item)
    else:
        assert left == right


def _source_snapshots(
    speech_adapter: _MemorySpeechAdapter,
    physiology_adapter: _MemoryPhysioAdapter,
) -> tuple[dict[str, Tensor], dict[str, tuple[Tensor, Tensor, Tensor]]]:
    """Clone adapter-owned tensors for a final non-mutation assertion."""
    speech = {
        key: value.waveform.clone()
        for key, value in speech_adapter.sources.items()
    }
    physiology = {
        key: (
            value.values.clone(),
            value.valid_mask.clone(),
            value.timestamps_seconds.clone(),
        )
        for key, value in physiology_adapter.sources.items()
    }
    return speech, physiology


def test_public_end_to_end_pipeline_checkpoint_resume_and_evaluation() -> None:
    """Exercise the complete library workflow with all availability patterns."""
    torch.manual_seed(2407)
    manifest, split, speech_adapter, physiology_adapter = (
        _build_public_pipeline()
    )
    original_records = manifest.records
    source_snapshots = _source_snapshots(
        speech_adapter,
        physiology_adapter,
    )
    partitioned = partition_manifest_by_participant(manifest, split)
    assert tuple(
        record.participant_id for record in partitioned.test_records
    ) == (
        "participant-test-1",
        "participant-test-1",
        "participant-test-2",
        "participant-test-2",
    )

    train_dataset = _dataset(
        partitioned.train_records,
        manifest,
        speech_adapter,
        physiology_adapter,
    )
    validation_dataset = _dataset(
        partitioned.validation_records,
        manifest,
        speech_adapter,
        physiology_adapter,
    )
    test_dataset = _dataset(
        partitioned.test_records,
        manifest,
        speech_adapter,
        physiology_adapter,
    )
    train_batch = collate_aligned_multimodal_samples(
        tuple(train_dataset[index] for index in range(len(train_dataset)))
    )
    validation_batch = collate_aligned_multimodal_samples(
        tuple(
            validation_dataset[index]
            for index in range(len(validation_dataset))
        )
    )
    test_samples = tuple(
        test_dataset[index] for index in range(len(test_dataset))
    )
    test_batch = collate_aligned_multimodal_samples(test_samples)

    assert test_batch.speech_available.tolist() == [True, True, False, False]
    assert test_batch.physiology_available.tolist() == [
        True,
        False,
        True,
        False,
    ]
    assert test_batch.speech is not None
    assert test_batch.physiology is not None
    assert test_batch.speech.batch_indices.tolist() == [0, 1]
    assert test_batch.physiology.batch_indices.tolist() == [0, 2]
    assert test_samples[0].physio_valid_mask is not None
    assert test_samples[0].physio_valid_mask[:, 0].tolist() == [
        True,
        False,
        True,
        True,
    ]
    assert test_samples[0].physio_channel_mask is not None
    assert test_samples[0].physio_channel_mask.tolist() == [True, False]
    assert test_batch.arousal_labels.tolist() == [0, 1, -100, 0]
    assert test_batch.valence_labels.tolist() == [1, 0, 1, -100]

    model = _model()
    objective = MultimodalTrainingObjective(MultimodalObjectiveConfig())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3.0e-3,
        weight_decay=0.0,
    )
    model.train()
    arousal_before = model.arousal_head.weight.detach().clone()
    assert model.quadrant_head is not None
    quadrant_before = model.quadrant_head.weight.detach().clone()
    labels_before = (
        train_batch.arousal_labels.clone(),
        train_batch.valence_labels.clone(),
        train_batch.quadrant_labels.clone(),
    )
    train_output = train_multimodal_batch(
        model,
        objective,
        train_batch,
        optimizer,
    )
    assert train_output.optimizer_step_performed
    assert bool(train_output.gradient_norm > 0)
    assert optimizer.state
    assert not torch.equal(model.arousal_head.weight, arousal_before)
    assert torch.equal(model.quadrant_head.weight, quadrant_before)
    assert model.quadrant_head.weight.grad is None
    assert torch.equal(train_batch.arousal_labels, labels_before[0])
    assert torch.equal(train_batch.valence_labels, labels_before[1])
    assert torch.equal(train_batch.quadrant_labels, labels_before[2])

    validation_epoch = run_multimodal_validation_epoch(
        model,
        objective,
        (validation_batch,),
    )
    assert validation_epoch.batch_count == 1
    assert validation_epoch.supervised_batch_count == 1
    assert validation_epoch.optimizer_step_count == 0

    model.train()
    checkpoint_root = Path.cwd() / "tmp" / (
        f"pytest-final-audit-{uuid.uuid4().hex}"
    )
    checkpoint_root.mkdir(parents=True)
    checkpoint_path = checkpoint_root / "audit.pt"
    try:
        training_state = MultimodalTrainingState(
            completed_epochs=1,
            global_optimizer_steps=1,
            best_validation_loss=validation_epoch.loss_averages.total_loss,
        )
        rng_at_checkpoint = torch.get_rng_state().clone()
        save_multimodal_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            objective=objective,
            training_state=training_state,
            extra_metadata={"partition": "participant-independent-audit"},
        )
        assert torch.equal(torch.get_rng_state(), rng_at_checkpoint)

        reference_resume = train_multimodal_batch(
            model,
            objective,
            train_batch,
            optimizer,
        )
        assert reference_resume.optimizer_step_performed
        reference_model_state = copy.deepcopy(model.state_dict())
        reference_optimizer_state = copy.deepcopy(optimizer.state_dict())

        restored_model = _model()
        restored_optimizer = torch.optim.AdamW(
            restored_model.parameters(),
            lr=3.0e-3,
            weight_decay=0.0,
        )
        restored_model.train()
        torch.manual_seed(9999)
        loaded = load_multimodal_checkpoint(
            checkpoint_path,
            model=restored_model,
            optimizer=restored_optimizer,
            objective=objective,
        )
        assert loaded.training_state == training_state
        assert loaded.rng_state_restored
        assert torch.equal(torch.get_rng_state(), rng_at_checkpoint)
        restored_resume = train_multimodal_batch(
            restored_model,
            objective,
            train_batch,
            restored_optimizer,
        )
        assert restored_resume.optimizer_step_performed
        _assert_nested_equal(
            restored_model.state_dict(),
            reference_model_state,
        )
        _assert_nested_equal(
            restored_optimizer.state_dict(),
            reference_optimizer_state,
        )

        scope = ParticipantEvaluationScope(
            split,
            DatasetPartition.TEST,
        )
        evaluation = evaluate_participant_independent(
            restored_model,
            objective,
            (test_batch,),
            scope=scope,
        )
        assert evaluation.record_count == 4
        assert evaluation.participant_ids == (
            "participant-test-1",
            "participant-test-2",
        )
        assert evaluation.modality_pattern_counts == {
            ModalityPattern.BOTH: 1,
            ModalityPattern.SPEECH_ONLY: 1,
            ModalityPattern.PHYSIOLOGY_ONLY: 1,
            ModalityPattern.NEITHER: 1,
        }
        assert len(evaluation.participant_metrics) == 2
        assert len(evaluation.modality_stratum_metrics) == 4
        assert evaluation.predictions.sample_valid.tolist() == [
            True,
            True,
            True,
            False,
        ]
        assert evaluation.predictions.arousal_predictions[-1].item() == -100
        assert evaluation.predictions.valence_predictions[-1].item() == -100
        assert evaluation.predictions.quadrant_predictions[-1].item() == -100
        for metric in (
            evaluation.overall_metrics.arousal,
            evaluation.overall_metrics.valence,
            evaluation.overall_metrics.quadrant,
        ):
            for value in (
                metric.accuracy,
                metric.macro_precision,
                metric.macro_recall,
                metric.macro_f1,
                metric.balanced_accuracy,
            ):
                assert 0.0 <= value <= 1.0
    finally:
        shutil.rmtree(checkpoint_root)

    assert manifest.records == original_records
    for key, expected in source_snapshots[0].items():
        assert torch.equal(speech_adapter.sources[key].waveform, expected)
    for key, expected in source_snapshots[1].items():
        actual = physiology_adapter.sources[key]
        torch.testing.assert_close(
            actual.values,
            expected[0],
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )
        assert torch.equal(actual.valid_mask, expected[1])
        assert torch.equal(actual.timestamps_seconds, expected[2])


def test_public_imports_are_side_effect_free_in_a_new_python_process() -> None:
    """Import the public workflow without changing the PyTorch CPU RNG state."""
    script = """
import torch
torch.manual_seed(123456)
before = torch.get_rng_state().clone()
from emotion_model.data import (
    AlignedMultimodalDataset,
    MultimodalManifest,
    ParticipantSplit,
    collate_aligned_multimodal_samples,
    partition_manifest_by_participant,
)
from emotion_model.multimodal import (
    MultimodalEmotionClassifier,
    ReliabilityAwareMultimodalFusion,
)
from emotion_model.training import (
    MultimodalTrainingObjective,
    load_multimodal_checkpoint,
    run_multimodal_validation_epoch,
    save_multimodal_checkpoint,
    train_multimodal_batch,
)
from emotion_model.evaluation import (
    ParticipantEvaluationScope,
    evaluate_participant_independent,
)
assert torch.equal(torch.get_rng_state(), before)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        cwd=Path.cwd(),
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
