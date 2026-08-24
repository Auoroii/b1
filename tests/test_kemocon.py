"""Offline tests for K-EmoCon preparation and source adapters."""

from __future__ import annotations

import csv
import shutil
import uuid
import wave
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from transformers import WavLMConfig, WavLMModel

from emotion_model.common import LabelProtocol
from emotion_model.data import (
    EmotionScores,
    KEmoConPhysioAdapter,
    KEmoConSpeechAdapter,
    MultimodalManifest,
    MultimodalWindowRecord,
    TimedSourceRef,
    TimeInterval,
    build_kemocon_dyad_ratio_split,
    build_kemocon_dyad_splits,
    build_kemocon_manifest,
    kemocon_channel_specs,
)
from emotion_model.experiments import (
    build_configured_kemocon_split,
    build_kemocon_class_weights,
    build_kemocon_model,
    load_kemocon_experiment_config,
)


@pytest.fixture
def workspace_tmp_path() -> Iterator[Path]:
    """Provide a writable workspace-local directory on restricted Windows."""

    path = Path("tmp") / f"kemocon-tests-{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _write_pcm(path: Path, *, seconds: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x00\x00" * 16000 * seconds)


def _write_csv(
    path: Path,
    fieldnames: tuple[str, ...],
    rows: tuple[tuple[object, ...], ...],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fieldnames)
        writer.writerows(rows)


def _data_root(tmp_path: Path) -> Path:
    root = tmp_path / "K-EmoCon"
    _write_csv(
        root / "metadata" / "subjects.csv",
        ("pid", "initTime", "startTime", "endTime"),
        (
            (1, 0, 100_000, 110_000),
            (2, 0, 100_000, 110_000),
        ),
    )
    _write_pcm(root / "debate_audios" / "p1.p2.wav")
    for participant in ("P1", "P2"):
        _write_pcm(root / "pre_audio" / f"{participant}.wav")
        _write_csv(
            root
            / "emotion_annotations"
            / "self_annotations"
            / f"{participant}.self.csv",
            ("seconds", "arousal", "valence"),
            (
                (5, 1, 5),
                (10, 3, 2),
                (15, 4, 4),
            ),
        )
    rows = (
        (100_000.0, 1, 0.0, "A00001"),
        (101_000.0, 1, 1.0, "A00001"),
        (104_000.0, 1, 2.0, "A00001"),
        (105_000.0, 1, 3.0, "A00001"),
    )
    for file_name in ("E4_BVP.csv", "E4_EDA.csv", "E4_TEMP.csv"):
        _write_csv(
            root / "e4_data" / "1" / file_name,
            ("timestamp", "pid", "value", "device_serial"),
            rows,
        )
    return root


def test_manifest_uses_relative_sources_and_drops_audio_tail(
    workspace_tmp_path: Path,
) -> None:
    """Keep two complete windows per participant and portable source IDs."""

    report = build_kemocon_manifest(_data_root(workspace_tmp_path))
    assert report.participant_count == 2
    assert report.session_count == 1
    assert report.record_count == 4
    assert report.skipped_tail_windows == 2
    assert report.skipped_annotation_rows == 0
    first = report.manifest.records[0]
    assert first.sample_id == "P1-self-0000"
    assert first.session_id == "P1-P2"
    assert first.speech_source is not None
    assert first.speech_source.source_id == "pre_audio/P1.wav"
    assert tuple(source.channel_name for source in first.physio_sources) == (
        "bvp",
        "eda",
        "temperature",
    )
    assert all(
        not Path(source.source.source_id).is_absolute()
        for source in first.physio_sources
    )


def test_adapters_load_only_declared_window_and_preserve_mask_semantics(
    workspace_tmp_path: Path,
) -> None:
    """Return speech ``[80000]`` and channel values/masks ``[T]`` on CPU."""

    root = _data_root(workspace_tmp_path)
    report = build_kemocon_manifest(root)
    record = report.manifest.records[0]
    assert record.speech_source is not None
    speech = KEmoConSpeechAdapter(root).load_speech(record.speech_source)
    assert speech.waveform.shape == (80_000,)
    assert speech.sample_rate_hz == 16_000
    assert speech.timeline_start_seconds == 0.0

    sources = {source.channel_name: source for source in record.physio_sources}
    specs = {spec.name: spec for spec in report.manifest.channel_specs}
    adapter = KEmoConPhysioAdapter(root)
    bvp = adapter.load_physio(sources["bvp"], specs["bvp"])
    eda = adapter.load_physio(sources["eda"], specs["eda"])
    assert bvp.values.shape == bvp.valid_mask.shape
    assert bvp.timestamps_seconds.shape == bvp.values.shape
    assert bvp.valid_mask.tolist() == [True, True, True]
    assert eda.valid_mask.tolist() == [False, True, True]
    assert eda.values[0].item() == 0.0


def _split_manifest() -> MultimodalManifest:
    records = tuple(
        MultimodalWindowRecord(
            sample_id=f"P{participant}-sample",
            participant_id=f"P{participant}",
            session_id=f"P{left}-P{left + 1}",
            window=TimeInterval(0.0, 5.0),
            emotion_scores=EmotionScores(1.0, 5.0),
            speech_source=TimedSourceRef(
                f"pre_audio/P{participant}.wav",
                TimeInterval(0.0, 5.0),
            ),
        )
        for left in (1, 3, 5)
        for participant in (left, left + 1)
    )
    return MultimodalManifest(channel_specs=(), records=records)


def test_dyad_splits_never_separate_session_participants() -> None:
    """Assign both participants from every debate to one partition."""

    manifest = _split_manifest()
    splits = build_kemocon_dyad_splits(manifest, num_folds=3, seed=7)
    assert len(splits) == 3
    for split in splits:
        assignments = {
            participant: split.partition_for_participant(participant)
            for participant in (
                *split.train_participant_ids,
                *split.validation_participant_ids,
                *split.test_participant_ids,
            )
        }
        for left in (1, 3, 5):
            assert assignments[f"P{left}"] == assignments[f"P{left + 1}"]


def test_dyad_ratio_split_approximates_target_without_session_leakage() -> None:
    """Approximate 70/15/15 with complete, deterministic debate dyads."""

    records = tuple(
        MultimodalWindowRecord(
            sample_id=f"P{participant}-sample-{window_index}",
            participant_id=f"P{participant}",
            session_id=f"P{left}-P{left + 1}",
            window=TimeInterval(
                float(window_index * 5),
                float((window_index + 1) * 5),
            ),
            emotion_scores=EmotionScores(1.0, 5.0),
            speech_source=TimedSourceRef(
                f"pre_audio/P{participant}.wav",
                TimeInterval(0.0, 100.0),
            ),
        )
        for left in range(1, 21, 2)
        for participant in (left, left + 1)
        for window_index in range((left + 1) // 2)
    )
    manifest = MultimodalManifest(channel_specs=(), records=records)

    split = build_kemocon_dyad_ratio_split(
        manifest,
        train_fraction=0.70,
        validation_fraction=0.15,
        test_fraction=0.15,
        seed=42,
    )
    reordered = MultimodalManifest(
        channel_specs=(),
        records=tuple(reversed(records)),
    )
    assert split == build_kemocon_dyad_ratio_split(
        reordered,
        train_fraction=0.70,
        validation_fraction=0.15,
        test_fraction=0.15,
        seed=42,
    )
    fresh_split = build_kemocon_dyad_ratio_split(
        manifest,
        train_fraction=0.70,
        validation_fraction=0.15,
        test_fraction=0.15,
        seed=2026,
    )
    assert fresh_split.test_participant_ids != split.test_participant_ids
    assert tuple(
        map(
            len,
            (
                split.train_participant_ids,
                split.validation_participant_ids,
                split.test_participant_ids,
            ),
        )
    ) == (14, 4, 2)
    partition_counts = tuple(
        sum(
            record.participant_id in participant_ids
            for record in records
        )
        for participant_ids in (
            set(split.train_participant_ids),
            set(split.validation_participant_ids),
            set(split.test_participant_ids),
        )
    )
    total_count = sum(partition_counts)
    assert abs(partition_counts[0] / total_count - 0.70) < 0.10
    assert abs(partition_counts[1] / total_count - 0.15) < 0.10
    assert abs(partition_counts[2] / total_count - 0.15) < 0.10
    for left in range(1, 21, 2):
        assert split.partition_for_participant(
            f"P{left}"
        ) == split.partition_for_participant(f"P{left + 1}")


@pytest.mark.parametrize(
    ("fractions", "exception"),
    [
        ((0.70, 0.15, 0.10), ValueError),
        ((0.70, 0.30, 0.0), ValueError),
        ((0.70, 0.15, True), TypeError),
    ],
)
def test_dyad_ratio_split_rejects_invalid_fractions(
    fractions: tuple[object, object, object],
    exception: type[Exception],
) -> None:
    """Reject non-positive, non-numeric, or non-unit split fractions."""

    with pytest.raises(exception):
        build_kemocon_dyad_ratio_split(
            _split_manifest(),
            train_fraction=fractions[0],  # type: ignore[arg-type]
            validation_fraction=fractions[1],  # type: ignore[arg-type]
            test_fraction=fractions[2],  # type: ignore[arg-type]
        )


def test_configured_split_preserves_rotating_v1_and_uses_fixed_v3() -> None:
    """Route legacy configs to folds and V3 to its sole ratio split."""

    manifest = _split_manifest()
    legacy = load_kemocon_experiment_config(Path("configs/kemocon_v1.yaml"))
    legacy_split = replace(legacy.split, num_folds=3)
    assert build_configured_kemocon_split(
        manifest,
        legacy_split,
        fold_index=0,
    ) == build_kemocon_dyad_splits(manifest, num_folds=3, seed=42)[0]

    lightweight = load_kemocon_experiment_config(
        Path("configs/kemocon_v3_lightweight.yaml")
    )
    fixed = build_configured_kemocon_split(
        manifest,
        lightweight.split,
        fold_index=0,
    )
    assert all(
        len(participants) == 2
        for participants in (
            fixed.train_participant_ids,
            fixed.validation_participant_ids,
            fixed.test_participant_ids,
        )
    )
    with pytest.raises(ValueError, match="outside configured runs"):
        build_configured_kemocon_split(
            manifest,
            lightweight.split,
            fold_index=1,
        )


def test_config_requires_relative_paths_and_uses_4090_batch_default(
    workspace_tmp_path: Path,
) -> None:
    """Parse the checked-in relative config and reject an absolute data root."""

    config = load_kemocon_experiment_config(Path("configs/kemocon_v1.yaml"))
    assert config.training.batch_size == 16
    assert config.training.device == "cuda"
    assert not config.paths.data_root.is_absolute()
    bad = workspace_tmp_path / "bad.yaml"
    text = Path("configs/kemocon_v1.yaml").read_text(encoding="utf-8")
    absolute = workspace_tmp_path.resolve().as_posix()
    bad.write_text(
        text.replace("data_root: data/K-EmoCon", f"data_root: {absolute}"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="project-relative"):
        load_kemocon_experiment_config(bad)


def test_participant_balanced_class_weights_equalize_person_mass() -> None:
    """Compute task class mass after giving every participant total weight one."""

    records = tuple(
        [
            _record(
                f"low-{index}",
                "P1",
                "P1-P2",
                float(index),
                scores=EmotionScores(1.0, 1.0),
            )
            for index in range(10)
        ]
        + [
            _record(
                "high-0",
                "P2",
                "P1-P2",
                10.0,
                scores=EmotionScores(5.0, 5.0),
            )
        ]
    )
    weights = build_kemocon_class_weights(
        records,
        protocol=LabelProtocol.OFFICIAL_MID_HIGH,
        device=torch.device("cpu"),
        participant_balanced=True,
    )

    assert torch.allclose(weights.arousal, torch.ones(2))
    assert torch.allclose(weights.valence, torch.ones(2))


def test_class_weight_power_softens_inverse_frequency_without_changing_classes() -> None:
    """Use square-root weighting while retaining the original class ordering."""

    records = tuple(
        [
            _record(
                f"low-{index}",
                "P1",
                "P1-P2",
                float(index),
                scores=EmotionScores(1.0, 1.0),
            )
            for index in range(3)
        ]
        + [
            _record(
                "high-0",
                "P2",
                "P1-P2",
                3.0,
                scores=EmotionScores(5.0, 5.0),
            )
        ]
    )
    full = build_kemocon_class_weights(
        records,
        protocol=LabelProtocol.OFFICIAL_MID_HIGH,
        device=torch.device("cpu"),
        class_weight_power=1.0,
    )
    softened = build_kemocon_class_weights(
        records,
        protocol=LabelProtocol.OFFICIAL_MID_HIGH,
        device=torch.device("cpu"),
        class_weight_power=0.5,
    )
    uniform = build_kemocon_class_weights(
        records,
        protocol=LabelProtocol.OFFICIAL_MID_HIGH,
        device=torch.device("cpu"),
        class_weight_power=0.0,
    )

    expected_full = torch.tensor([2.0 / 3.0, 2.0])
    assert torch.allclose(full.arousal, expected_full)
    assert torch.allclose(full.valence, expected_full)
    assert torch.allclose(softened.arousal, expected_full.sqrt())
    assert torch.allclose(softened.valence, expected_full.sqrt())
    assert torch.equal(uniform.arousal, torch.ones(2))
    assert torch.equal(uniform.valence, torch.ones(2))


@pytest.mark.parametrize(
    ("power", "exception"),
    [
        (True, TypeError),
        (-0.1, ValueError),
        (1.1, ValueError),
        (float("nan"), ValueError),
    ],
)
def test_class_weight_power_rejects_invalid_values(
    power: object,
    exception: type[Exception],
) -> None:
    """Reject booleans, non-finite values, and exponents outside [0, 1]."""

    records = (
        _record(
            "low",
            "P1",
            "P1-P2",
            0.0,
            scores=EmotionScores(1.0, 1.0),
        ),
        _record(
            "high",
            "P2",
            "P1-P2",
            1.0,
            scores=EmotionScores(5.0, 5.0),
        ),
    )
    with pytest.raises(exception, match="class_weight_power"):
        build_kemocon_class_weights(
            records,
            protocol=LabelProtocol.OFFICIAL_MID_HIGH,
            device=torch.device("cpu"),
            class_weight_power=power,  # type: ignore[arg-type]
        )


def test_v2_config_preserves_baseline_and_declares_robust_training() -> None:
    """Keep V1 reproducible while enabling V2 selection and regularization."""

    baseline = load_kemocon_experiment_config(
        Path("configs/kemocon_v1.yaml")
    )
    improved = load_kemocon_experiment_config(
        Path("configs/kemocon_v2.yaml")
    )

    assert baseline.training.checkpoint_selection_metric == "validation_loss"
    assert not baseline.training.lr_scheduler_enabled
    assert baseline.training.physiology_modality_dropout == 0.0
    assert baseline.training.speech_modality_dropout == 0.0
    assert not baseline.training.participant_balanced_sampling
    assert not baseline.training.threshold_calibration_enabled
    assert baseline.training.evaluate_ablation
    assert baseline.loss.class_weight_power == pytest.approx(1.0)
    assert improved.paths.output_dir == Path("runs/kemocon_v2")
    assert improved.training.batch_size == 32
    assert improved.training.learning_rate == pytest.approx(5e-5)
    assert improved.training.checkpoint_selection_metric == "mean_macro_f1"
    assert improved.training.lr_scheduler_enabled
    assert improved.training.lr_scheduler_factor == 0.5
    assert improved.training.lr_scheduler_patience == 2
    assert improved.training.min_learning_rate == pytest.approx(1e-6)
    assert improved.training.physiology_modality_dropout == 0.2
    assert improved.training.speech_modality_dropout == 0.0
    assert not improved.training.participant_balanced_sampling
    assert not improved.training.threshold_calibration_enabled
    assert improved.training.evaluate_ablation
    assert improved.model.dropout == 0.3
    assert improved.loss.class_weight_power == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "checkpoint_selection_metric: mean_macro_f1",
            "checkpoint_selection_metric: unknown",
            "checkpoint_selection_metric",
        ),
        (
            "lr_scheduler_factor: 0.5",
            "lr_scheduler_factor: 1.0",
            "lr_scheduler_factor",
        ),
        (
            "lr_scheduler_patience: 2",
            "lr_scheduler_patience: -1",
            "lr_scheduler_patience",
        ),
        (
            "min_learning_rate: 0.000001",
            "min_learning_rate: 0.001",
            "min_learning_rate",
        ),
        (
            "physiology_modality_dropout: 0.2",
            "physiology_modality_dropout: 1.0",
            "physiology_modality_dropout",
        ),
    ],
)
def test_v2_config_rejects_invalid_robust_training_controls(
    workspace_tmp_path: Path,
    old: str,
    new: str,
    message: str,
) -> None:
    """Reject invalid checkpoint, scheduler, and modality-dropout controls."""

    source = Path("configs/kemocon_v2.yaml").read_text(encoding="utf-8")
    assert old in source
    path = workspace_tmp_path / f"{message}.yaml"
    path.write_text(source.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_kemocon_experiment_config(path)


def test_model_builder_loads_only_a_local_twelve_layer_wavlm(
    workspace_tmp_path: Path,
) -> None:
    """Assemble the complete classifier from a tiny offline local checkpoint."""

    model_directory = workspace_tmp_path / "tiny-wavlm"
    WavLMModel(
        WavLMConfig(
            hidden_size=32,
            num_hidden_layers=12,
            num_attention_heads=4,
            intermediate_size=64,
            conv_dim=(8, 8, 8, 8, 8, 8, 8),
            conv_stride=(5, 2, 2, 2, 2, 2, 2),
            conv_kernel=(10, 3, 3, 3, 3, 2, 2),
            num_conv_pos_embedding_groups=4,
        )
    ).save_pretrained(model_directory)
    config = load_kemocon_experiment_config(Path("configs/kemocon_v1.yaml"))
    local_config = replace(
        config,
        paths=replace(config.paths, wavlm_model=model_directory),
        model=replace(
            config.model,
            speech_hidden_dim=32,
            noise_condition_dim=16,
            speech_attention_heads=4,
            physiology_channel_dim=4,
            physiology_branch_dim=2,
            physiology_fusion_dim=8,
            physiology_temporal_dim=16,
            fusion_dim=16,
            classifier_hidden_dim=16,
        ),
    )
    model = build_kemocon_model(
        local_config,
        kemocon_channel_specs(),
        project_root=Path(".").resolve(),
        device=torch.device("cpu"),
    )
    assert model.batch_scheduler.speech_classifier.speech_branch.wavlm_encoder.freeze_wavlm
    assert not any(
        parameter.requires_grad
        for parameter in (
            model.batch_scheduler.speech_classifier.speech_branch.wavlm_encoder
            .model.parameters()
        )
    )
