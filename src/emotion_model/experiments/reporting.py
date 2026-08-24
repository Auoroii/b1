"""Structured, portable experiment artifacts for K-EmoCon runs."""

from __future__ import annotations

import json
import os
import platform
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

import torch
import transformers
import yaml  # type: ignore[import-untyped]

from emotion_model.data import MultimodalWindowRecord, PartitionedManifest
from emotion_model.evaluation import (
    ClassificationMetrics,
    EmotionTaskMetrics,
    ParticipantIndependentEvaluationOutput,
)


def write_json_artifact(path: Path, payload: Mapping[str, object]) -> None:
    """Atomically write one UTF-8 JSON object to ``path``.

    Args:
        path: Output file whose parent directory already exists.
        payload: JSON-serializable string-key mapping without tensors.

    Raises:
        TypeError: If public inputs have invalid types.
        FileNotFoundError: If the output parent directory does not exist.
    """

    if not isinstance(path, Path):
        raise TypeError("path must be a Path.")
    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping.")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"artifact parent does not exist: {path.parent}")
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def append_jsonl_artifact(path: Path, payload: Mapping[str, object]) -> None:
    """Append and flush one compact JSON object to a UTF-8 JSONL artifact."""

    if not isinstance(path, Path):
        raise TypeError("path must be a Path.")
    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping.")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"artifact parent does not exist: {path.parent}")
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_effective_config_snapshot(
    source_path: Path,
    destination_path: Path,
    *,
    fold_index: int,
) -> None:
    """Write effective YAML configuration with the CLI fold override applied."""

    if not isinstance(source_path, Path) or not source_path.is_file():
        raise FileNotFoundError(f"configuration does not exist: {source_path}")
    if not isinstance(destination_path, Path):
        raise TypeError("destination_path must be a Path.")
    if not isinstance(fold_index, int) or isinstance(fold_index, bool):
        raise TypeError("fold_index must be an integer.")
    if fold_index < 0:
        raise ValueError("fold_index must be non-negative.")
    with source_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict) or not isinstance(raw.get("split"), dict):
        raise ValueError("configuration must contain a split mapping.")
    raw["split"]["fold_index"] = fold_index
    temporary = destination_path.with_name(f".{destination_path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            yaml.safe_dump(
                raw,
                stream,
                allow_unicode=True,
                sort_keys=False,
            )
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(destination_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def build_environment_summary(device: torch.device) -> dict[str, object]:
    """Return JSON-compatible Python, dependency, CUDA, and GPU information."""

    if not isinstance(device, torch.device):
        raise TypeError("device must be torch.device.")
    cuda_available = torch.cuda.is_available()
    gpus: list[dict[str, object]] = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            gpus.append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory_bytes": properties.total_memory,
                    "compute_capability": [
                        properties.major,
                        properties.minor,
                    ],
                }
            )
    return {
        "python": sys.version,
        "python_executable": Path(sys.executable).name,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "requested_device": str(device),
        "cuda_available": cuda_available,
        "cuda_runtime_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_count": len(gpus),
        "gpus": gpus,
    }


def _record_partition_summary(
    records: Sequence[MultimodalWindowRecord],
    participant_ids: Sequence[str],
) -> dict[str, object]:
    session_ids = sorted({record.session_id for record in records})
    speech_count = sum(record.speech_available for record in records)
    physiology_count = sum(record.physiology_available for record in records)
    both_count = sum(
        record.speech_available and record.physiology_available
        for record in records
    )
    speech_only_count = sum(
        record.speech_available and not record.physiology_available
        for record in records
    )
    physiology_only_count = sum(
        not record.speech_available and record.physiology_available
        for record in records
    )
    neither_count = (
        len(records) - both_count - speech_only_count - physiology_only_count
    )
    return {
        "record_count": len(records),
        "participant_count": len(participant_ids),
        "participant_ids": list(participant_ids),
        "session_count": len(session_ids),
        "session_ids": session_ids,
        "speech_declared_count": speech_count,
        "physiology_declared_count": physiology_count,
        "modality_pattern_counts": {
            "both": both_count,
            "speech_only": speech_only_count,
            "physiology_only": physiology_only_count,
            "neither": neither_count,
        },
    }


def build_split_summary(
    partitioned: PartitionedManifest,
    *,
    fold_index: int,
    split_seed: int,
) -> dict[str, object]:
    """Return record, participant, session, and modality counts per partition."""

    if not isinstance(partitioned, PartitionedManifest):
        raise TypeError("partitioned must be PartitionedManifest.")
    for name, value in (("fold_index", fold_index), ("split_seed", split_seed)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer.")
    split = partitioned.split
    return {
        "fold_index": fold_index,
        "split_seed": split_seed,
        "partitions": {
            "train": _record_partition_summary(
                partitioned.train_records,
                split.train_participant_ids,
            ),
            "validation": _record_partition_summary(
                partitioned.validation_records,
                split.validation_participant_ids,
            ),
            "test": _record_partition_summary(
                partitioned.test_records,
                split.test_participant_ids,
            ),
        },
    }


def classification_metrics_summary(
    metrics: ClassificationMetrics,
) -> dict[str, object]:
    """Convert one CPU ``[K,K]`` confusion-matrix result to JSON values."""

    if not isinstance(metrics, ClassificationMetrics):
        raise TypeError("metrics must be ClassificationMetrics.")
    return {
        "evaluated_count": metrics.evaluated_count,
        "correct_count": metrics.correct_count,
        "accuracy": metrics.accuracy,
        "macro_precision": metrics.macro_precision,
        "macro_recall": metrics.macro_recall,
        "macro_f1": metrics.macro_f1,
        "balanced_accuracy": metrics.balanced_accuracy,
        "confusion_matrix": metrics.confusion_matrix.tolist(),
        "class_support": metrics.class_support.tolist(),
    }


def emotion_metrics_summary(metrics: EmotionTaskMetrics) -> dict[str, object]:
    """Convert arousal ``[2]``, valence ``[2]``, and quadrant ``[4]`` metrics."""

    if not isinstance(metrics, EmotionTaskMetrics):
        raise TypeError("metrics must be EmotionTaskMetrics.")
    return {
        "arousal": classification_metrics_summary(metrics.arousal),
        "valence": classification_metrics_summary(metrics.valence),
        "quadrant": classification_metrics_summary(metrics.quadrant),
    }


def build_evaluation_summary(
    result: ParticipantIndependentEvaluationOutput,
    *,
    fold_index: int,
    checkpoint: Path,
) -> dict[str, object]:
    """Convert a detached test evaluation into a complete JSON report."""

    if not isinstance(result, ParticipantIndependentEvaluationOutput):
        raise TypeError(
            "result must be ParticipantIndependentEvaluationOutput."
        )
    if not isinstance(fold_index, int) or isinstance(fold_index, bool):
        raise TypeError("fold_index must be an integer.")
    if not isinstance(checkpoint, Path) or checkpoint.is_absolute():
        raise ValueError("checkpoint must be a project-relative Path.")
    return {
        "fold_index": fold_index,
        "checkpoint": checkpoint.as_posix(),
        "partition": result.partition.value,
        "batch_count": result.batch_count,
        "record_count": result.record_count,
        "participant_count": result.participant_count,
        "participant_ids": list(result.participant_ids),
        "modality_pattern_counts": {
            pattern.value: count
            for pattern, count in result.modality_pattern_counts.items()
        },
        "loss": asdict(result.loss_epoch.loss_averages),
        "overall": emotion_metrics_summary(result.overall_metrics),
        "participant_macro": asdict(result.participant_macro_metrics),
        "binary_decision_thresholds": (
            result.binary_decision_thresholds.to_metadata()
        ),
        "fusion_diagnostics": dict(result.fusion_diagnostics),
        "participants": [
            {
                "participant_id": item.participant_id,
                "record_count": item.record_count,
                "modality_pattern_counts": {
                    pattern.value: count
                    for pattern, count in item.modality_pattern_counts.items()
                },
                "metrics": emotion_metrics_summary(item.task_metrics),
            }
            for item in result.participant_metrics
        ],
        "modality_strata": [
            {
                "pattern": item.pattern.value,
                "record_count": item.record_count,
                "metrics": emotion_metrics_summary(item.task_metrics),
            }
            for item in result.modality_stratum_metrics
        ],
    }


def build_ablation_evaluation_summary(
    results: Mapping[str, ParticipantIndependentEvaluationOutput],
    *,
    fold_index: int,
    checkpoint: Path,
) -> dict[str, object]:
    """Build full/speech/physiology reports over identical both-valid rows."""

    expected_modes = ("full", "speech_only", "physiology_only")
    if tuple(results) != expected_modes:
        raise ValueError(
            "results must follow full, speech_only, physiology_only order."
        )
    sample_ids = tuple(
        results[mode].predictions.sample_ids for mode in expected_modes
    )
    if not sample_ids[0] or any(
        values != sample_ids[0] for values in sample_ids[1:]
    ):
        raise ValueError(
            "all ablation modes must evaluate identical ordered sample IDs."
        )
    return {
        "fold_index": fold_index,
        "checkpoint": checkpoint.as_posix(),
        "sample_scope": "originally_both_modalities_valid",
        "record_count": len(sample_ids[0]),
        "modes": {
            mode: build_evaluation_summary(
                results[mode],
                fold_index=fold_index,
                checkpoint=checkpoint,
            )
            for mode in expected_modes
        },
    }


__all__ = [
    "append_jsonl_artifact",
    "build_ablation_evaluation_summary",
    "build_environment_summary",
    "build_evaluation_summary",
    "build_split_summary",
    "classification_metrics_summary",
    "emotion_metrics_summary",
    "write_effective_config_snapshot",
    "write_json_artifact",
]
