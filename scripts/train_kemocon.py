"""Train, select, record, and test one dyad-independent K-EmoCon fold."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import math
import random
import sys
import traceback
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal, TextIO, cast

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_LOCAL_SOURCE = _PROJECT_ROOT / "src"
sys.path.insert(0, str(_LOCAL_SOURCE))

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm  # type: ignore[import-untyped]

from emotion_model.data import (
    AlignedMultimodalBatch,
    DatasetPartition,
    KEmoConPhysioAdapter,
    ParticipantSplit,
    PartitionedManifest,
    apply_modality_keep_masks,
    collate_aligned_multimodal_samples,
    partition_manifest_by_participant,
    read_manifest_json,
)
from emotion_model.evaluation import (
    BinaryDecisionThresholds,
    ParticipantEvaluationScope,
    ParticipantIndependentEvaluationOutput,
    evaluate_participant_independent,
)
from emotion_model.experiments import (
    ModalityAblationMode,
    append_jsonl_artifact,
    build_ablation_evaluation_summary,
    build_configured_kemocon_split,
    build_environment_summary,
    build_evaluation_summary,
    build_kemocon_class_weights,
    build_kemocon_dataset,
    build_kemocon_model,
    build_kemocon_objective,
    build_model_parameter_summary,
    build_split_summary,
    emotion_metrics_summary,
    fit_kemocon_train_normalizer,
    iter_both_modality_ablation_batches,
    load_kemocon_experiment_config,
    resolve_project_relative,
    write_effective_config_snapshot,
    write_json_artifact,
)
from emotion_model.multimodal import MultimodalEmotionClassifier
from emotion_model.training import (
    EmotionTaskClassWeights,
    MultimodalEpochOutput,
    MultimodalTrainingObjective,
    MultimodalTrainingState,
    advance_training_state,
    load_multimodal_checkpoint,
    run_multimodal_training_epoch,
    save_multimodal_checkpoint,
)

class _RunLogger:
    """Write concise timestamped messages to a file and safely above tqdm."""

    def __init__(self, path: Path, *, append: bool) -> None:
        self._stream: TextIO = path.open(
            "a" if append else "w",
            encoding="utf-8",
            newline="\n",
        )

    def emit(self, message: str) -> None:
        timestamp = datetime.now(UTC).isoformat(timespec="seconds")
        self._stream.write(f"{timestamp} | {message}\n")
        self._stream.flush()
        tqdm.write(message)

    def close(self) -> None:
        self._stream.close()

    def write_traceback(self) -> None:
        self._stream.write(traceback.format_exc())
        self._stream.write("\n")
        self._stream.flush()


def _relative_cli_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise argparse.ArgumentTypeError(
            "paths must be project-relative and cannot contain '..'."
        )
    return path


def _device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("training.device=cuda but CUDA is unavailable.")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    raise ValueError("training.device must be 'cuda' or 'cpu'.")


def _seed_worker(worker_id: int) -> None:
    """Seed Python and PyTorch from the DataLoader-assigned worker seed."""

    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def _loader(
    dataset: object,
    *,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    shuffle: bool,
    seed: int,
    participant_ids: Sequence[str] | None = None,
) -> DataLoader[AlignedMultimodalBatch]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    sampler: WeightedRandomSampler | None = None
    if participant_ids is not None:
        if len(participant_ids) == 0:
            raise ValueError("participant_ids must be non-empty when provided.")
        counts = Counter(participant_ids)
        weights = torch.tensor(
            [1.0 / counts[participant_id] for participant_id in participant_ids],
            dtype=torch.float64,
        )
        sampler_generator = torch.Generator(device="cpu")
        sampler_generator.manual_seed(seed + 1_000_000)
        sampler = WeightedRandomSampler(
            weights,
            num_samples=len(participant_ids),
            replacement=True,
            generator=sampler_generator,
        )
    return DataLoader(
        dataset,  # type: ignore[arg-type]
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_aligned_multimodal_samples,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        worker_init_fn=_seed_worker,
        generator=generator,
    )


def _progress(
    loader: DataLoader[AlignedMultimodalBatch],
    *,
    epoch: int,
    total_epochs: int,
    phase: str,
) -> Iterable[AlignedMultimodalBatch]:
    return cast(
        Iterable[AlignedMultimodalBatch],
        tqdm(
            loader,
            total=len(loader),
            desc=f"Epoch {epoch:02d}/{total_epochs:02d} {phase}",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
            mininterval=0.25,
        ),
    )


class _ModalityDropoutStats:
    """Mutable scalar counts for one training epoch."""

    def __init__(self) -> None:
        self.eligible_count = 0
        self.speech_dropped_count = 0
        self.physiology_dropped_count = 0

    @property
    def dropped_count(self) -> int:
        """Return legacy physiology-drop count."""

        return self.physiology_dropped_count


def _apply_training_symmetric_modality_dropout(
    batches: Iterable[AlignedMultimodalBatch],
    *,
    speech_probability: float,
    physiology_probability: float,
    stats: _ModalityDropoutStats,
) -> Iterable[AlignedMultimodalBatch]:
    """Drop at most one modality from both-valid rows in each training batch."""

    for batch in batches:
        eligible = batch.speech_available & batch.physiology_available
        eligible_count = int(eligible.sum().item())
        stats.eligible_count += eligible_count
        if (
            speech_probability == 0.0
            and physiology_probability == 0.0
        ) or eligible_count == 0:
            yield batch
            continue
        draws = torch.rand(len(batch.records), device="cpu")
        speech_dropped = eligible & (draws < speech_probability)
        physiology_dropped = eligible & (
            (draws >= speech_probability)
            & (
                draws
                < speech_probability + physiology_probability
            )
        )
        stats.speech_dropped_count += int(speech_dropped.sum().item())
        stats.physiology_dropped_count += int(
            physiology_dropped.sum().item()
        )
        yield apply_modality_keep_masks(
            batch,
            speech_keep_mask=~speech_dropped,
            physiology_keep_mask=~physiology_dropped,
        )


def _apply_training_physiology_dropout(
    batches: Iterable[AlignedMultimodalBatch],
    *,
    probability: float,
    stats: _ModalityDropoutStats,
) -> Iterable[AlignedMultimodalBatch]:
    yield from _apply_training_symmetric_modality_dropout(
        batches,
        speech_probability=0.0,
        physiology_probability=probability,
        stats=stats,
    )


def _epoch_payload(output: MultimodalEpochOutput) -> dict[str, object]:
    return {
        "batch_count": output.batch_count,
        "supervised_batch_count": output.supervised_batch_count,
        "empty_supervision_batch_count": output.empty_supervision_batch_count,
        "optimizer_step_count": output.optimizer_step_count,
        "active_target_count": output.active_target_count,
        "max_gradient_norm": output.max_gradient_norm,
        "loss": asdict(output.loss_averages),
    }


def _class_weight_payload(
    weights: object,
) -> dict[str, object]:
    arousal = weights.arousal.detach().cpu().tolist()  # type: ignore[attr-defined]
    valence = weights.valence.detach().cpu().tolist()  # type: ignore[attr-defined]
    return {"arousal": arousal, "valence": valence}


def _data_line(partitioned: PartitionedManifest) -> str:
    return (
        f"Data | train={len(partitioned.train_records)} "
        f"validation={len(partitioned.validation_records)} "
        f"test={len(partitioned.test_records)}"
    )


def _key_test_metrics(summary: Mapping[str, object]) -> tuple[float, float, float, float]:
    overall = summary["overall"]
    if not isinstance(overall, Mapping):
        raise RuntimeError("test summary overall section is invalid.")
    arousal = overall["arousal"]
    valence = overall["valence"]
    if not isinstance(arousal, Mapping) or not isinstance(valence, Mapping):
        raise RuntimeError("test summary task sections are invalid.")
    return (
        float(arousal["accuracy"]),
        float(arousal["macro_f1"]),
        float(valence["accuracy"]),
        float(valence["macro_f1"]),
    )


def _validation_selection_value(
    *,
    metric_name: str,
    validation_loss: float,
    arousal_macro_f1: float,
    valence_macro_f1: float,
    participant_arousal_macro_f1: float | None = None,
    participant_valence_macro_f1: float | None = None,
) -> float:
    if metric_name == "validation_loss":
        return validation_loss
    if metric_name == "mean_macro_f1":
        return (arousal_macro_f1 + valence_macro_f1) / 2.0
    if metric_name in {
        "participant_mean_macro_f1",
        "calibrated_participant_mean_macro_f1",
    }:
        if (
            participant_arousal_macro_f1 is None
            or participant_valence_macro_f1 is None
        ):
            raise ValueError(
                "participant macro F1 values are required for participant "
                "checkpoint selection."
            )
        return (
            participant_arousal_macro_f1
            + participant_valence_macro_f1
        ) / 2.0
    raise ValueError(f"unsupported checkpoint selection metric: {metric_name}")


def _selection_improved(
    *,
    metric_name: str,
    candidate: float,
    best: float | None,
    candidate_validation_loss: float,
    best_validation_loss: float | None,
) -> bool:
    if best is None:
        return True
    tolerance = 1e-12
    if metric_name == "validation_loss":
        return candidate < best - tolerance
    if candidate > best + tolerance:
        return True
    return (
        abs(candidate - best) <= tolerance
        and (
            best_validation_loss is None
            or candidate_validation_loss < best_validation_loss
        )
    )


def _training_summary_base(
    *,
    status: str,
    fold_index: int,
    started_utc: str,
    best_checkpoint: Path,
) -> dict[str, object]:
    return {
        "status": status,
        "fold_index": fold_index,
        "started_utc": started_utc,
        "best_checkpoint": best_checkpoint.as_posix(),
    }


def _evaluate_same_sample_ablation(
    *,
    model: MultimodalEmotionClassifier,
    objective: MultimodalTrainingObjective,
    test_loader: DataLoader[AlignedMultimodalBatch],
    split: ParticipantSplit,
    class_weights: EmotionTaskClassWeights,
    binary_thresholds: BinaryDecisionThresholds,
    fold_index: int,
    checkpoint_relative: Path,
) -> dict[str, object]:
    results: dict[str, ParticipantIndependentEvaluationOutput] = {}
    for mode in ModalityAblationMode:
        progressed = tqdm(
            test_loader,
            total=len(test_loader),
            desc=f"Fold {fold_index} ablation {mode.value}",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
            mininterval=0.25,
        )
        result = evaluate_participant_independent(
            model,
            objective,
            iter_both_modality_ablation_batches(progressed, mode),
            scope=ParticipantEvaluationScope(
                split,
                DatasetPartition.TEST,
                require_all_partition_participants=False,
            ),
            class_weights=class_weights,
            binary_thresholds=binary_thresholds,
        )
        results[mode.value] = result
    return build_ablation_evaluation_summary(
        results,
        fold_index=fold_index,
        checkpoint=checkpoint_relative,
    )


def _run(
    *,
    arguments: argparse.Namespace,
    fold_index: int,
    device: torch.device,
    fold_directory: Path,
    logger: _RunLogger,
    started_utc: str,
    started_clock: float,
    fold_relative: Path,
) -> None:
    config_path = resolve_project_relative(_PROJECT_ROOT, arguments.config)
    config = load_kemocon_experiment_config(config_path)
    manifest_path = resolve_project_relative(_PROJECT_ROOT, config.paths.manifest)
    data_root = resolve_project_relative(_PROJECT_ROOT, config.paths.data_root)
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{config.paths.manifest} is missing; run "
            "python scripts/prepare_kemocon.py first."
        )

    write_effective_config_snapshot(
        config_path,
        fold_directory / "run_config.yaml",
        fold_index=fold_index,
    )
    environment = build_environment_summary(device)
    environment["command"] = [Path(sys.executable).name, *sys.argv]
    write_json_artifact(
        fold_directory / "environment.json",
        environment,
    )

    manifest = read_manifest_json(manifest_path)
    split = build_configured_kemocon_split(
        manifest,
        config.split,
        fold_index=fold_index,
    )
    partitioned = partition_manifest_by_participant(manifest, split)
    split_summary = build_split_summary(
        partitioned,
        fold_index=fold_index,
        split_seed=config.split.seed,
    )
    split_summary["split_strategy"] = config.split.strategy
    if config.split.strategy == "fixed_ratio":
        split_summary["requested_record_fractions"] = {
            "train": config.split.train_fraction,
            "validation": config.split.validation_fraction,
            "test": config.split.test_fraction,
        }
    write_json_artifact(fold_directory / "split_summary.json", split_summary)
    logger.emit(
        f"Run | fold={fold_index} device={device} "
        f"batch={config.training.batch_size} workers={config.training.num_workers}"
    )
    logger.emit(_data_line(partitioned))

    logger.emit("Fitting training-only physiology normalization statistics...")
    normalizer = fit_kemocon_train_normalizer(
        partitioned.train_records,
        manifest.channel_specs,
        KEmoConPhysioAdapter(data_root),
    )
    write_json_artifact(
        fold_directory / "normalizer.json",
        normalizer.state_dict(),
    )
    train_dataset = build_kemocon_dataset(
        partitioned.train_records,
        manifest.channel_specs,
        data_root=data_root,
        config=config.dataset,
        normalizer=normalizer,
    )
    validation_dataset = build_kemocon_dataset(
        partitioned.validation_records,
        manifest.channel_specs,
        data_root=data_root,
        config=config.dataset,
        normalizer=normalizer,
    )
    train_loader = _loader(
        train_dataset,
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory and device.type == "cuda",
        shuffle=True,
        seed=config.training.seed + fold_index,
        participant_ids=(
            tuple(
                record.participant_id
                for record in partitioned.train_records
            )
            if config.training.participant_balanced_sampling
            else None
        ),
    )
    validation_loader = _loader(
        validation_dataset,
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory and device.type == "cuda",
        shuffle=False,
        seed=config.training.seed + 10_000 + fold_index,
    )

    logger.emit("Loading local WavLM and building multimodal model...")
    model = build_kemocon_model(
        config,
        manifest.channel_specs,
        project_root=_PROJECT_ROOT,
        device=device,
    )
    objective = build_kemocon_objective(config.loss)
    trainable_parameters = tuple(
        parameter for parameter in model.parameters() if parameter.requires_grad
    )
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler_mode: Literal["min", "max"] = (
        "min"
        if config.training.checkpoint_selection_metric == "validation_loss"
        else "max"
    )
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=scheduler_mode,
            factor=config.training.lr_scheduler_factor,
            patience=config.training.lr_scheduler_patience,
            min_lr=config.training.min_learning_rate,
        )
        if config.training.lr_scheduler_enabled
        else None
    )
    class_weights = build_kemocon_class_weights(
        partitioned.train_records,
        protocol=config.dataset.label_protocol,
        device=device,
        participant_balanced=(
            config.training.participant_balanced_sampling
        ),
        class_weight_power=config.loss.class_weight_power,
    )
    split_summary["class_weights"] = _class_weight_payload(class_weights)
    split_summary["class_weighting_policy"] = (
        "participant_balanced_inverse_frequency"
        if config.training.participant_balanced_sampling
        else "window_inverse_frequency"
    )
    split_summary["class_weight_power"] = config.loss.class_weight_power
    split_summary["trainable_parameter_count"] = sum(
        parameter.numel() for parameter in trainable_parameters
    )
    split_summary["total_parameter_count"] = sum(
        parameter.numel() for parameter in model.parameters()
    )
    split_summary["model_parameter_summary"] = build_model_parameter_summary(
        model
    )
    write_json_artifact(fold_directory / "split_summary.json", split_summary)

    state = MultimodalTrainingState()
    best_epoch: int | None = None
    best_selection_value: float | None = None
    best_checkpoint_validation_loss: float | None = None
    best_binary_thresholds: BinaryDecisionThresholds | None = None
    if arguments.resume is not None:
        loaded = load_multimodal_checkpoint(
            resolve_project_relative(_PROJECT_ROOT, arguments.resume),
            model=model,
            optimizer=optimizer,
            objective=objective,
        )
        state = loaded.training_state
        metadata_best_epoch = loaded.extra_metadata.get("best_epoch")
        if isinstance(metadata_best_epoch, int) and not isinstance(
            metadata_best_epoch,
            bool,
        ):
            best_epoch = metadata_best_epoch
        metadata_selection_metric = loaded.extra_metadata.get(
            "checkpoint_selection_metric"
        )
        if (
            metadata_selection_metric is not None
            and metadata_selection_metric
            != config.training.checkpoint_selection_metric
        ):
            raise ValueError(
                "resume checkpoint selection metric does not match the "
                "current configuration."
            )
        metadata_class_weight_power = loaded.extra_metadata.get(
            "class_weight_power"
        )
        if (
            metadata_class_weight_power is not None
            and (
                isinstance(metadata_class_weight_power, bool)
                or not isinstance(metadata_class_weight_power, (int, float))
                or not math.isclose(
                    float(metadata_class_weight_power),
                    config.loss.class_weight_power,
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
            )
        ):
            raise ValueError(
                "resume checkpoint class_weight_power does not match the "
                "current configuration."
            )
        metadata_best_selection = loaded.extra_metadata.get(
            "best_selection_value"
        )
        if (
            isinstance(metadata_best_selection, (int, float))
            and not isinstance(metadata_best_selection, bool)
            and math.isfinite(float(metadata_best_selection))
        ):
            best_selection_value = float(metadata_best_selection)
        metadata_best_validation = loaded.extra_metadata.get(
            "best_checkpoint_validation_loss"
        )
        if (
            isinstance(metadata_best_validation, (int, float))
            and not isinstance(metadata_best_validation, bool)
            and math.isfinite(float(metadata_best_validation))
        ):
            best_checkpoint_validation_loss = float(metadata_best_validation)
        metadata_thresholds = loaded.extra_metadata.get(
            "binary_decision_thresholds"
        )
        if metadata_thresholds is not None:
            best_binary_thresholds = BinaryDecisionThresholds.from_metadata(
                metadata_thresholds
            )
        if (
            config.training.threshold_calibration_enabled
            and best_binary_thresholds is None
        ):
            raise ValueError(
                "resume checkpoint lacks calibrated binary decision thresholds."
            )
        if (
            best_selection_value is None
            and config.training.checkpoint_selection_metric == "validation_loss"
            and state.best_validation_loss is not None
        ):
            best_selection_value = state.best_validation_loss
            best_checkpoint_validation_loss = state.best_validation_loss
        if scheduler is not None and best_selection_value is not None:
            scheduler.step(best_selection_value)
        logger.emit(
            f"Resume | checkpoint={arguments.resume.as_posix()} "
            f"completed_epochs={state.completed_epochs}"
        )

    history_path = fold_directory / "history.jsonl"
    if arguments.resume is None:
        history_path.write_text("", encoding="utf-8")
    epochs_without_improvement = (
        max(0, state.completed_epochs - best_epoch)
        if best_epoch is not None
        else 0
    )
    stop_reason = "maximum_epochs"
    logger.emit(
        f"Training | epochs={config.training.epochs} "
        f"selection={config.training.checkpoint_selection_metric} "
        f"early_stopping_patience={config.training.early_stopping_patience} "
        f"speech_dropout={config.training.speech_modality_dropout:.2f} "
        f"physiology_dropout="
        f"{config.training.physiology_modality_dropout:.2f} "
        f"class_weight_power={config.loss.class_weight_power:.2f} "
        f"threshold_calibration="
        f"{config.training.threshold_calibration_enabled} "
        f"participant_balanced_sampling="
        f"{config.training.participant_balanced_sampling}"
    )

    for epoch_index in range(state.completed_epochs, config.training.epochs):
        epoch_number = epoch_index + 1
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        epoch_clock = perf_counter()
        train_clock = perf_counter()
        modality_dropout_stats = _ModalityDropoutStats()
        training_epoch = run_multimodal_training_epoch(
            model,
            objective,
            _apply_training_symmetric_modality_dropout(
                _progress(
                    train_loader,
                    epoch=epoch_number,
                    total_epochs=config.training.epochs,
                    phase="train",
                ),
                speech_probability=(
                    config.training.speech_modality_dropout
                ),
                physiology_probability=(
                    config.training.physiology_modality_dropout
                ),
                stats=modality_dropout_stats,
            ),
            optimizer,
            class_weights=class_weights,
            max_gradient_norm=config.training.max_gradient_norm,
        )
        training_seconds = perf_counter() - train_clock
        validation_clock = perf_counter()
        validation_result = evaluate_participant_independent(
            model,
            objective,
            _progress(
                validation_loader,
                epoch=epoch_number,
                total_epochs=config.training.epochs,
                phase="validation",
            ),
            scope=ParticipantEvaluationScope(
                split,
                DatasetPartition.VALIDATION,
            ),
            class_weights=class_weights,
            calibrate_thresholds=(
                config.training.threshold_calibration_enabled
            ),
        )
        validation_epoch = validation_result.loss_epoch
        validation_seconds = perf_counter() - validation_clock
        state = advance_training_state(
            state,
            training_epoch,
            validation_epoch,
        )
        current_validation = validation_epoch.loss_averages.total_loss
        arousal_validation_f1 = (
            validation_result.overall_metrics.arousal.macro_f1
        )
        valence_validation_f1 = (
            validation_result.overall_metrics.valence.macro_f1
        )
        participant_arousal_validation_f1 = (
            validation_result.participant_macro_metrics.arousal.mean_macro_f1
        )
        participant_valence_validation_f1 = (
            validation_result.participant_macro_metrics.valence.mean_macro_f1
        )
        selection_value = _validation_selection_value(
            metric_name=config.training.checkpoint_selection_metric,
            validation_loss=current_validation,
            arousal_macro_f1=arousal_validation_f1,
            valence_macro_f1=valence_validation_f1,
            participant_arousal_macro_f1=(
                participant_arousal_validation_f1
            ),
            participant_valence_macro_f1=(
                participant_valence_validation_f1
            ),
        )
        improved = _selection_improved(
            metric_name=config.training.checkpoint_selection_metric,
            candidate=selection_value,
            best=best_selection_value,
            candidate_validation_loss=current_validation,
            best_validation_loss=best_checkpoint_validation_loss,
        )
        if improved:
            best_epoch = epoch_number
            best_selection_value = selection_value
            best_checkpoint_validation_loss = current_validation
            best_binary_thresholds = (
                validation_result.binary_decision_thresholds
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        learning_rates_before_scheduler = [
            float(group["lr"]) for group in optimizer.param_groups
        ]
        if scheduler is not None:
            scheduler.step(selection_value)
        learning_rates = [
            float(group["lr"]) for group in optimizer.param_groups
        ]

        peak_allocated_gib = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )
        peak_reserved_gib = (
            torch.cuda.max_memory_reserved(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )
        metadata = {
            "dataset": "K-EmoCon",
            "fold_index": fold_index,
            "best_epoch": best_epoch,
            "config": "run_config.yaml",
            "manifest": config.paths.manifest.as_posix(),
            "annotation_perspective": config.dataset.annotation_perspective,
            "label_protocol": config.dataset.label_protocol.value,
            "checkpoint_selection_metric": (
                config.training.checkpoint_selection_metric
            ),
            "class_weight_power": config.loss.class_weight_power,
            "binary_decision_thresholds": (
                validation_result.binary_decision_thresholds.to_metadata()
            ),
            "best_selection_value": best_selection_value,
            "best_checkpoint_validation_loss": (
                best_checkpoint_validation_loss
            ),
            "validation_arousal_macro_f1": arousal_validation_f1,
            "validation_valence_macro_f1": valence_validation_f1,
            "validation_participant_arousal_macro_f1": (
                participant_arousal_validation_f1
            ),
            "validation_participant_valence_macro_f1": (
                participant_valence_validation_f1
            ),
            "lr_scheduler_enabled": config.training.lr_scheduler_enabled,
        }
        if improved:
            save_multimodal_checkpoint(
                fold_directory / "best.pt",
                model=model,
                optimizer=optimizer,
                objective=objective,
                training_state=state,
                extra_metadata=metadata,
            )

        epoch_seconds = perf_counter() - epoch_clock
        history_record = {
            "epoch": epoch_number,
            "completed_utc": datetime.now(UTC).isoformat(),
            "training": _epoch_payload(training_epoch),
            "validation": _epoch_payload(validation_epoch),
            "validation_metrics": emotion_metrics_summary(
                validation_result.overall_metrics
            ),
            "validation_participant_macro": asdict(
                validation_result.participant_macro_metrics
            ),
            "validation_fusion_diagnostics": dict(
                validation_result.fusion_diagnostics
            ),
            "binary_decision_thresholds": (
                validation_result.binary_decision_thresholds.to_metadata()
            ),
            "checkpoint_selection_metric": (
                config.training.checkpoint_selection_metric
            ),
            "selection_value": selection_value,
            "best_selection_value": best_selection_value,
            "minimum_validation_loss": state.best_validation_loss,
            "best_checkpoint_validation_loss": (
                best_checkpoint_validation_loss
            ),
            "learning_rates_before_scheduler": (
                learning_rates_before_scheduler
            ),
            "learning_rates": learning_rates,
            "speech_modality_dropout": {
                "configured_probability": (
                    config.training.speech_modality_dropout
                ),
                "eligible_count": modality_dropout_stats.eligible_count,
                "dropped_count": (
                    modality_dropout_stats.speech_dropped_count
                ),
                "actual_rate": (
                    modality_dropout_stats.speech_dropped_count
                    / modality_dropout_stats.eligible_count
                    if modality_dropout_stats.eligible_count > 0
                    else 0.0
                ),
            },
            "physiology_modality_dropout": {
                "configured_probability": (
                    config.training.physiology_modality_dropout
                ),
                "eligible_count": modality_dropout_stats.eligible_count,
                "dropped_count": modality_dropout_stats.dropped_count,
                "actual_rate": (
                    modality_dropout_stats.dropped_count
                    / modality_dropout_stats.eligible_count
                    if modality_dropout_stats.eligible_count > 0
                    else 0.0
                ),
            },
            "best_epoch": best_epoch,
            "improved": improved,
            "epochs_without_improvement": epochs_without_improvement,
            "timing_seconds": {
                "training": training_seconds,
                "validation": validation_seconds,
                "epoch": epoch_seconds,
            },
            "cuda_peak_allocated_gib": peak_allocated_gib,
            "cuda_peak_reserved_gib": peak_reserved_gib,
            "global_optimizer_steps": state.global_optimizer_steps,
        }
        append_jsonl_artifact(history_path, history_record)
        marker = "*" if improved else "-"
        logger.emit(
            f"Epoch {epoch_number:02d}/{config.training.epochs:02d} {marker} | "
            f"train={training_epoch.loss_averages.total_loss:.4f} "
            f"val={current_validation:.4f} "
            f"ar_f1={arousal_validation_f1:.4f} "
            f"va_f1={valence_validation_f1:.4f} "
            f"p_ar_f1={participant_arousal_validation_f1:.4f} "
            f"p_va_f1={participant_valence_validation_f1:.4f} "
            f"thresholds=[ar "
            f"{validation_result.binary_decision_thresholds.arousal_high:.2f}, "
            f"va "
            f"{validation_result.binary_decision_thresholds.valence_high:.2f}] "
            f"select={selection_value:.4f} "
            f"best={best_selection_value:.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e} "
            f"time={epoch_seconds:.1f}s "
            f"vram={peak_allocated_gib:.2f}GiB"
        )
        gate_diagnostics = validation_result.fusion_diagnostics
        if "arousal_speech_weight_both" in gate_diagnostics:
            logger.emit(
                "Fusion | "
                f"arousal=[speech "
                f"{gate_diagnostics['arousal_speech_weight_both']:.3f}, "
                f"physiology "
                f"{gate_diagnostics['arousal_physiology_weight_both']:.3f}] "
                f"valence=[speech "
                f"{gate_diagnostics['valence_speech_weight_both']:.3f}, "
                f"physiology "
                f"{gate_diagnostics['valence_physiology_weight_both']:.3f}] "
                f"predicted_low=[arousal "
                f"{gate_diagnostics['arousal_predicted_low_fraction']:.3f}, "
                f"valence "
                f"{gate_diagnostics['valence_predicted_low_fraction']:.3f}]"
            )
        if epochs_without_improvement >= config.training.early_stopping_patience:
            stop_reason = "early_stopping"
            logger.emit(
                f"Early stopping | no selection improvement for "
                f"{epochs_without_improvement} epochs"
            )
            break

    best_path = fold_directory / "best.pt"
    if not best_path.is_file():
        raise RuntimeError("training completed without producing best.pt.")
    training_finished_utc = datetime.now(UTC).isoformat()
    training_duration = perf_counter() - started_clock
    training_summary = {
        **_training_summary_base(
            status="training_complete",
            fold_index=fold_index,
            started_utc=started_utc,
            best_checkpoint=fold_relative / "best.pt",
        ),
        "training_finished_utc": training_finished_utc,
        "training_duration_seconds": training_duration,
        "stop_reason": stop_reason,
        "completed_epochs": state.completed_epochs,
        "global_optimizer_steps": state.global_optimizer_steps,
        "best_epoch": best_epoch,
        "checkpoint_selection_metric": (
            config.training.checkpoint_selection_metric
        ),
        "best_selection_value": best_selection_value,
        "best_checkpoint_validation_loss": best_checkpoint_validation_loss,
        "minimum_validation_loss": state.best_validation_loss,
        "class_weight_power": config.loss.class_weight_power,
        "threshold_calibration_enabled": (
            config.training.threshold_calibration_enabled
        ),
        "binary_decision_thresholds": (
            best_binary_thresholds.to_metadata()
            if best_binary_thresholds is not None
            else BinaryDecisionThresholds().to_metadata()
        ),
        "lr_scheduler": {
            "enabled": config.training.lr_scheduler_enabled,
            "factor": config.training.lr_scheduler_factor,
            "patience": config.training.lr_scheduler_patience,
            "min_learning_rate": config.training.min_learning_rate,
        },
        "physiology_modality_dropout": (
            config.training.physiology_modality_dropout
        ),
        "speech_modality_dropout": (
            config.training.speech_modality_dropout
        ),
        "participant_balanced_sampling": (
            config.training.participant_balanced_sampling
        ),
        "history": (
            config.paths.output_dir / f"fold_{fold_index}" / "history.jsonl"
        ).as_posix(),
    }
    write_json_artifact(
        fold_directory / "training_summary.json",
        training_summary,
    )

    del train_loader, validation_loader, train_dataset, validation_dataset
    logger.emit(f"Testing best checkpoint from epoch {best_epoch}...")
    loaded_best = load_multimodal_checkpoint(
        best_path,
        model=model,
        optimizer=optimizer,
        objective=objective,
        restore_rng_state=False,
    )
    loaded_threshold_metadata = loaded_best.extra_metadata.get(
        "binary_decision_thresholds"
    )
    if loaded_threshold_metadata is None:
        if config.training.threshold_calibration_enabled:
            raise ValueError(
                "best checkpoint lacks calibrated binary decision thresholds."
            )
        best_binary_thresholds = BinaryDecisionThresholds()
    else:
        best_binary_thresholds = BinaryDecisionThresholds.from_metadata(
            loaded_threshold_metadata
        )
    test_dataset = build_kemocon_dataset(
        partitioned.test_records,
        manifest.channel_specs,
        data_root=data_root,
        config=config.dataset,
        normalizer=normalizer,
    )
    test_loader = _loader(
        test_dataset,
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory and device.type == "cuda",
        shuffle=False,
        seed=config.training.seed + 20_000 + fold_index,
    )
    test_result = evaluate_participant_independent(
        model,
        objective,
        tqdm(
            test_loader,
            total=len(test_loader),
            desc=f"Fold {fold_index} test",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
            mininterval=0.25,
        ),
        scope=ParticipantEvaluationScope(split, DatasetPartition.TEST),
        class_weights=class_weights,
        binary_thresholds=best_binary_thresholds,
    )
    checkpoint_relative = (
        config.paths.output_dir / f"fold_{fold_index}" / "best.pt"
    )
    test_summary = build_evaluation_summary(
        test_result,
        fold_index=fold_index,
        checkpoint=checkpoint_relative,
    )
    write_json_artifact(
        fold_directory / "test_metrics.json",
        test_summary,
    )
    arousal_accuracy, arousal_f1, valence_accuracy, valence_f1 = (
        _key_test_metrics(test_summary)
    )
    logger.emit(
        f"Test | arousal acc={arousal_accuracy:.4f} f1={arousal_f1:.4f} | "
        f"valence acc={valence_accuracy:.4f} f1={valence_f1:.4f}"
    )
    logger.emit(
        "Decision thresholds | "
        f"arousal_high={best_binary_thresholds.arousal_high:.2f} "
        f"valence_high={best_binary_thresholds.valence_high:.2f}"
    )
    completion: dict[str, object] = {
        "status": "complete",
        "finished_utc": datetime.now(UTC).isoformat(),
        "total_duration_seconds": perf_counter() - started_clock,
        "test_metrics": checkpoint_relative.with_name(
            "test_metrics.json"
        ).as_posix(),
        "test_key_metrics": {
            "arousal_accuracy": arousal_accuracy,
            "arousal_macro_f1": arousal_f1,
            "valence_accuracy": valence_accuracy,
            "valence_macro_f1": valence_f1,
        },
        "test_ablation_enabled": config.training.evaluate_ablation,
        "binary_decision_thresholds": best_binary_thresholds.to_metadata(),
    }
    if config.training.evaluate_ablation:
        logger.emit("Running controlled same-window modality ablations...")
        ablation_summary = _evaluate_same_sample_ablation(
            model=model,
            objective=objective,
            test_loader=test_loader,
            split=split,
            class_weights=class_weights,
            binary_thresholds=best_binary_thresholds,
            fold_index=fold_index,
            checkpoint_relative=checkpoint_relative,
        )
        write_json_artifact(
            fold_directory / "test_ablation_metrics.json",
            ablation_summary,
        )
        ablation_modes = ablation_summary["modes"]
        if not isinstance(ablation_modes, Mapping):
            raise RuntimeError("ablation summary modes section is invalid.")
        ablation_key_metrics: dict[str, object] = {}
        for mode in ModalityAblationMode:
            mode_summary = ablation_modes[mode.value]
            if not isinstance(mode_summary, Mapping):
                raise RuntimeError(
                    f"ablation summary for {mode.value} is invalid."
                )
            _, mode_arousal_f1, _, mode_valence_f1 = _key_test_metrics(
                mode_summary
            )
            ablation_key_metrics[mode.value] = {
                "arousal_macro_f1": mode_arousal_f1,
                "valence_macro_f1": mode_valence_f1,
            }
            logger.emit(
                f"Ablation {mode.value} | "
                f"arousal f1={mode_arousal_f1:.4f} "
                f"valence f1={mode_valence_f1:.4f}"
            )
        completion.update(
            {
                "test_ablation_metrics": checkpoint_relative.with_name(
                    "test_ablation_metrics.json"
                ).as_posix(),
                "test_ablation_key_metrics": ablation_key_metrics,
            }
        )
    else:
        logger.emit("Ablation evaluation disabled by configuration.")
    training_summary.update(completion)
    write_json_artifact(
        fold_directory / "training_summary.json",
        training_summary,
    )
    logger.emit(f"Complete | artifacts={fold_directory.relative_to(_PROJECT_ROOT)}")


def main() -> None:
    """Run training with progress, structured records, selection, and testing."""

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=_relative_cli_path,
        default=Path("configs/kemocon_v2.yaml"),
    )
    parser.add_argument("--fold", type=int)
    parser.add_argument("--resume", type=_relative_cli_path)
    arguments = parser.parse_args()
    config = load_kemocon_experiment_config(
        resolve_project_relative(_PROJECT_ROOT, arguments.config)
    )
    fold_index = (
        config.split.fold_index if arguments.fold is None else arguments.fold
    )
    if not 0 <= fold_index < config.split.run_count:
        raise ValueError("fold index lies outside configured runs.")

    torch.manual_seed(config.training.seed)
    random.seed(config.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.training.seed)
    device = _device(config.training.device)
    fold_relative = config.paths.output_dir / f"fold_{fold_index}"
    fold_directory = resolve_project_relative(_PROJECT_ROOT, fold_relative)
    fold_directory.mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(UTC).isoformat()
    started_clock = perf_counter()
    logger = _RunLogger(
        fold_directory / "train.log",
        append=arguments.resume is not None,
    )
    write_json_artifact(
        fold_directory / "training_summary.json",
        _training_summary_base(
            status="running",
            fold_index=fold_index,
            started_utc=started_utc,
            best_checkpoint=fold_relative / "best.pt",
        ),
    )
    try:
        _run(
            arguments=arguments,
            fold_index=fold_index,
            device=device,
            fold_directory=fold_directory,
            logger=logger,
            started_utc=started_utc,
            started_clock=started_clock,
            fold_relative=fold_relative,
        )
    except Exception as error:
        logger.emit(f"Failed | {type(error).__name__}: {error}")
        logger.write_traceback()
        write_json_artifact(
            fold_directory / "training_summary.json",
            {
                **_training_summary_base(
                    status="failed",
                    fold_index=fold_index,
                    started_utc=started_utc,
                    best_checkpoint=fold_relative / "best.pt",
                ),
                "failed_utc": datetime.now(UTC).isoformat(),
                "duration_seconds": perf_counter() - started_clock,
                "error_type": type(error).__name__,
                "error_message": str(error),
            },
        )
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    main()
