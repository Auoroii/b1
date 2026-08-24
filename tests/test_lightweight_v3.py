"""Runtime contracts for the lightweight noise-conditioned V3 model."""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn
from transformers import WavLMConfig, WavLMModel

from emotion_model.data import (
    DatasetPartition,
    ParticipantSplit,
    PhysioSubBatch,
    kemocon_channel_specs,
)
from emotion_model.evaluation import (
    ParticipantEvaluationScope,
    evaluate_participant_independent,
)
from emotion_model.experiments import (
    KEmoConLightweightModelConfig,
    build_kemocon_objective,
    build_kemocon_model,
    build_model_parameter_summary,
    load_kemocon_experiment_config,
)
from emotion_model.multimodal import (
    FixedAvailabilityMultimodalFusion,
    TaskAdaptiveMultimodalFusion,
)
from emotion_model.physiology import LightweightPhysioEmotionClassifier
from emotion_model.speech import (
    LightweightNoiseConditionedSpeechClassifier,
    WavLMEncoder,
    WavLMEncoderOutput,
)
from emotion_model.training import (
    MultimodalCheckpointError,
    MultimodalTrainingState,
    load_multimodal_checkpoint,
    save_multimodal_checkpoint,
    train_multimodal_batch,
    validate_multimodal_batch,
)
from tests.test_multimodal_routing import _batch
from tests.test_reliability_aware_fusion import (
    _replace_inputs_with_leaves,
    _scheduled,
)


@pytest.fixture
def workspace_tmp_path() -> Iterator[Path]:
    """Provide a workspace-local writable directory."""

    path = Path("tmp") / f"lightweight-v3-{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _tiny_wavlm(*, hidden_size: int = 24) -> WavLMModel:
    return WavLMModel(
        WavLMConfig(
            hidden_size=hidden_size,
            num_hidden_layers=12,
            num_attention_heads=4,
            intermediate_size=48,
            conv_dim=(8, 8, 8),
            conv_stride=(5, 2, 2),
            conv_kernel=(10, 3, 3),
            num_conv_pos_embedding_groups=4,
        )
    )


def test_speech_uses_one_frozen_forward_fixed_layers_and_identity_film() -> None:
    """Select exact H9--H12 and H1--H2 means without trainable layer weights."""

    encoder = WavLMEncoder(
        _tiny_wavlm(),
        freeze_wavlm=True,
        expected_num_hidden_layers=12,
    )
    classifier = LightweightNoiseConditionedSpeechClassifier(
        encoder,
        speech_embedding_dim=16,
        noise_embedding_dim=4,
        film_scale=0.1,
        dropout=0.0,
    )
    classifier.eval()
    mask = torch.tensor([[True, True, False], [True, False, False]])
    layers = []
    for index in range(12):
        layer = torch.full((2, 3, 24), float(index + 1))
        layer[~mask] = float("nan") if index % 2 == 0 else float("inf")
        layers.append(layer)
    mocked_output = WavLMEncoderOutput(tuple(layers), mask)
    waveform = torch.ones(2, 64)
    waveform_mask = torch.ones_like(waveform, dtype=torch.bool)
    optimizer = torch.optim.SGD(classifier.parameters(), lr=0.01)
    with patch.object(encoder, "forward", return_value=mocked_output) as forward:
        output = classifier(waveform, waveform_mask, sample_rate=16000)

    forward.assert_called_once()
    assert torch.equal(
        output.emotion_sequence[mask],
        torch.full_like(output.emotion_sequence[mask], 10.5),
    )
    assert torch.equal(
        output.noise_sequence[mask],
        torch.full_like(output.noise_sequence[mask], 1.5),
    )
    assert torch.equal(
        output.emotion_sequence[~mask],
        torch.zeros_like(output.emotion_sequence[~mask]),
    )
    assert torch.equal(
        output.noise_sequence[~mask],
        torch.zeros_like(output.noise_sequence[~mask]),
    )
    assert torch.equal(
        output.emotion_layer_weights[0],
        torch.tensor([0.0] * 8 + [0.25] * 4),
    )
    assert torch.equal(
        output.noise_layer_weights[0],
        torch.tensor([0.5, 0.5] + [0.0] * 10),
    )
    assert not any(
        "layer_weight" in name for name, _ in classifier.named_parameters()
    )
    assert not any(
        parameter.requires_grad for parameter in encoder.model.parameters()
    )
    assert torch.equal(
        output.speech_embedding,
        output.base_speech_embedding,
    )
    assert torch.equal(output.gamma_bounded, torch.zeros_like(output.gamma_bounded))
    assert torch.equal(output.beta_bounded, torch.zeros_like(output.beta_bounded))
    assert torch.equal(classifier.film.weight, torch.zeros_like(classifier.film.weight))
    assert torch.equal(classifier.film.bias, torch.zeros_like(classifier.film.bias))
    assert bool(torch.isfinite(output.speech_embedding).all())

    output.speech_embedding.square().sum().backward()
    assert classifier.film.weight.grad is not None
    assert bool(torch.count_nonzero(classifier.film.weight.grad))
    assert all(parameter.grad is None for parameter in encoder.model.parameters())
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    with patch.object(encoder, "forward", return_value=mocked_output):
        updated = classifier(waveform, waveform_mask, sample_rate=16000)
    updated.speech_embedding.square().sum().backward()
    noise_linear = classifier.noise_projection[1]
    assert isinstance(noise_linear, nn.Linear)
    assert noise_linear.weight.grad is not None
    assert bool(torch.count_nonzero(noise_linear.weight.grad))


def test_speech_film_terms_are_bounded_after_nonzero_update() -> None:
    """Bound gamma and beta by film_scale for arbitrary raw FiLM outputs."""

    encoder = WavLMEncoder(_tiny_wavlm(), freeze_wavlm=True)
    classifier = LightweightNoiseConditionedSpeechClassifier(
        encoder,
        speech_embedding_dim=8,
        noise_embedding_dim=4,
        film_scale=0.1,
        dropout=0.0,
    )
    classifier.eval()
    nn.init.constant_(classifier.film.weight, 100.0)
    nn.init.constant_(classifier.film.bias, -100.0)
    mask = torch.ones(1, 2, dtype=torch.bool)
    hidden = tuple(torch.ones(1, 2, 24) for _ in range(12))
    with patch.object(
        encoder,
        "forward",
        return_value=WavLMEncoderOutput(hidden, mask),
    ):
        output = classifier(
            torch.ones(1, 64),
            torch.ones(1, 64, dtype=torch.bool),
        )
    assert bool((output.gamma_bounded.abs() <= 0.1).all())
    assert bool((output.beta_bounded.abs() <= 0.1).all())


def test_physiology_stems_are_independent_mask_safe_and_trainable() -> None:
    """Keep gaps/missing channels zero without forbidden sequence modules."""

    classifier = LightweightPhysioEmotionClassifier(
        kemocon_channel_specs(),
        (8, 16),
        64,
        dropout=0.0,
        stem_dropout=0.0,
    )
    classifier.eval()
    values = torch.randn(2, 9, 3)
    valid = torch.ones_like(values, dtype=torch.bool)
    valid[0, 3:5, 1] = False
    valid[0, :, 2] = False
    valid[1, :, :] = False
    values[~valid] = float("nan")
    values[0, 4, 1] = float("inf")
    time_mask = valid.any(dim=2)
    channel_mask = valid.any(dim=1)
    output = classifier(
        values,
        valid,
        channel_names=tuple(spec.name for spec in kemocon_channel_specs()),
        physio_time_mask=time_mask,
        physio_channel_mask=channel_mask,
    )

    pointers = [
        stem.conv1.weight.data_ptr() for stem in classifier.channel_stems
    ]
    assert len(set(pointers)) == 3
    forbidden = (
        nn.BatchNorm1d,
        nn.GRU,
        nn.LSTM,
        nn.MultiheadAttention,
    )
    assert not any(isinstance(module, forbidden) for module in classifier.modules())
    assert all(
        stem.conv1.dilation == (1,) and stem.conv2.dilation == (1,)
        for stem in classifier.channel_stems
    )
    expanded_valid = valid.unsqueeze(-1).expand_as(output.channel_features)
    assert torch.equal(
        output.channel_features[~expanded_valid],
        torch.zeros_like(output.channel_features[~expanded_valid]),
    )
    assert torch.equal(
        output.channel_statistics[0, 2],
        torch.zeros_like(output.channel_statistics[0, 2]),
    )
    assert torch.equal(
        output.physio_embedding[1],
        torch.zeros_like(output.physio_embedding[1]),
    )
    assert torch.equal(output.sample_valid, torch.tensor([True, False]))
    assert bool(torch.isfinite(output.physio_embedding).all())

    output.physio_embedding[0].square().sum().backward()
    assert any(
        parameter.grad is not None and bool(torch.count_nonzero(parameter.grad))
        for stem in classifier.channel_stems
        for parameter in stem.parameters()
    )


def test_fixed_fusion_covers_all_availability_patterns_and_gradients() -> None:
    """Use exact fixed weights, zero sentinels, and no correction network."""

    scheduled, leaves = _replace_inputs_with_leaves(_scheduled())
    fusion = FixedAvailabilityMultimodalFusion(3, 4, 5, dropout=0.0)
    fusion.eval()
    output = fusion(scheduled)
    assert output.fusion_policy == "fixed_availability_average"
    assert torch.equal(
        output.modality_weights,
        torch.tensor(
            [
                [0.5, 0.5],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 0.0],
            ]
        ),
    )
    expected = (
        output.modality_weights[:, :1] * output.projected_speech_embedding
        + output.modality_weights[:, 1:] * output.projected_physiology_embedding
    )
    assert torch.allclose(output.fused_embedding, expected)
    assert torch.equal(
        output.learned_logit_corrections,
        torch.zeros_like(output.learned_logit_corrections),
    )
    assert torch.equal(
        output.fused_embedding[3],
        torch.zeros_like(output.fused_embedding[3]),
    )
    assert not any(
        "correction" in name or "reliability" in name
        for name, _ in fusion.named_parameters()
    )
    output.fused_embedding[0].square().sum().backward()
    assert leaves["speech_embedding"].grad is not None
    assert leaves["physiology_embedding"].grad is not None
    assert bool(torch.count_nonzero(leaves["speech_embedding"].grad))
    assert bool(torch.count_nonzero(leaves["physiology_embedding"].grad))


def test_task_adaptive_fusion_uses_independent_bounded_task_weights() -> None:
    """Learn separate task gates while preserving exact missing-modality rules."""

    scheduled, _ = _replace_inputs_with_leaves(_scheduled())
    fusion = TaskAdaptiveMultimodalFusion(
        3,
        4,
        5,
        gate_hidden_dim=4,
        dropout=0.0,
        max_logit_correction=1.5,
    )
    with torch.no_grad():
        arousal_final = fusion.arousal_gate[-1]
        valence_final = fusion.valence_gate[-1]
        assert isinstance(arousal_final, nn.Linear)
        assert isinstance(valence_final, nn.Linear)
        arousal_final.bias.copy_(torch.tensor([2.0, -2.0]))
        valence_final.bias.copy_(torch.tensor([-2.0, 2.0]))
    fusion.eval()
    output = fusion(scheduled)

    assert output.arousal_modality_weights is not None
    assert output.valence_modality_weights is not None
    assert output.arousal_fused_embedding is not None
    assert output.valence_fused_embedding is not None
    assert output.arousal_logit_corrections is not None
    assert output.valence_logit_corrections is not None
    assert output.arousal_modality_weights[0, 0] > 0.9
    assert output.valence_modality_weights[0, 1] > 0.9
    assert torch.equal(
        output.arousal_modality_weights[1:],
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
    )
    assert torch.equal(
        output.valence_modality_weights[1:],
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
    )
    assert bool(
        (output.arousal_logit_corrections.abs() <= 1.5).all()
    )
    assert bool(
        (output.valence_logit_corrections.abs() <= 1.5).all()
    )


def test_v3_config_builds_lightweight_model_and_respects_budget(
    workspace_tmp_path: Path,
) -> None:
    """Build V3 from a local tiny WavLM and count explicit module boundaries."""

    model_directory = workspace_tmp_path / "tiny-wavlm"
    _tiny_wavlm().save_pretrained(model_directory)
    config = load_kemocon_experiment_config(
        Path("configs/kemocon_v3_lightweight.yaml")
    )
    assert isinstance(config.model, KEmoConLightweightModelConfig)
    assert config.model.variant == "lightweight_task_adaptive"
    assert config.paths.output_dir == Path(
        "runs/kemocon_v3_3_threshold_calibrated_701515_seed2026"
    )
    assert config.split.strategy == "fixed_ratio"
    assert config.split.num_folds is None
    assert config.split.run_count == 1
    assert config.split.train_fraction == pytest.approx(0.70)
    assert config.split.validation_fraction == pytest.approx(0.15)
    assert config.split.test_fraction == pytest.approx(0.15)
    assert config.split.seed == 2026
    assert config.training.batch_size == 64
    assert config.training.speech_modality_dropout == pytest.approx(0.1)
    assert config.training.physiology_modality_dropout == pytest.approx(0.1)
    assert config.training.participant_balanced_sampling
    assert config.training.checkpoint_selection_metric == (
        "calibrated_participant_mean_macro_f1"
    )
    assert config.training.threshold_calibration_enabled
    assert not config.training.evaluate_ablation
    assert config.loss.speech_aux_weight == pytest.approx(0.1)
    assert config.loss.physiology_aux_weight == pytest.approx(0.1)
    assert config.loss.class_weight_power == pytest.approx(0.5)
    local = replace(
        config,
        paths=replace(config.paths, wavlm_model=model_directory),
    )
    model = build_kemocon_model(
        local,
        kemocon_channel_specs(),
        project_root=Path(".").resolve(),
        device=torch.device("cpu"),
    )
    assert isinstance(
        model.batch_scheduler.speech_classifier,
        LightweightNoiseConditionedSpeechClassifier,
    )
    assert isinstance(
        model.batch_scheduler.physiology_classifier,
        LightweightPhysioEmotionClassifier,
    )
    assert isinstance(
        model.multimodal_fusion,
        TaskAdaptiveMultimodalFusion,
    )
    forbidden_names = {
        "EmotionRepresentationLearner",
        "HierarchicalFeatureFusion",
        "NoiseConditionEncoder",
        "AdaptiveFeatureModulation",
        "SpeechReliabilityEstimator",
        "MultiScalePhysioConv",
        "PhysioChannelFusion",
        "PhysioResidualConvBlock",
        "PhysioTemporalEncoder",
        "PhysioReliabilityEstimator",
    }
    assert not any(
        type(module).__name__ in forbidden_names for module in model.modules()
    )
    summary = build_model_parameter_summary(model)
    assert summary["trainable_parameters_excluding_wavlm"] <= 500_000
    assert summary["trainable_parameters"] == sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    assert model.get_extra_state()["model_variant"] == (
        "lightweight_task_adaptive"
    )


def test_config_defaults_full_and_rejects_cross_variant_or_bool_fields(
    workspace_tmp_path: Path,
) -> None:
    """Keep old configs full and reject unknown or bool-as-number fields."""

    full = load_kemocon_experiment_config(Path("configs/kemocon_v1.yaml"))
    assert full.model.variant == "full_noise_aware"
    source = Path("configs/kemocon_v3_lightweight.yaml").read_text(
        encoding="utf-8"
    )
    bad_full_field = workspace_tmp_path / "bad-full-field.yaml"
    bad_full_field.write_text(
        source.replace(
            "  speech_embedding_dim: 128",
            "  speech_embedding_dim: 128\n  speech_hidden_dim: 256",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown fields"):
        load_kemocon_experiment_config(bad_full_field)
    bad_bool = workspace_tmp_path / "bad-bool.yaml"
    bad_bool.write_text(
        source.replace("  speech_embedding_dim: 128", "  speech_embedding_dim: true"),
        encoding="utf-8",
    )
    with pytest.raises(TypeError, match="not bool"):
        load_kemocon_experiment_config(bad_bool)
    bad_scale = workspace_tmp_path / "bad-scale.yaml"
    bad_scale.write_text(
        source.replace("  film_scale: 0.1", "  film_scale: 1.1"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="film_scale"):
        load_kemocon_experiment_config(bad_scale)
    bad_class_weight_power = workspace_tmp_path / "bad-class-weight-power.yaml"
    bad_class_weight_power.write_text(
        source.replace(
            "  class_weight_power: 0.5",
            "  class_weight_power: 1.1",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="class_weight_power"):
        load_kemocon_experiment_config(bad_class_weight_power)
    disabled_calibration = workspace_tmp_path / "disabled-calibration.yaml"
    disabled_calibration.write_text(
        source.replace(
            "  threshold_calibration_enabled: true",
            "  threshold_calibration_enabled: false",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="calibrated participant"):
        load_kemocon_experiment_config(disabled_calibration)


def test_v3_checkpoint_round_trip_and_symmetric_variant_preflight(
    workspace_tmp_path: Path,
) -> None:
    """Restore V3 strictly and reject full/light crossings without mutation."""

    model_directory = workspace_tmp_path / "tiny-wavlm"
    _tiny_wavlm().save_pretrained(model_directory)
    light_config = load_kemocon_experiment_config(
        Path("configs/kemocon_v3_lightweight.yaml")
    )
    light_config = replace(
        light_config,
        paths=replace(light_config.paths, wavlm_model=model_directory),
    )

    def light_model() -> nn.Module:
        return build_kemocon_model(
            light_config,
            kemocon_channel_specs(),
            project_root=Path(".").resolve(),
            device=torch.device("cpu"),
        )

    source_light = light_model()
    target_light = light_model()
    source_light_optimizer = torch.optim.AdamW(
        tuple(
            parameter
            for parameter in source_light.parameters()
            if parameter.requires_grad
        )
    )
    target_light_optimizer = torch.optim.AdamW(
        tuple(
            parameter
            for parameter in target_light.parameters()
            if parameter.requires_grad
        )
    )
    objective = build_kemocon_objective(light_config.loss)
    light_checkpoint = workspace_tmp_path / "light.pt"
    expected_parameter = next(source_light.parameters()).detach().clone()
    save_multimodal_checkpoint(
        light_checkpoint,
        model=source_light,  # type: ignore[arg-type]
        optimizer=source_light_optimizer,
        objective=objective,
        training_state=MultimodalTrainingState(2, 3, 0.5),
    )
    with torch.no_grad():
        next(target_light.parameters()).add_(1.0)
    load_multimodal_checkpoint(
        light_checkpoint,
        model=target_light,  # type: ignore[arg-type]
        optimizer=target_light_optimizer,
        objective=objective,
    )
    assert torch.equal(next(target_light.parameters()), expected_parameter)

    full_config = load_kemocon_experiment_config(Path("configs/kemocon_v1.yaml"))
    full_config = replace(
        full_config,
        paths=replace(full_config.paths, wavlm_model=model_directory),
        model=replace(
            full_config.model,
            speech_hidden_dim=16,
            noise_condition_dim=8,
            speech_attention_heads=4,
            physiology_channel_dim=4,
            physiology_branch_dim=2,
            physiology_fusion_dim=8,
            physiology_temporal_dim=8,
            fusion_dim=8,
            classifier_hidden_dim=8,
        ),
    )
    full_model = build_kemocon_model(
        full_config,
        kemocon_channel_specs(),
        project_root=Path(".").resolve(),
        device=torch.device("cpu"),
    )
    full_optimizer = torch.optim.AdamW(
        tuple(
            parameter
            for parameter in full_model.parameters()
            if parameter.requires_grad
        )
    )
    light_snapshot = next(target_light.parameters()).detach().clone()
    light_optimizer_snapshot = target_light_optimizer.state_dict()
    rng_snapshot = torch.get_rng_state().clone()
    with pytest.raises(MultimodalCheckpointError):
        load_multimodal_checkpoint(
            light_checkpoint,
            model=full_model,
            optimizer=full_optimizer,
            objective=objective,
        )
    assert torch.equal(rng_snapshot, torch.get_rng_state())

    full_checkpoint = workspace_tmp_path / "full.pt"
    save_multimodal_checkpoint(
        full_checkpoint,
        model=full_model,
        optimizer=full_optimizer,
        objective=objective,
        training_state=MultimodalTrainingState(),
    )
    with pytest.raises(MultimodalCheckpointError):
        load_multimodal_checkpoint(
            full_checkpoint,
            model=target_light,  # type: ignore[arg-type]
            optimizer=target_light_optimizer,
            objective=objective,
        )
    assert torch.equal(next(target_light.parameters()), light_snapshot)
    assert target_light_optimizer.state_dict() == light_optimizer_snapshot
    assert torch.equal(rng_snapshot, torch.get_rng_state())


def test_v3_tiny_offline_train_validation_and_evaluation_smoke(
    workspace_tmp_path: Path,
) -> None:
    """Exercise the complete scheduler/objective/evaluation route offline."""

    model_directory = workspace_tmp_path / "tiny-wavlm"
    _tiny_wavlm().save_pretrained(model_directory)
    config = load_kemocon_experiment_config(
        Path("configs/kemocon_v3_lightweight.yaml")
    )
    config = replace(
        config,
        paths=replace(config.paths, wavlm_model=model_directory),
    )
    model = build_kemocon_model(
        config,
        kemocon_channel_specs(),
        project_root=Path(".").resolve(),
        device=torch.device("cpu"),
    )
    objective = build_kemocon_objective(config.loss)
    optimizer = torch.optim.AdamW(
        tuple(
            parameter for parameter in model.parameters() if parameter.requires_grad
        ),
        lr=1.0e-3,
    )
    base_batch = _batch()
    assert base_batch.physiology is not None
    compact_size = base_batch.physiology.batch_indices.shape[0]
    physio_input = torch.arange(
        1,
        1 + compact_size * 2 * 3,
        dtype=torch.float32,
    ).reshape(compact_size, 2, 3)
    valid = torch.ones_like(physio_input, dtype=torch.bool)
    channel_quality = torch.zeros(compact_size, 3, 6)
    physiology = PhysioSubBatch(
        physio_input=physio_input,
        physio_valid_mask=valid,
        physio_time_mask=valid.any(dim=2),
        physio_channel_mask=valid.any(dim=1),
        physio_timestamps_seconds=torch.tensor(
            [[0.0, 0.5]] * compact_size,
            dtype=torch.float64,
        ),
        physio_timeline_mask=torch.ones(compact_size, 2, dtype=torch.bool),
        timeline_lengths=torch.full((compact_size,), 2, dtype=torch.long),
        physio_channel_quality=channel_quality,
        physio_quality_features=channel_quality.flatten(start_dim=1),
        channel_names=("bvp", "eda", "temperature"),
        batch_indices=base_batch.physiology.batch_indices,
    )
    batch = replace(base_batch, physiology=physiology)
    speech_classifier = model.batch_scheduler.speech_classifier
    assert isinstance(
        speech_classifier,
        LightweightNoiseConditionedSpeechClassifier,
    )

    def encoded(waveform: torch.Tensor, *_: object, **__: object) -> WavLMEncoderOutput:
        batch_size = waveform.shape[0]
        hidden = tuple(
            waveform.new_full((batch_size, 3, 24), float(index + 1))
            for index in range(12)
        )
        return WavLMEncoderOutput(
            hidden,
            torch.ones(batch_size, 3, dtype=torch.bool, device=waveform.device),
        )

    with patch.object(speech_classifier.wavlm_encoder, "forward", side_effect=encoded):
        model.train()
        train_output = train_multimodal_batch(
            model,
            objective,
            batch,
            optimizer,
            max_gradient_norm=1.0,
        )
        assert train_output.optimizer_step_performed
        model.eval()
        validation_output = validate_multimodal_batch(model, objective, batch)
        assert validation_output.loss_output.active_target_count > 0
        split = ParticipantSplit(
            ("unused-train",),
            ("unused-validation",),
            tuple(record.participant_id for record in batch.records),
        )
        evaluation = evaluate_participant_independent(
            model,
            objective,
            [batch],
            scope=ParticipantEvaluationScope(split, DatasetPartition.TEST),
        )
    assert evaluation.predictions.sample_ids == tuple(
        record.sample_id for record in batch.records
    )
    assert torch.equal(
        evaluation.predictions.sample_valid,
        torch.tensor([True, True, True, False]),
    )
    assert "arousal_speech_weight_both" in evaluation.fusion_diagnostics
    assert "valence_speech_weight_both" in evaluation.fusion_diagnostics
    assert 0.0 <= evaluation.fusion_diagnostics[
        "arousal_predicted_low_fraction"
    ] <= 1.0
