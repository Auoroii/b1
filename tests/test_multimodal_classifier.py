"""Tests for the final fused-embedding multimodal emotion classifier."""

from __future__ import annotations

import copy
import inspect
from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

import emotion_model.multimodal.classifier as classifier_module
from emotion_model.common import derive_quadrant_probabilities
from emotion_model.data import AlignedMultimodalBatch
from emotion_model.multimodal import (
    MultimodalBatchScheduler,
    MultimodalEmotionClassifier,
    MultimodalEmotionClassifierOutput,
    ReliabilityAwareFusionOutput,
    ReliabilityAwareMultimodalFusion,
    ScatteredModalityPrediction,
    ScheduledModalityOutputs,
    class_weighted_cross_entropy,
    multiclass_focal_loss,
)
from tests.test_multimodal_routing import (
    TinyPhysioClassifier,
    TinySpeechClassifier,
    _batch,
    _scheduler,
)

_MIXED = (
    (True, True),
    (True, False),
    (False, True),
    (False, False),
)


def _model(
    *,
    fusion_dim: int = 5,
    classifier_hidden_dim: int | None = None,
    dropout: float = 0.0,
    independent_quadrant: bool = False,
    unimodal_quadrants: bool = False,
    dtype: torch.dtype = torch.float32,
) -> MultimodalEmotionClassifier:
    """Create a fully registered tiny local model without external resources."""
    scheduler = _scheduler(
        speech_quadrant=unimodal_quadrants,
        physiology_quadrant=unimodal_quadrants,
    )
    fusion = ReliabilityAwareMultimodalFusion(
        3,
        4,
        fusion_dim,
        dropout=dropout,
    )
    model = MultimodalEmotionClassifier(
        scheduler,
        fusion,
        fusion_dim,
        classifier_hidden_dim=classifier_hidden_dim,
        dropout=dropout,
        enable_independent_quadrant_head=independent_quadrant,
    )
    return model.to(dtype=dtype)


def _unsafe_copy(instance: Any, **updates: object) -> Any:
    """Copy a frozen dataclass without validation for negative contract tests."""
    result = object.__new__(type(instance))
    for field in fields(instance):
        object.__setattr__(
            result,
            field.name,
            updates.get(field.name, getattr(instance, field.name)),
        )
    return result


def _assert_finite_nonzero_gradient(parameter: Tensor) -> None:
    """Require a mathematically active parameter to receive real signal."""
    assert parameter.grad is not None
    assert bool(torch.isfinite(parameter.grad).all())
    assert bool(torch.count_nonzero(parameter.grad))


def _assert_zero_or_none_gradient(parameter: Tensor) -> None:
    """Require an inactive parameter to receive no effective signal."""
    if parameter.grad is not None:
        assert bool(torch.isfinite(parameter.grad).all())
        assert torch.equal(parameter.grad, torch.zeros_like(parameter.grad))


def _masked_targets(
    batch: AlignedMultimodalBatch,
    sample_valid: Tensor,
) -> tuple[Tensor, Tensor]:
    """Clone labels and explicitly ignore unavailable rows."""
    arousal = batch.arousal_labels.clone()
    valence = batch.valence_labels.clone()
    arousal[~sample_valid.cpu()] = batch.label_ignore_index
    valence[~sample_valid.cpu()] = batch.label_ignore_index
    return arousal, valence


def _fused_loss(
    output: MultimodalEmotionClassifierOutput,
    batch: AlignedMultimodalBatch,
) -> Tensor:
    """Build the caller-owned default arousal plus valence objective."""
    arousal, valence = _masked_targets(batch, output.sample_valid)
    return class_weighted_cross_entropy(
        output.arousal_logits,
        arousal.to(output.arousal_logits.device),
        class_weights=torch.tensor(
            [0.7, 1.3],
            dtype=output.arousal_logits.dtype,
            device=output.arousal_logits.device,
        ),
        ignore_index=batch.label_ignore_index,
    ) + class_weighted_cross_entropy(
        output.valence_logits,
        valence.to(output.valence_logits.device),
        class_weights=torch.tensor(
            [1.1, 0.9],
            dtype=output.valence_logits.dtype,
            device=output.valence_logits.device,
        ),
        ignore_index=batch.label_ignore_index,
    )


class _StaticScheduler(MultimodalBatchScheduler):
    """Return one precomputed scheduler result for dependency-isolation tests."""

    def __init__(self, output: ScheduledModalityOutputs) -> None:
        nn.Module.__init__(self)
        self.output = output
        self.calls = 0

    def forward(
        self,
        batch: AlignedMultimodalBatch,
    ) -> ScheduledModalityOutputs:
        """Return the configured output for a batch ``B``."""
        self.calls += 1
        return self.output


def test_constructor_registers_modules_and_default_contract() -> None:
    """Register scheduler, fusion, trunk, and two independent binary heads."""
    model = _model()
    assert dict(model.named_children()) == {
        "batch_scheduler": model.batch_scheduler,
        "multimodal_fusion": model.multimodal_fusion,
        "classifier_trunk": model.classifier_trunk,
        "arousal_head": model.arousal_head,
        "valence_head": model.valence_head,
    }
    assert model.classifier_hidden_dim == model.fusion_dim == 5
    assert model.quadrant_head is None
    assert isinstance(model.classifier_trunk[0], nn.LayerNorm)
    assert not any(
        isinstance(module, nn.modules.batchnorm._BatchNorm)
        for module in model.modules()
    )
    assert (
        model.arousal_head.weight.data_ptr()
        != model.valence_head.weight.data_ptr()
    )


def test_constructor_custom_width_scalar_fusion_and_quadrant_head() -> None:
    """Honor explicit widths and avoid LayerNorm(1) scalar erasure."""
    model = _model(
        fusion_dim=1,
        classifier_hidden_dim=3,
        independent_quadrant=True,
    )
    assert isinstance(model.classifier_trunk[0], nn.Identity)
    assert cast(nn.Linear, model.classifier_trunk[1]).in_features == 1
    assert cast(nn.Linear, model.classifier_trunk[1]).out_features == 3
    assert isinstance(model.quadrant_head, nn.Linear)
    assert model.quadrant_head.out_features == 4


@pytest.mark.parametrize(
    ("name", "value", "error_type"),
    [
        ("fusion_dim", 0, ValueError),
        ("fusion_dim", True, TypeError),
        ("classifier_hidden_dim", 0, ValueError),
        ("classifier_hidden_dim", False, TypeError),
        ("dropout", -0.1, ValueError),
        ("dropout", 1.0, ValueError),
        ("dropout", float("nan"), ValueError),
        ("dropout", True, TypeError),
        ("enable_independent_quadrant_head", 1, TypeError),
    ],
)
def test_constructor_rejects_invalid_scalar_configuration(
    name: str,
    value: object,
    error_type: type[Exception],
) -> None:
    """Reject invalid scalar configuration without creating a partial model."""
    arguments: dict[str, object] = {
        "fusion_dim": 5,
        "classifier_hidden_dim": None,
        "dropout": 0.0,
        "enable_independent_quadrant_head": False,
    }
    arguments[name] = value
    with pytest.raises(error_type):
        MultimodalEmotionClassifier(
            _scheduler(),
            ReliabilityAwareMultimodalFusion(3, 4, 5, dropout=0.0),
            cast(int, arguments["fusion_dim"]),
            classifier_hidden_dim=cast(
                int | None,
                arguments["classifier_hidden_dim"],
            ),
            dropout=cast(float, arguments["dropout"]),
            enable_independent_quadrant_head=cast(
                bool,
                arguments["enable_independent_quadrant_head"],
            ),
        )


@pytest.mark.parametrize(
    ("scheduler", "fusion", "message"),
    [
        (
            object(),
            ReliabilityAwareMultimodalFusion(3, 4, 5),
            "batch_scheduler",
        ),
        (_scheduler(), object(), "multimodal_fusion"),
    ],
)
def test_constructor_rejects_wrong_dependency_types(
    scheduler: object,
    fusion: object,
    message: str,
) -> None:
    """Reject non-contract dependencies before registering them."""
    with pytest.raises(TypeError, match=message):
        MultimodalEmotionClassifier(
            cast(MultimodalBatchScheduler, scheduler),
            cast(ReliabilityAwareMultimodalFusion, fusion),
            5,
        )


def test_constructor_rejects_fusion_dimension_mismatch() -> None:
    """Compare against the fusion module's stable public dimension."""
    with pytest.raises(ValueError, match="must match"):
        MultimodalEmotionClassifier(
            _scheduler(),
            ReliabilityAwareMultimodalFusion(3, 4, 4),
            5,
        )


def test_forward_calls_scheduler_and_fusion_once_with_exact_objects() -> None:
    """Preserve exact object identity through the two-stage call chain."""
    model = _model()
    batch = _batch()
    scheduler_inputs: list[object] = []
    scheduler_outputs: list[object] = []
    fusion_inputs: list[object] = []
    fusion_outputs: list[object] = []

    def scheduler_hook(
        _module: nn.Module,
        inputs: tuple[object, ...],
        output: object,
    ) -> None:
        scheduler_inputs.append(inputs[0])
        scheduler_outputs.append(output)

    def fusion_hook(
        _module: nn.Module,
        inputs: tuple[object, ...],
        output: object,
    ) -> None:
        fusion_inputs.append(inputs[0])
        fusion_outputs.append(output)

    handles = (
        model.batch_scheduler.register_forward_hook(scheduler_hook),
        model.multimodal_fusion.register_forward_hook(fusion_hook),
    )
    output = model(batch)
    for handle in handles:
        handle.remove()

    assert scheduler_inputs == [batch]
    assert fusion_inputs[0] is scheduler_outputs[0]
    assert output.fusion_output is fusion_outputs[0]
    assert output.fused_embedding is output.fusion_output.fused_embedding
    assert output.sample_valid is output.fusion_output.sample_valid
    speech = cast(TinySpeechClassifier, model.batch_scheduler.speech_classifier)
    physiology = cast(
        TinyPhysioClassifier,
        model.batch_scheduler.physiology_classifier,
    )
    assert len(speech.calls) == len(physiology.calls) == 1


def test_forward_output_shapes_values_and_exact_manual_heads() -> None:
    """Match an independent eval-mode trunk, Linear, and softmax reference."""
    model = _model(classifier_hidden_dim=7)
    model.eval()
    batch = _batch()
    output = model(batch)
    valid = output.sample_valid.to(output.fused_embedding.device)
    hidden = model.classifier_trunk(output.fused_embedding)
    raw_arousal = model.arousal_head(hidden)
    raw_valence = model.valence_head(hidden)
    expected_arousal = torch.where(
        valid.unsqueeze(1),
        raw_arousal,
        torch.zeros_like(raw_arousal),
    )
    expected_valence = torch.where(
        valid.unsqueeze(1),
        raw_valence,
        torch.zeros_like(raw_valence),
    )
    expected_arousal_probabilities = torch.where(
        valid.unsqueeze(1),
        torch.softmax(expected_arousal, dim=1),
        torch.zeros_like(expected_arousal),
    )
    expected_valence_probabilities = torch.where(
        valid.unsqueeze(1),
        torch.softmax(expected_valence, dim=1),
        torch.zeros_like(expected_valence),
    )

    assert isinstance(output, MultimodalEmotionClassifierOutput)
    assert output.arousal_logits.shape == output.valence_logits.shape == (4, 2)
    assert output.arousal_probabilities.shape == (4, 2)
    assert output.valence_probabilities.shape == (4, 2)
    assert output.quadrant_probabilities.shape == (4, 4)
    assert output.fused_embedding.shape == (4, 5)
    assert output.sample_valid.dtype == torch.bool
    assert output.quadrant_logits is None
    assert torch.equal(output.arousal_logits, expected_arousal)
    assert torch.equal(output.valence_logits, expected_valence)
    assert torch.equal(
        output.arousal_probabilities,
        expected_arousal_probabilities,
    )
    assert torch.equal(
        output.valence_probabilities,
        expected_valence_probabilities,
    )
    assert bool(torch.isfinite(output.arousal_logits).all())
    assert bool(torch.isfinite(output.quadrant_probabilities).all())


def test_fixed_parameters_match_independent_raw_logit_formula() -> None:
    """Verify fixed trunk/head arithmetic without calling production heads."""
    model = _model(
        fusion_dim=1,
        classifier_hidden_dim=2,
    )
    model.eval()
    trunk_linear = cast(nn.Linear, model.classifier_trunk[1])
    with torch.no_grad():
        trunk_linear.weight.copy_(torch.tensor([[0.75], [-1.25]]))
        trunk_linear.bias.copy_(torch.tensor([0.2, -0.4]))
        model.arousal_head.weight.copy_(
            torch.tensor([[0.5, -0.3], [-0.7, 0.9]])
        )
        model.arousal_head.bias.copy_(torch.tensor([0.1, -0.2]))
        model.valence_head.weight.copy_(
            torch.tensor([[-0.2, 0.8], [1.1, -0.6]])
        )
        model.valence_head.bias.copy_(torch.tensor([-0.3, 0.4]))

    output = model(_batch())
    fused = output.fused_embedding
    hidden = F.gelu(
        fused @ torch.tensor([[0.75, -1.25]]) + torch.tensor([0.2, -0.4])
    )
    manual_arousal = (
        hidden @ torch.tensor([[0.5, -0.7], [-0.3, 0.9]])
        + torch.tensor([0.1, -0.2])
    )
    manual_valence = (
        hidden @ torch.tensor([[-0.2, 1.1], [0.8, -0.6]])
        + torch.tensor([-0.3, 0.4])
    )
    valid = output.sample_valid.unsqueeze(1)
    manual_arousal = torch.where(
        valid,
        manual_arousal,
        torch.zeros_like(manual_arousal),
    )
    manual_valence = torch.where(
        valid,
        manual_valence,
        torch.zeros_like(manual_valence),
    )
    assert torch.allclose(output.arousal_logits, manual_arousal)
    assert torch.allclose(output.valence_logits, manual_valence)


def test_valid_probabilities_and_derived_quadrant_manual_order() -> None:
    """Verify LALV, HALV, LAHV, HAHV products independently."""
    model = _model()
    model.eval()
    output = model(_batch())
    valid = output.sample_valid
    arousal = output.arousal_probabilities[valid]
    valence = output.valence_probabilities[valid]
    manual = torch.stack(
        (
            arousal[:, 0] * valence[:, 0],
            arousal[:, 1] * valence[:, 0],
            arousal[:, 0] * valence[:, 1],
            arousal[:, 1] * valence[:, 1],
        ),
        dim=1,
    )
    assert torch.allclose(
        output.arousal_probabilities[valid].sum(dim=1),
        torch.ones(valid.sum()),
    )
    assert torch.allclose(
        output.valence_probabilities[valid].sum(dim=1),
        torch.ones(valid.sum()),
    )
    assert torch.allclose(output.quadrant_probabilities[valid], manual)
    assert torch.allclose(
        output.quadrant_probabilities[valid].sum(dim=1),
        torch.ones(valid.sum()),
    )


def test_public_quadrant_derivation_is_called_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove the classifier reuses the public quadrant probability API."""
    calls: list[tuple[Tensor, Tensor]] = []

    def spy(arousal: Tensor, valence: Tensor) -> Tensor:
        calls.append((arousal, valence))
        return derive_quadrant_probabilities(arousal, valence)

    monkeypatch.setattr(
        classifier_module,
        "derive_quadrant_probabilities",
        spy,
    )
    output = _model()(_batch())
    assert len(calls) == 1
    assert calls[0][0].grad_fn is not None
    assert calls[0][1].grad_fn is not None
    assert output.quadrant_probabilities.grad_fn is not None


def test_derived_quadrant_retains_gradients_to_both_binary_heads() -> None:
    """Backpropagate one nonconstant quadrant entry into both final heads."""
    model = _model()
    model.eval()
    output = model(_batch())
    objective = output.quadrant_probabilities[0, 3]
    objective.backward()
    _assert_finite_nonzero_gradient(model.arousal_head.weight)
    _assert_finite_nonzero_gradient(model.valence_head.weight)


@pytest.mark.parametrize("training", [False, True])
def test_invalid_rows_are_exact_zero_unavailable_sentinels(
    training: bool,
) -> None:
    """Never expose uniform probabilities for a modality-empty row."""
    model = _model(independent_quadrant=True, dropout=0.4)
    model.train(training)
    output = model(_batch())
    invalid = ~output.sample_valid
    for tensor in (
        output.arousal_logits,
        output.valence_logits,
        output.arousal_probabilities,
        output.valence_probabilities,
        output.quadrant_probabilities,
        output.quadrant_logits,
    ):
        assert tensor is not None
        assert torch.equal(tensor[invalid], torch.zeros_like(tensor[invalid]))


def test_all_neither_batch_is_safe_and_does_not_fabricate_outputs() -> None:
    """Retain logical rows while scheduler, fusion, and classifier return zeros."""
    batch = _batch(((False, False), (False, False)))
    model = _model(independent_quadrant=True)
    output = model(batch)
    scheduled = output.fusion_output.scheduled_outputs
    assert scheduled.speech_compact_output is None
    assert scheduled.physiology_compact_output is None
    assert scheduled.speech is None
    assert scheduled.physiology is None
    assert not bool(output.sample_valid.any())
    for tensor in (
        output.fused_embedding,
        output.arousal_logits,
        output.valence_logits,
        output.arousal_probabilities,
        output.valence_probabilities,
        output.quadrant_probabilities,
        output.quadrant_logits,
    ):
        assert tensor is not None
        assert torch.equal(tensor, torch.zeros_like(tensor))


def test_single_available_rows_and_neither_follow_fusion_validity() -> None:
    """Classify either single modality while preserving the unavailable row."""
    output = _model()(
        _batch(
            (
                (True, False),
                (False, True),
                (False, False),
            )
        )
    )
    assert output.sample_valid.tolist() == [True, True, False]
    assert bool(torch.isfinite(output.arousal_logits[:2]).all())
    assert torch.equal(
        output.arousal_logits[2],
        torch.zeros_like(output.arousal_logits[2]),
    )


def test_independent_quadrant_head_does_not_replace_derived_output() -> None:
    """Expose optional raw logits while retaining the common derived result."""
    model = _model(independent_quadrant=True)
    model.eval()
    output = model(_batch())
    assert output.quadrant_logits is not None
    assert output.quadrant_logits.shape == (4, 4)
    expected = derive_quadrant_probabilities(
        torch.softmax(output.arousal_logits, dim=1),
        torch.softmax(output.valence_logits, dim=1),
    )
    valid = output.sample_valid
    assert torch.allclose(output.quadrant_probabilities[valid], expected[valid])
    assert not any(
        key.startswith("quadrant_head.")
        for key in _model().state_dict()
    )
    assert any(
        key.startswith("quadrant_head.")
        for key in model.state_dict()
    )


def test_output_is_frozen_and_diagnostics_remain_accessible() -> None:
    """Retain nested compact/scattered diagnostics without top-level copies."""
    output = _model()(_batch())
    with pytest.raises(FrozenInstanceError):
        output.arousal_logits = torch.zeros_like(output.arousal_logits)  # type: ignore[misc]
    scheduled = output.fusion_output.scheduled_outputs
    assert scheduled.speech_compact_output is not None
    assert scheduled.physiology_compact_output is not None
    assert scheduled.speech is not None
    assert scheduled.physiology is not None
    assert scheduled.speech.arousal_logits.shape == (4, 2)
    assert scheduled.physiology.valence_probabilities.shape == (4, 2)


def test_final_outputs_are_new_and_do_not_mutate_fusion_storage() -> None:
    """Keep logits separate from the exact retained fused tensor."""
    model = _model()
    output = model(_batch())
    fused_before = output.fusion_output.fused_embedding.detach().clone()
    logits_before = output.arousal_logits.detach().clone()
    with torch.no_grad():
        output.arousal_logits.add_(10.0)
    assert torch.equal(output.fusion_output.fused_embedding, fused_before)
    assert not torch.equal(output.arousal_logits, logits_before)


def test_input_batch_and_nested_tensors_are_not_modified() -> None:
    """Preserve batch tensors and labels across a complete forward call."""
    batch = _batch()
    snapshots = {
        "arousal_labels": batch.arousal_labels.clone(),
        "valence_labels": batch.valence_labels.clone(),
        "speech": cast(Any, batch.speech).waveform.clone(),
        "physiology": cast(Any, batch.physiology).physio_input.clone(),
    }
    _model()(batch)
    assert torch.equal(batch.arousal_labels, snapshots["arousal_labels"])
    assert torch.equal(batch.valence_labels, snapshots["valence_labels"])
    assert torch.equal(cast(Any, batch.speech).waveform, snapshots["speech"])
    assert torch.equal(
        cast(Any, batch.physiology).physio_input,
        snapshots["physiology"],
    )


def test_scheduler_and_fusion_diagnostics_remain_unchanged_by_classifier() -> None:
    """Preserve exact nested objects and every classifier-visible diagnostic."""
    model = _model()
    model.eval()
    batch = _batch()
    captured_scheduled: list[ScheduledModalityOutputs] = []
    captured_fusion: list[ReliabilityAwareFusionOutput] = []
    fusion_snapshots: dict[str, Tensor] = {}
    nested_snapshots: dict[str, Tensor] = {}

    def scheduler_hook(
        _module: nn.Module,
        _inputs: tuple[object, ...],
        output: ScheduledModalityOutputs,
    ) -> None:
        captured_scheduled.append(output)

    def fusion_hook(
        _module: nn.Module,
        _inputs: tuple[object, ...],
        output: ReliabilityAwareFusionOutput,
    ) -> None:
        captured_fusion.append(output)
        for name in (
            "fused_embedding",
            "projected_speech_embedding",
            "projected_physiology_embedding",
            "base_gate_scores",
            "learned_logit_corrections",
            "modality_weights",
        ):
            fusion_snapshots[name] = getattr(output, name).detach().clone()
        speech = cast(
            ScatteredModalityPrediction,
            output.scheduled_outputs.speech,
        )
        physiology = cast(
            ScatteredModalityPrediction,
            output.scheduled_outputs.physiology,
        )
        nested_snapshots["speech_arousal_logits"] = (
            speech.arousal_logits.detach().clone()
        )
        nested_snapshots["physiology_valence_probabilities"] = (
            physiology.valence_probabilities.detach().clone()
        )

    handles = (
        model.batch_scheduler.register_forward_hook(scheduler_hook),
        model.multimodal_fusion.register_forward_hook(fusion_hook),
    )
    output = model(batch)
    for handle in handles:
        handle.remove()

    scheduled = captured_scheduled[0]
    fusion = captured_fusion[0]
    speech = cast(ScatteredModalityPrediction, scheduled.speech)
    physiology = cast(ScatteredModalityPrediction, scheduled.physiology)

    assert output.fusion_output is fusion
    assert fusion.scheduled_outputs is scheduled
    assert output.fused_embedding is fusion.fused_embedding
    assert output.sample_valid is fusion.sample_valid
    for name, snapshot in fusion_snapshots.items():
        assert torch.equal(getattr(fusion, name), snapshot)
    assert torch.equal(
        speech.arousal_logits,
        nested_snapshots["speech_arousal_logits"],
    )
    assert torch.equal(
        physiology.valence_probabilities,
        nested_snapshots["physiology_valence_probabilities"],
    )
    assert output.arousal_logits.data_ptr() != fusion.fused_embedding.data_ptr()
    assert (
        output.arousal_probabilities.data_ptr()
        != fusion.fused_embedding.data_ptr()
    )


def test_only_fused_embedding_controls_final_classification() -> None:
    """Changing nested unimodal predictions leaves fused-only heads unchanged."""
    batch = _batch()
    base_scheduler = _scheduler()
    base_scheduler.eval()
    scheduled = base_scheduler(batch)
    speech = cast(ScatteredModalityPrediction, scheduled.speech)
    physiology = cast(ScatteredModalityPrediction, scheduled.physiology)

    def altered_prediction(
        prediction: ScatteredModalityPrediction,
        *,
        offset: float,
    ) -> ScatteredModalityPrediction:
        valid = prediction.sample_valid
        arousal_logits = prediction.arousal_logits.clone()
        valence_logits = prediction.valence_logits.clone()
        arousal_logits[valid] += offset
        valence_logits[valid] -= offset
        arousal_probabilities = prediction.arousal_probabilities.clone()
        valence_probabilities = prediction.valence_probabilities.clone()
        arousal_probabilities[valid] = torch.tensor([0.99, 0.01])
        valence_probabilities[valid] = torch.tensor([0.02, 0.98])
        quadrant_probabilities = prediction.quadrant_probabilities.clone()
        quadrant_probabilities[valid] = torch.tensor([0.1, 0.2, 0.3, 0.4])
        return replace(
            prediction,
            arousal_logits=arousal_logits,
            valence_logits=valence_logits,
            arousal_probabilities=arousal_probabilities,
            valence_probabilities=valence_probabilities,
            quadrant_probabilities=quadrant_probabilities,
        )

    changed_speech = altered_prediction(speech, offset=17.0)
    changed_physiology = altered_prediction(physiology, offset=23.0)
    changed = replace(
        scheduled,
        speech=changed_speech,
        physiology=changed_physiology,
    )

    static = _StaticScheduler(scheduled)
    fusion = ReliabilityAwareMultimodalFusion(3, 4, 5, dropout=0.0)
    model = MultimodalEmotionClassifier(static, fusion, 5, dropout=0.0)
    model.eval()
    clean = model(batch)
    static.output = changed
    altered = model(batch)
    assert static.calls == 2
    assert torch.equal(clean.fused_embedding, altered.fused_embedding)
    assert torch.equal(clean.arousal_logits, altered.arousal_logits)
    assert torch.equal(clean.valence_logits, altered.valence_logits)
    assert torch.equal(
        clean.arousal_probabilities,
        altered.arousal_probabilities,
    )
    assert torch.equal(
        clean.valence_probabilities,
        altered.valence_probabilities,
    )
    assert torch.equal(
        clean.quadrant_probabilities,
        altered.quadrant_probabilities,
    )


def test_wrong_batch_and_component_return_types_fail_before_attribute_access() -> None:
    """Report expected and actual component types without leaking AttributeError."""
    model = _model()
    with pytest.raises(TypeError, match="AlignedMultimodalBatch"):
        model(cast(AlignedMultimodalBatch, object()))

    scheduler_handle = model.batch_scheduler.register_forward_hook(
        lambda _module, _inputs, _output: object()
    )
    with pytest.raises(
        RuntimeError,
        match="batch_scheduler must return ScheduledModalityOutputs.*object",
    ):
        model(_batch())
    scheduler_handle.remove()

    fusion_handle = model.multimodal_fusion.register_forward_hook(
        lambda _module, _inputs, _output: object()
    )
    with pytest.raises(
        RuntimeError,
        match="multimodal_fusion must return ReliabilityAwareFusionOutput.*object",
    ):
        model(_batch())
    fusion_handle.remove()


def test_scheduler_identity_and_availability_shape_are_strict() -> None:
    """Reject copied batches and malformed full-batch availability metadata."""
    model = _model()
    batch = _batch()
    other_batch = _batch()
    identity_handle = model.batch_scheduler.register_forward_hook(
        lambda _module, _inputs, output: _unsafe_copy(
            output,
            batch=other_batch,
        )
    )
    with pytest.raises(RuntimeError, match="exact input batch"):
        model(batch)
    identity_handle.remove()

    def malformed_availability_hook(
        _module: nn.Module,
        _inputs: tuple[object, ...],
        output: ScheduledModalityOutputs,
    ) -> ScheduledModalityOutputs:
        malformed_availability = _unsafe_copy(
            output.availability,
            speech_available=torch.ones((4, 1), dtype=torch.bool),
        )
        return _unsafe_copy(output, availability=malformed_availability)

    availability_handle = model.batch_scheduler.register_forward_hook(
        malformed_availability_hook
    )
    with pytest.raises(RuntimeError, match=r"speech_available must be bool \[4\]"):
        model(batch)
    availability_handle.remove()


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("scheduled", "exact scheduler output"),
        ("availability", "exact availability object"),
        ("shape", "fused_embedding must be floating"),
        ("invalid_nonzero", "invalid fused_embedding rows must be exact zero"),
        ("valid_nan", "valid fused_embedding rows must be finite"),
        ("sample_valid", "must equal speech OR physiology"),
    ],
)
def test_malformed_fusion_contract_is_rejected(
    mutation: str,
    message: str,
) -> None:
    """Reject high-confidence fusion contract violations without repairing them."""
    model = _model()
    batch = _batch()

    def hook(
        _module: nn.Module,
        _inputs: tuple[object, ...],
        output: ReliabilityAwareFusionOutput,
    ) -> ReliabilityAwareFusionOutput:
        if mutation == "scheduled":
            return _unsafe_copy(
                output,
                scheduled_outputs=_scheduler()(batch),
            )
        if mutation == "availability":
            return _unsafe_copy(
                output,
                availability=_scheduler()(batch).availability,
            )
        if mutation == "shape":
            return _unsafe_copy(
                output,
                fused_embedding=output.fused_embedding[:, :-1],
            )
        if mutation == "invalid_nonzero":
            fused = output.fused_embedding.clone()
            fused[~output.sample_valid] = 1.0
            return _unsafe_copy(output, fused_embedding=fused)
        if mutation == "valid_nan":
            fused = output.fused_embedding.clone()
            fused[output.sample_valid][0] = float("nan")
            fused[0, 0] = float("nan")
            return _unsafe_copy(output, fused_embedding=fused)
        wrong_valid = output.sample_valid.clone()
        wrong_valid[0] = False
        return _unsafe_copy(output, sample_valid=wrong_valid)

    handle = model.multimodal_fusion.register_forward_hook(hook)
    with pytest.raises(RuntimeError, match=message):
        model(batch)
    handle.remove()


def test_classifier_parameter_dtype_inconsistency_is_rejected() -> None:
    """Fail clearly instead of allowing mixed final-head dtype execution."""
    model = _model()
    model.valence_head.to(dtype=torch.float64)
    with pytest.raises(
        RuntimeError,
        match="all final classifier parameters must share dtype/device",
    ):
        model(_batch())


def test_fused_loss_reuses_public_weighted_ce_and_focal() -> None:
    """Leave loss construction to callers using existing safe public APIs."""
    model = _model()
    batch = _batch()
    output = model(batch)
    arousal, valence = _masked_targets(batch, output.sample_valid)
    ce = class_weighted_cross_entropy(
        output.arousal_logits,
        arousal,
        class_weights=torch.tensor([0.8, 1.2]),
        ignore_index=batch.label_ignore_index,
    ) + class_weighted_cross_entropy(
        output.valence_logits,
        valence,
        ignore_index=batch.label_ignore_index,
    )
    focal = multiclass_focal_loss(
        output.arousal_logits,
        arousal,
        gamma=1.5,
        ignore_index=batch.label_ignore_index,
    )
    assert ce.ndim == focal.ndim == 0
    assert bool(torch.isfinite(ce))
    assert bool(torch.isfinite(focal))


def test_protocol_ignore_and_unavailable_ignore_are_both_preserved() -> None:
    """Clone task labels while retaining existing ignores and adding invalid rows."""
    batch = _batch()
    labels = batch.arousal_labels.clone()
    labels[1] = batch.label_ignore_index
    modified = replace(
        batch,
        arousal_labels=labels,
        quadrant_labels=torch.tensor(
            [2, batch.label_ignore_index, 2, 2],
            dtype=torch.long,
        ),
    )
    output = _model()(modified)
    arousal, _ = _masked_targets(modified, output.sample_valid)
    assert arousal.tolist() == [
        0,
        batch.label_ignore_index,
        0,
        batch.label_ignore_index,
    ]


def test_all_ignored_fused_loss_is_zero_and_backward_safe() -> None:
    """Use the public all-ignore CE behavior for an entirely invalid batch."""
    model = _model(independent_quadrant=True)
    batch = _batch(((False, False), (False, False)))
    output = model(batch)
    ignored = torch.full(
        (2,),
        batch.label_ignore_index,
        dtype=torch.long,
    )
    loss = class_weighted_cross_entropy(
        output.arousal_logits,
        ignored,
        ignore_index=batch.label_ignore_index,
    ) + class_weighted_cross_entropy(
        output.valence_logits,
        ignored,
        ignore_index=batch.label_ignore_index,
    )
    assert torch.equal(loss, torch.zeros_like(loss))
    assert bool(torch.isfinite(loss))
    loss.backward()
    for parameter in model.parameters():
        _assert_zero_or_none_gradient(parameter)


def test_default_fused_loss_gradient_boundaries_are_real() -> None:
    """Reach fused representation/gates but not unused unimodal prediction heads."""
    model = _model(
        independent_quadrant=True,
        unimodal_quadrants=True,
    )
    model.eval()
    batch = _batch()
    output = model(batch)
    _fused_loss(output, batch).backward()

    scheduler = model.batch_scheduler
    speech = cast(TinySpeechClassifier, scheduler.speech_classifier)
    physiology = cast(
        TinyPhysioClassifier,
        scheduler.physiology_classifier,
    )
    fusion = model.multimodal_fusion
    for parameter in (
        cast(nn.Linear, model.classifier_trunk[1]).weight,
        model.arousal_head.weight,
        model.valence_head.weight,
        cast(nn.Linear, fusion.speech_projection[1]).weight,
        cast(nn.Linear, fusion.physiology_projection[1]).weight,
        cast(nn.Linear, fusion.correction_network[-1]).weight,
        speech.input_projection.weight,
        physiology.input_projection.weight,
        speech.reliability_head.weight,
        physiology.reliability_head.weight,
    ):
        _assert_finite_nonzero_gradient(parameter)
    for head in (
        speech.arousal_head,
        speech.valence_head,
        speech.quadrant_head,
        physiology.arousal_head,
        physiology.valence_head,
        physiology.quadrant_head,
        model.quadrant_head,
    ):
        assert head is not None
        for parameter in head.parameters():
            _assert_zero_or_none_gradient(parameter)
    early_correction = cast(nn.Linear, fusion.correction_network[1])
    for parameter in early_correction.parameters():
        _assert_zero_or_none_gradient(parameter)


@pytest.mark.parametrize("modality", ["speech", "physiology"])
def test_single_modality_fused_loss_has_embedding_but_no_gate_gradient(
    modality: str,
) -> None:
    """Confirm a sole available modality has fixed unit weight and zero gate signal."""
    pattern = ((True, False),) if modality == "speech" else ((False, True),)
    model = _model()
    model.eval()
    batch = _batch(pattern)
    output = model(batch)
    _fused_loss(output, batch).backward()
    speech = cast(
        TinySpeechClassifier,
        model.batch_scheduler.speech_classifier,
    )
    physiology = cast(
        TinyPhysioClassifier,
        model.batch_scheduler.physiology_classifier,
    )
    if modality == "speech":
        _assert_finite_nonzero_gradient(speech.input_projection.weight)
        _assert_zero_or_none_gradient(speech.reliability_head.weight)
        for parameter in physiology.parameters():
            _assert_zero_or_none_gradient(parameter)
    else:
        _assert_finite_nonzero_gradient(physiology.input_projection.weight)
        _assert_zero_or_none_gradient(physiology.reliability_head.weight)
        for parameter in speech.parameters():
            _assert_zero_or_none_gradient(parameter)


@pytest.mark.parametrize(
    ("modality", "view"),
    [
        ("speech", "compact"),
        ("speech", "scattered"),
        ("physiology", "compact"),
        ("physiology", "scattered"),
    ],
)
def test_explicit_auxiliary_losses_train_only_selected_unimodal_heads(
    modality: str,
    view: str,
) -> None:
    """Preserve autograd through caller-selected compact or scattered outputs."""
    model = _model()
    model.eval()
    batch = _batch()
    output = model(batch)
    scheduled = output.fusion_output.scheduled_outputs
    speech_classifier = cast(
        TinySpeechClassifier,
        model.batch_scheduler.speech_classifier,
    )
    physiology_classifier = cast(
        TinyPhysioClassifier,
        model.batch_scheduler.physiology_classifier,
    )

    if modality == "speech":
        compact = scheduled.speech_compact_output
        scattered = scheduled.speech
        assert compact is not None and scattered is not None
        if view == "compact":
            indices = cast(Any, batch.speech).batch_indices
            arousal_logits = compact.arousal_logits
            valence_logits = compact.valence_logits
            arousal_target = batch.arousal_labels[indices]
            valence_target = batch.valence_labels[indices]
        else:
            arousal_logits = scattered.arousal_logits
            valence_logits = scattered.valence_logits
            arousal_target, valence_target = _masked_targets(
                batch,
                scattered.sample_valid,
            )
        selected = speech_classifier
        other = physiology_classifier
    else:
        compact = scheduled.physiology_compact_output
        scattered = scheduled.physiology
        assert compact is not None and scattered is not None
        if view == "compact":
            indices = cast(Any, batch.physiology).batch_indices
            arousal_logits = compact.arousal_logits
            valence_logits = compact.valence_logits
            arousal_target = batch.arousal_labels[indices]
            valence_target = batch.valence_labels[indices]
        else:
            arousal_logits = scattered.arousal_logits
            valence_logits = scattered.valence_logits
            arousal_target, valence_target = _masked_targets(
                batch,
                scattered.sample_valid,
            )
        selected = physiology_classifier
        other = speech_classifier

    auxiliary = class_weighted_cross_entropy(
        arousal_logits,
        arousal_target,
        ignore_index=batch.label_ignore_index,
    ) + class_weighted_cross_entropy(
        valence_logits,
        valence_target,
        ignore_index=batch.label_ignore_index,
    )
    auxiliary.backward()
    _assert_finite_nonzero_gradient(selected.arousal_head.weight)
    _assert_finite_nonzero_gradient(selected.valence_head.weight)
    for parameter in (*other.arousal_head.parameters(), *other.valence_head.parameters()):
        _assert_zero_or_none_gradient(parameter)
    for parameter in (
        model.arousal_head.weight,
        model.valence_head.weight,
    ):
        _assert_zero_or_none_gradient(parameter)


def test_independent_quadrant_head_requires_explicit_loss() -> None:
    """Keep the optional head inactive until a caller supplies quadrant CE."""
    model = _model(independent_quadrant=True)
    model.eval()
    batch = _batch()
    output = model(batch)
    assert model.quadrant_head is not None
    _fused_loss(output, batch).backward(retain_graph=True)
    for parameter in model.quadrant_head.parameters():
        _assert_zero_or_none_gradient(parameter)
    model.zero_grad(set_to_none=True)
    assert output.quadrant_logits is not None
    targets = batch.quadrant_labels.clone()
    targets[~output.sample_valid] = batch.label_ignore_index
    quadrant_loss = class_weighted_cross_entropy(
        output.quadrant_logits,
        targets,
        ignore_index=batch.label_ignore_index,
    )
    quadrant_loss.backward()
    _assert_finite_nonzero_gradient(model.quadrant_head.weight)


def test_real_adamw_step_updates_active_parameters_only() -> None:
    """Perform one finite fused-loss AdamW step on a mixed logical batch."""
    torch.manual_seed(23)
    model = _model(
        independent_quadrant=True,
        unimodal_quadrants=True,
    )
    model.eval()
    batch = _batch(_MIXED)
    scheduler = model.batch_scheduler
    speech = cast(TinySpeechClassifier, scheduler.speech_classifier)
    physiology = cast(
        TinyPhysioClassifier,
        scheduler.physiology_classifier,
    )
    fusion = model.multimodal_fusion
    active = {
        "trunk": cast(nn.Linear, model.classifier_trunk[1]).weight,
        "arousal": model.arousal_head.weight,
        "valence": model.valence_head.weight,
        "speech_projection": cast(nn.Linear, fusion.speech_projection[1]).weight,
        "physio_projection": cast(
            nn.Linear,
            fusion.physiology_projection[1],
        ).weight,
        "correction": cast(nn.Linear, fusion.correction_network[-1]).weight,
        "speech_representation": speech.input_projection.weight,
        "physio_representation": physiology.input_projection.weight,
        "speech_reliability": speech.reliability_head.weight,
        "physio_reliability": physiology.reliability_head.weight,
    }
    inactive = {
        "speech_arousal": speech.arousal_head.weight,
        "speech_valence": speech.valence_head.weight,
        "physio_arousal": physiology.arousal_head.weight,
        "physio_valence": physiology.valence_head.weight,
        "final_quadrant": cast(nn.Linear, model.quadrant_head).weight,
        "speech_quadrant": cast(nn.Linear, speech.quadrant_head).weight,
        "physio_quadrant": cast(nn.Linear, physiology.quadrant_head).weight,
    }
    before = {
        name: parameter.detach().clone()
        for name, parameter in {**active, **inactive}.items()
    }
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1.0e-2,
        weight_decay=0.0,
    )
    optimizer.zero_grad(set_to_none=True)
    output = model(batch)
    loss = _fused_loss(output, batch)
    loss.backward()
    for parameter in active.values():
        _assert_finite_nonzero_gradient(parameter)
    for parameter in inactive.values():
        _assert_zero_or_none_gradient(parameter)
    optimizer.step()
    for name, parameter in active.items():
        assert not torch.equal(parameter, before[name]), name
        assert bool(torch.isfinite(parameter).all())
    for name, parameter in inactive.items():
        assert torch.equal(parameter, before[name]), name
    optimizer.zero_grad(set_to_none=True)
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_core_forward_backward_supports_float_dtypes(
    dtype: torch.dtype,
) -> None:
    """Preserve dtype and finite gradients in float32 and float64."""
    model = _model(dtype=dtype)
    model.eval()
    batch = _batch(dtype=dtype)
    output = model(batch)
    assert output.arousal_logits.dtype == dtype
    assert output.fused_embedding.dtype == dtype
    _fused_loss(output, batch).backward()
    _assert_finite_nonzero_gradient(model.arousal_head.weight)


def test_train_eval_propagation_dropout_and_invalid_stability() -> None:
    """Propagate modes, activate dropout, and keep invalid sentinels stable."""
    torch.manual_seed(41)
    model = _model(dropout=0.6)
    batch = _batch()
    model.train()
    assert model.training
    assert model.batch_scheduler.training
    assert model.batch_scheduler.speech_classifier.training
    assert model.batch_scheduler.physiology_classifier.training
    assert model.multimodal_fusion.training
    train_first = model(batch)
    train_second = model(batch)
    valid = train_first.sample_valid
    assert not torch.equal(
        train_first.arousal_logits[valid],
        train_second.arousal_logits[valid],
    )
    assert torch.equal(
        train_first.arousal_logits[~valid],
        torch.zeros_like(train_first.arousal_logits[~valid]),
    )

    model.eval()
    assert not any(module.training for module in model.modules())
    eval_first = model(batch)
    eval_second = model(batch)
    assert torch.equal(eval_first.arousal_logits, eval_second.arousal_logits)
    assert torch.equal(eval_first.valence_logits, eval_second.valence_logits)
    assert torch.equal(eval_first.sample_valid, eval_second.sample_valid)
    assert torch.equal(
        eval_first.fusion_output.scheduled_outputs.availability.speech_available,
        eval_second.fusion_output.scheduled_outputs.availability.speech_available,
    )


def test_forward_does_not_create_modules_parameters_or_state_keys() -> None:
    """Keep the architecture eager and unchanged across execution."""
    model = _model()
    parameter_ids = tuple(id(parameter) for parameter in model.parameters())
    module_ids = tuple(id(module) for module in model.modules())
    state_keys = tuple(model.state_dict())
    model(_batch())
    assert tuple(id(parameter) for parameter in model.parameters()) == parameter_ids
    assert tuple(id(module) for module in model.modules()) == module_ids
    assert tuple(model.state_dict()) == state_keys


def test_checkpoint_round_trip_preserves_eval_outputs_and_extra_state() -> None:
    """Restore one identical full construction with strict nested contracts."""
    torch.manual_seed(13)
    source = _model(
        classifier_hidden_dim=7,
        dropout=0.2,
        independent_quadrant=True,
        unimodal_quadrants=True,
    )
    source.eval()
    batch = _batch()
    expected = source(batch)
    state = copy.deepcopy(source.state_dict())
    assert set(source.get_extra_state()) == {
        "state_version",
        "fusion_dim",
        "classifier_hidden_dim",
        "dropout",
        "enable_independent_quadrant_head",
        "classification_policy",
        "quadrant_policy",
        "invalid_sample_output_policy",
    }
    restored = _model(
        classifier_hidden_dim=7,
        dropout=0.2,
        independent_quadrant=True,
        unimodal_quadrants=True,
    )
    restored.load_state_dict(state, strict=True)
    restored.eval()
    actual = restored(batch)
    for left, right in (
        (actual.arousal_logits, expected.arousal_logits),
        (actual.valence_logits, expected.valence_logits),
        (actual.quadrant_probabilities, expected.quadrant_probabilities),
        (actual.fused_embedding, expected.fused_embedding),
        (actual.quadrant_logits, expected.quadrant_logits),
    ):
        assert left is not None and right is not None
        assert torch.equal(left, right)


@pytest.mark.parametrize(
    "configuration",
    [
        {"fusion_dim": 6},
        {"classifier_hidden_dim": 6},
        {"dropout": 0.3},
        {"independent_quadrant": True},
    ],
)
def test_checkpoint_rejects_classifier_configuration_mismatch(
    configuration: dict[str, object],
) -> None:
    """Reject architectural and semantic classifier mismatches strictly."""
    source = _model(classifier_hidden_dim=5, dropout=0.0)
    state = copy.deepcopy(source.state_dict())
    arguments: dict[str, object] = {
        "fusion_dim": 5,
        "classifier_hidden_dim": 5,
        "dropout": 0.0,
        "independent_quadrant": False,
    }
    arguments.update(configuration)
    target = _model(
        fusion_dim=cast(int, arguments["fusion_dim"]),
        classifier_hidden_dim=cast(int, arguments["classifier_hidden_dim"]),
        dropout=cast(float, arguments["dropout"]),
        independent_quadrant=cast(bool, arguments["independent_quadrant"]),
    )
    fingerprint = target.get_extra_state().copy()
    with pytest.raises(RuntimeError):
        target.load_state_dict(state, strict=True)
    assert target.get_extra_state() == fingerprint


@pytest.mark.parametrize(
    ("policy", "replacement"),
    [
        ("classification_policy", "unimodal_logits"),
        ("quadrant_policy", "independent"),
        ("invalid_sample_output_policy", "uniform"),
        ("state_version", 999),
    ],
)
def test_checkpoint_rejects_policy_mismatch_without_overwriting_target(
    policy: str,
    replacement: object,
) -> None:
    """Reject same-shape semantic mismatches and retain target construction."""
    source = _model()
    state = copy.deepcopy(source.state_dict())
    extra = cast(dict[str, object], state["_extra_state"])
    extra[policy] = replacement
    target = _model()
    fingerprint = target.get_extra_state().copy()
    with pytest.raises(RuntimeError, match="checkpoint configuration"):
        target.load_state_dict(state, strict=True)
    assert target.get_extra_state() == fingerprint


def test_checkpoint_rejects_nested_fusion_configuration_mismatch() -> None:
    """Keep the fusion module's own semantic fingerprint active when nested."""
    source = _model()
    state = copy.deepcopy(source.state_dict())
    target = MultimodalEmotionClassifier(
        _scheduler(),
        ReliabilityAwareMultimodalFusion(
            3,
            4,
            5,
            dropout=0.0,
            max_logit_correction=1.0,
        ),
        5,
        dropout=0.0,
    )
    classifier_fingerprint = target.get_extra_state().copy()
    fusion_fingerprint = target.multimodal_fusion.get_extra_state().copy()
    with pytest.raises(RuntimeError):
        target.load_state_dict(state, strict=True)
    assert target.get_extra_state() == classifier_fingerprint
    assert target.multimodal_fusion.get_extra_state() == fusion_fingerprint


def test_checkpoint_rejects_nested_scheduler_configuration_mismatch() -> None:
    """Retain strict nested unimodal state shapes and physiology metadata."""
    source = _model()
    state = copy.deepcopy(source.state_dict())
    target = MultimodalEmotionClassifier(
        _scheduler(speech_dim=6),
        ReliabilityAwareMultimodalFusion(6, 4, 5, dropout=0.0),
        5,
        dropout=0.0,
    )
    with pytest.raises(RuntimeError):
        target.load_state_dict(state, strict=True)


def test_state_contains_no_runtime_batch_or_output_objects() -> None:
    """Serialize parameters/configuration without runtime data or local paths."""
    model = _model()
    model(_batch())
    state = model.state_dict()
    serialized = repr(state)
    assert "AlignedMultimodalBatch" not in serialized
    assert "ScheduledModalityOutputs" not in serialized
    assert "ReliabilityAwareFusionOutput" not in serialized
    assert "sample-" not in serialized
    assert ":\\" not in serialized


def test_source_scope_has_no_loss_or_unimodal_prediction_fusion_logic() -> None:
    """Keep stage 12C limited to scheduling, fused embedding, and final heads."""
    source = Path(classifier_module.__file__).read_text(encoding="utf-8")
    forward_source = inspect.getsource(MultimodalEmotionClassifier.forward)
    for forbidden in (
        "cross_entropy",
        "focal_loss",
        "DataLoader",
        "optimizer",
        "training_loop",
        "metric",
        "scatter_compact_rows",
    ):
        assert forbidden not in source
    for forbidden in (
        ".speech.arousal_logits",
        ".physiology.arousal_logits",
        ".speech.valence_logits",
        ".physiology.valence_logits",
        ".modality_weights",
        ".base_gate_scores",
        ".arousal_labels",
        ".valence_labels",
        ".quadrant_labels",
    ):
        assert forbidden not in forward_source
    for prohibited_business_name in (
        "clean_speech",
        "reconstruct_waveform",
        "denoise_output",
        "noise_subtraction",
        "speech_enhancement",
    ):
        assert prohibited_business_name not in source


def test_forward_signature_has_no_labels_or_loss_inputs() -> None:
    """Expose only the logical batch in the prediction API."""
    signature = inspect.signature(MultimodalEmotionClassifier.forward)
    assert tuple(signature.parameters) == ("self", "batch")
