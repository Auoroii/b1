"""Tests for reliability-aware full-batch multimodal feature fusion."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

import emotion_model.multimodal.reliability_fusion as fusion_module
from emotion_model.common import safe_masked_softmax as public_safe_masked_softmax
from emotion_model.multimodal import (
    ReliabilityAwareFusionOutput,
    ReliabilityAwareMultimodalFusion,
    ScheduledModalityOutputs,
)
from tests.test_multimodal_routing import _batch, _scheduler

_MIXED = (
    (True, True),
    (True, False),
    (False, True),
    (False, False),
)


def _scheduled(
    patterns: tuple[tuple[bool, bool], ...] = _MIXED,
    *,
    speech_dim: int = 3,
    physiology_dim: int = 4,
    dtype: torch.dtype = torch.float32,
) -> ScheduledModalityOutputs:
    """Create a finite synthetic scheduler output without real data or models."""
    scheduler = _scheduler(
        speech_dim=speech_dim,
        physiology_dim=physiology_dim,
    ).to(dtype=dtype)
    scheduler.eval()
    return scheduler(_batch(patterns, dtype=dtype))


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


def _replace_inputs_with_leaves(
    scheduled: ScheduledModalityOutputs,
    *,
    speech_scores: Tensor | None = None,
    physiology_scores: Tensor | None = None,
) -> tuple[ScheduledModalityOutputs, dict[str, Tensor]]:
    """Replace only used scattered fields with identifiable leaf tensors."""
    leaves: dict[str, Tensor] = {}
    speech = scheduled.speech
    physiology = scheduled.physiology
    if speech is not None:
        speech_embedding = speech.embedding.detach().clone()
        speech_embedding[speech.sample_valid] = torch.tensor(
            [0.4, -0.7, 1.1],
            dtype=speech_embedding.dtype,
        )[: speech_embedding.shape[1]]
        speech_embedding.requires_grad_(True)
        speech_reliability = (
            speech.reliability.detach().clone()
            if speech_scores is None
            else speech_scores.detach().clone()
        )
        speech_reliability.requires_grad_(True)
        speech = replace(
            speech,
            embedding=speech_embedding,
            reliability=speech_reliability,
        )
        leaves["speech_embedding"] = speech_embedding
        leaves["speech_reliability"] = speech_reliability
    if physiology is not None:
        physiology_embedding = physiology.embedding.detach().clone()
        physiology_embedding[physiology.sample_valid] = torch.tensor(
            [-0.2, 0.6, 1.3, -0.8],
            dtype=physiology_embedding.dtype,
        )[: physiology_embedding.shape[1]]
        physiology_embedding.requires_grad_(True)
        physiology_reliability = (
            physiology.reliability.detach().clone()
            if physiology_scores is None
            else physiology_scores.detach().clone()
        )
        physiology_reliability.requires_grad_(True)
        physiology = replace(
            physiology,
            embedding=physiology_embedding,
            reliability=physiology_reliability,
        )
        leaves["physiology_embedding"] = physiology_embedding
        leaves["physiology_reliability"] = physiology_reliability
    return replace(scheduled, speech=speech, physiology=physiology), leaves


def _mixed_with_known_scores(
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[ScheduledModalityOutputs, dict[str, Tensor]]:
    """Create four modality combinations with fixed interior gate scores."""
    return _replace_inputs_with_leaves(
        _scheduled(dtype=dtype),
        speech_scores=torch.tensor(
            [[0.2], [0.7], [0.0], [0.0]],
            dtype=dtype,
        ),
        physiology_scores=torch.tensor(
            [[0.8], [0.0], [0.6], [0.0]],
            dtype=dtype,
        ),
    )


def _assert_zero_or_none_gradient(parameter: Tensor) -> None:
    """Require an absent path to have no gradient signal."""
    if parameter.grad is not None:
        assert torch.equal(parameter.grad, torch.zeros_like(parameter.grad))


def _assert_finite_nonzero_gradient(parameter: Tensor) -> None:
    """Require a parameter to receive a real finite gradient signal."""
    assert parameter.grad is not None
    assert bool(torch.isfinite(parameter.grad).all())
    assert bool(torch.count_nonzero(parameter.grad))


def test_constructor_registers_independent_eager_blocks_and_default_config() -> None:
    """Build independent projections and a zero-initialized correction head."""
    module = ReliabilityAwareMultimodalFusion(3, 4, 5)
    assert module.correction_hidden_dim == 5
    assert dict(module.named_children()) == {
        "speech_projection": module.speech_projection,
        "physiology_projection": module.physiology_projection,
        "correction_network": module.correction_network,
    }
    assert not any(isinstance(child, nn.BatchNorm1d) for child in module.modules())
    speech_linear = cast(nn.Linear, module.speech_projection[1])
    physiology_linear = cast(nn.Linear, module.physiology_projection[1])
    assert speech_linear.weight.data_ptr() != physiology_linear.weight.data_ptr()
    correction_head = cast(nn.Linear, module.correction_network[-1])
    assert torch.equal(correction_head.weight, torch.zeros_like(correction_head.weight))
    assert torch.equal(correction_head.bias, torch.zeros_like(correction_head.bias))


def test_constructor_custom_hidden_and_scalar_inputs_use_identity() -> None:
    """Honor a custom MLP width and avoid LayerNorm(1) scalar erasure."""
    module = ReliabilityAwareMultimodalFusion(
        1,
        1,
        3,
        correction_hidden_dim=7,
        dropout=0.0,
    )
    assert module.correction_hidden_dim == 7
    assert isinstance(module.speech_projection[0], nn.Identity)
    assert isinstance(module.physiology_projection[0], nn.Identity)
    assert cast(nn.Linear, module.correction_network[1]).out_features == 7


@pytest.mark.parametrize(
    ("arguments", "error_type"),
    [
        ((0, 4, 5), ValueError),
        ((True, 4, 5), TypeError),
        ((3, 0, 5), ValueError),
        ((3, 4, 0), ValueError),
    ],
)
def test_constructor_rejects_invalid_required_dimensions(
    arguments: tuple[object, object, object],
    error_type: type[Exception],
) -> None:
    """Reject non-positive and boolean required dimensions."""
    with pytest.raises(error_type):
        ReliabilityAwareMultimodalFusion(*arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("keywords", "error_type"),
    [
        ({"correction_hidden_dim": 0}, ValueError),
        ({"correction_hidden_dim": True}, TypeError),
        ({"dropout": -0.1}, ValueError),
        ({"dropout": 1.0}, ValueError),
        ({"dropout": float("nan")}, ValueError),
        ({"max_logit_correction": 0.0}, ValueError),
        ({"max_logit_correction": float("inf")}, ValueError),
        ({"gate_epsilon": 0.0}, ValueError),
        ({"gate_epsilon": 1.0}, ValueError),
        ({"gate_epsilon": True}, TypeError),
    ],
)
def test_constructor_rejects_invalid_optional_configuration(
    keywords: dict[str, object],
    error_type: type[Exception],
) -> None:
    """Reject invalid hidden width, dropout, correction bound, and epsilon."""
    with pytest.raises(error_type):
        ReliabilityAwareMultimodalFusion(3, 4, 5, **keywords)  # type: ignore[arg-type]


def test_forward_mixed_batch_shapes_order_weights_and_identity() -> None:
    """Validate fixed modality order and every dual/unimodal/neither row."""
    scheduled, _ = _mixed_with_known_scores()
    module = ReliabilityAwareMultimodalFusion(3, 4, 5, dropout=0.0)
    module.eval()
    output = module(scheduled)

    assert isinstance(output, ReliabilityAwareFusionOutput)
    assert output.scheduled_outputs is scheduled
    assert output.availability is scheduled.availability
    assert output.fused_embedding.shape == (4, 5)
    assert output.projected_speech_embedding.shape == (4, 5)
    assert output.projected_physiology_embedding.shape == (4, 5)
    assert torch.equal(
        output.base_gate_scores,
        torch.tensor(
            [[0.2, 0.8], [0.7, 0.0], [0.0, 0.6], [0.0, 0.0]]
        ),
    )
    assert torch.equal(
        output.sample_valid,
        torch.tensor([True, True, True, False]),
    )
    torch.testing.assert_close(
        output.modality_weights,
        torch.tensor(
            [[0.2, 0.8], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]
        ),
    )
    assert torch.equal(
        output.learned_logit_corrections,
        torch.zeros_like(output.learned_logit_corrections),
    )
    torch.testing.assert_close(
        output.fused_embedding[0],
        0.2 * output.projected_speech_embedding[0]
        + 0.8 * output.projected_physiology_embedding[0],
    )
    torch.testing.assert_close(
        output.fused_embedding[1],
        output.projected_speech_embedding[1],
    )
    torch.testing.assert_close(
        output.fused_embedding[2],
        output.projected_physiology_embedding[2],
    )
    assert not bool(output.fused_embedding[3].any())
    assert not bool(output.projected_speech_embedding[2:].any())
    assert not bool(output.projected_physiology_embedding[[1, 3]].any())


@pytest.mark.parametrize(
    ("patterns", "expected_weights"),
    [
        (((True, False), (True, False)), [[1.0, 0.0], [1.0, 0.0]]),
        (((False, True), (False, True)), [[0.0, 1.0], [0.0, 1.0]]),
        (((False, False), (False, False)), [[0.0, 0.0], [0.0, 0.0]]),
    ],
)
def test_whole_batch_missing_modalities_are_safe(
    patterns: tuple[tuple[bool, bool], ...],
    expected_weights: list[list[float]],
) -> None:
    """Create internal zeros without fabricating scattered predictions."""
    scheduled = _scheduled(patterns)
    module = ReliabilityAwareMultimodalFusion(3, 4, 5, dropout=0.0)
    output = module(scheduled)
    assert torch.equal(
        output.modality_weights,
        torch.tensor(expected_weights),
    )
    if scheduled.speech is None:
        assert not bool(output.projected_speech_embedding.any())
    if scheduled.physiology is None:
        assert not bool(output.projected_physiology_embedding.any())
    if not bool(output.sample_valid.any()):
        assert not bool(output.fused_embedding.any())
        assert not bool(output.base_gate_scores.any())
        assert not bool(output.learned_logit_corrections.any())
    output.fused_embedding.sum().backward()
    for parameter in module.parameters():
        if parameter.grad is not None:
            assert bool(torch.isfinite(parameter.grad).all())


def test_all_neither_backward_has_only_zero_or_absent_parameter_gradients() -> None:
    """Keep the all-missing graph differentiable without invented anchors."""
    module = ReliabilityAwareMultimodalFusion(3, 4, 5)
    output = module(_scheduled(((False, False), (False, False))))
    assert output.fused_embedding.requires_grad
    output.fused_embedding.sum().backward()
    for parameter in module.parameters():
        _assert_zero_or_none_gradient(parameter)


def test_controlled_scalar_projection_and_weighted_sum_manual_reference() -> None:
    """Verify projections, GELU, base normalization, and fusion independently."""
    scheduled = _scheduled(speech_dim=1, physiology_dim=1)
    assert scheduled.speech is not None
    assert scheduled.physiology is not None
    speech_embedding = torch.tensor([[2.0], [3.0], [0.0], [0.0]])
    physiology_embedding = torch.tensor([[4.0], [0.0], [5.0], [0.0]])
    speech_reliability = torch.tensor([[0.25], [0.9], [0.0], [0.0]])
    physiology_reliability = torch.tensor([[0.75], [0.0], [0.6], [0.0]])
    scheduled = replace(
        scheduled,
        speech=replace(
            scheduled.speech,
            embedding=speech_embedding,
            reliability=speech_reliability,
        ),
        physiology=replace(
            scheduled.physiology,
            embedding=physiology_embedding,
            reliability=physiology_reliability,
        ),
    )
    module = ReliabilityAwareMultimodalFusion(1, 1, 2, dropout=0.0)
    module.eval()
    speech_linear = cast(nn.Linear, module.speech_projection[1])
    physiology_linear = cast(nn.Linear, module.physiology_projection[1])
    with torch.no_grad():
        speech_linear.weight.copy_(torch.tensor([[1.0], [-0.5]]))
        speech_linear.bias.copy_(torch.tensor([0.2, 0.3]))
        physiology_linear.weight.copy_(torch.tensor([[0.5], [1.5]]))
        physiology_linear.bias.copy_(torch.tensor([-0.4, 0.1]))

    output = module(scheduled)
    expected_speech = F.gelu(speech_embedding @ speech_linear.weight.T + speech_linear.bias)
    expected_physiology = F.gelu(
        physiology_embedding @ physiology_linear.weight.T
        + physiology_linear.bias
    )
    expected_speech[2:] = 0
    expected_physiology[[1, 3]] = 0
    expected_weights = torch.tensor(
        [[0.25, 0.75], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]
    )
    expected_fused = (
        expected_weights[:, 0:1] * expected_speech
        + expected_weights[:, 1:2] * expected_physiology
    )
    torch.testing.assert_close(output.projected_speech_embedding, expected_speech)
    torch.testing.assert_close(
        output.projected_physiology_embedding,
        expected_physiology,
    )
    torch.testing.assert_close(output.modality_weights, expected_weights)
    torch.testing.assert_close(output.fused_embedding, expected_fused)


def test_projection_and_correction_context_use_exact_public_inputs() -> None:
    """Capture the correction context without consulting gates or predictions."""
    scheduled, _ = _mixed_with_known_scores()
    module = ReliabilityAwareMultimodalFusion(3, 4, 5, dropout=0.0)
    module.eval()
    captured: list[Tensor] = []

    def capture_context(
        _module: nn.Module,
        arguments: tuple[Tensor, ...],
    ) -> None:
        captured.append(arguments[0].detach().clone())

    handle = module.correction_network[0].register_forward_pre_hook(capture_context)
    output = module(scheduled)
    handle.remove()
    expected_context = torch.cat(
        (
            output.projected_speech_embedding,
            output.projected_physiology_embedding,
            torch.tensor(
                [[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]
            ),
        ),
        dim=1,
    )
    assert len(captured) == 1
    torch.testing.assert_close(captured[0], expected_context)


def test_projectors_receive_only_corresponding_sanitized_embeddings() -> None:
    """Capture each projector input independently in fixed full-batch order."""
    scheduled, _ = _mixed_with_known_scores()
    assert scheduled.speech is not None
    assert scheduled.physiology is not None
    module = ReliabilityAwareMultimodalFusion(3, 4, 5, dropout=0.0)
    module.eval()
    speech_inputs: list[Tensor] = []
    physiology_inputs: list[Tensor] = []

    def capture_speech(
        _module: nn.Module,
        arguments: tuple[Tensor, ...],
    ) -> None:
        speech_inputs.append(arguments[0].detach().clone())

    def capture_physiology(
        _module: nn.Module,
        arguments: tuple[Tensor, ...],
    ) -> None:
        physiology_inputs.append(arguments[0].detach().clone())

    speech_handle = module.speech_projection.register_forward_pre_hook(
        capture_speech
    )
    physiology_handle = module.physiology_projection.register_forward_pre_hook(
        capture_physiology
    )
    module(scheduled)
    speech_handle.remove()
    physiology_handle.remove()
    assert len(speech_inputs) == 1
    assert len(physiology_inputs) == 1
    torch.testing.assert_close(speech_inputs[0], scheduled.speech.embedding)
    torch.testing.assert_close(
        physiology_inputs[0],
        scheduled.physiology.embedding,
    )


def test_public_safe_masked_softmax_is_called_over_fixed_modality_dimension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spy on the common safe softmax boundary and its `[speech, physio]` mask."""
    calls: list[tuple[Tensor, Tensor, int]] = []

    def spy(logits: Tensor, valid_mask: Tensor, dim: int = -1) -> Tensor:
        calls.append(
            (
                logits.detach().clone(),
                valid_mask.detach().clone(),
                dim,
            )
        )
        return public_safe_masked_softmax(logits, valid_mask, dim=dim)

    monkeypatch.setattr(fusion_module, "safe_masked_softmax", spy)
    output = ReliabilityAwareMultimodalFusion(3, 4, 5, dropout=0.0)(
        _scheduled()
    )
    assert len(calls) == 1
    logits, mask, dim = calls[0]
    assert logits.shape == (4, 2)
    assert dim == 1
    assert torch.equal(
        mask,
        torch.tensor(
            [
                [True, True],
                [True, False],
                [False, True],
                [False, False],
            ]
        ),
    )
    assert torch.equal(
        output.modality_weights[~mask],
        torch.zeros_like(output.modality_weights[~mask]),
    )


def test_correction_is_independent_of_base_scores_and_scores_are_monotonic() -> None:
    """Change only base masses while corrections remain exactly unchanged."""
    base = _scheduled(((True, True),), dtype=torch.float64)
    low_speech, _ = _replace_inputs_with_leaves(
        base,
        speech_scores=torch.tensor([[0.1]], dtype=torch.float64),
        physiology_scores=torch.tensor([[0.7]], dtype=torch.float64),
    )
    high_speech, _ = _replace_inputs_with_leaves(
        base,
        speech_scores=torch.tensor([[0.6]], dtype=torch.float64),
        physiology_scores=torch.tensor([[0.7]], dtype=torch.float64),
    )
    high_physiology, _ = _replace_inputs_with_leaves(
        base,
        speech_scores=torch.tensor([[0.1]], dtype=torch.float64),
        physiology_scores=torch.tensor([[0.95]], dtype=torch.float64),
    )
    module = ReliabilityAwareMultimodalFusion(3, 4, 5, dropout=0.0).double()
    correction_head = cast(nn.Linear, module.correction_network[-1])
    with torch.no_grad():
        correction_head.weight.fill_(0.03)
        correction_head.bias.copy_(torch.tensor([0.2, -0.1], dtype=torch.float64))
    module.eval()
    low = module(low_speech)
    speech_high = module(high_speech)
    physiology_high = module(high_physiology)
    torch.testing.assert_close(
        low.learned_logit_corrections,
        speech_high.learned_logit_corrections,
    )
    torch.testing.assert_close(
        low.learned_logit_corrections,
        physiology_high.learned_logit_corrections,
    )
    assert speech_high.modality_weights[0, 0] >= low.modality_weights[0, 0]
    assert physiology_high.modality_weights[0, 1] >= low.modality_weights[0, 1]


@pytest.mark.parametrize(
    ("speech_score", "physiology_score", "expected"),
    [
        (0.0, 0.0, (0.5, 0.5)),
        (0.0, 1.0, (1.0e-4 / 1.0001, 1.0 / 1.0001)),
        (1.0, 0.0, (1.0 / 1.0001, 1.0e-4 / 1.0001)),
        (0.3, 0.9, (0.25, 0.75)),
    ],
)
def test_zero_correction_weights_match_log_gate_mass_reference(
    speech_score: float,
    physiology_score: float,
    expected: tuple[float, float],
) -> None:
    """Check epsilon-protected positive-mass normalization at score boundaries."""
    scheduled = _scheduled(((True, True),), dtype=torch.float64)
    scheduled, _ = _replace_inputs_with_leaves(
        scheduled,
        speech_scores=torch.tensor([[speech_score]], dtype=torch.float64),
        physiology_scores=torch.tensor([[physiology_score]], dtype=torch.float64),
    )
    module = ReliabilityAwareMultimodalFusion(
        3,
        4,
        5,
        dropout=0.0,
        gate_epsilon=1.0e-4,
    ).double()
    output = module(scheduled)
    assert output.base_gate_scores[0, 0] == speech_score
    assert output.base_gate_scores[0, 1] == physiology_score
    torch.testing.assert_close(
        output.modality_weights[0],
        torch.tensor(expected, dtype=torch.float64),
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    assert bool(torch.isfinite(output.modality_weights).all())


def test_bounded_correction_uses_tanh_and_masks_unavailable_entries() -> None:
    """Saturate raw corrections while retaining a strict finite bound."""
    module = ReliabilityAwareMultimodalFusion(
        3,
        4,
        5,
        dropout=0.0,
        max_logit_correction=1.25,
    )
    correction_head = cast(nn.Linear, module.correction_network[-1])
    with torch.no_grad():
        correction_head.bias.copy_(torch.tensor([100.0, -100.0]))
    output = module(_scheduled())
    assert bool((output.learned_logit_corrections.abs() <= 1.25).all())
    assert output.learned_logit_corrections[0, 0] > 1.24
    assert output.learned_logit_corrections[0, 1] < -1.24
    assert output.learned_logit_corrections[1, 1] == 0
    assert output.learned_logit_corrections[2, 0] == 0
    assert not bool(output.learned_logit_corrections[3].any())


def test_fusion_ignores_classifier_logits_and_probabilities() -> None:
    """Poison unused prediction fields without changing a valid fusion result."""
    scheduled, _ = _mixed_with_known_scores()
    module = ReliabilityAwareMultimodalFusion(3, 4, 5, dropout=0.0)
    module.eval()
    expected = module(scheduled)
    assert scheduled.speech is not None
    poisoned_logits = torch.full_like(
        scheduled.speech.arousal_logits,
        float("nan"),
    )
    poisoned_speech = _unsafe_copy(
        scheduled.speech,
        arousal_logits=poisoned_logits,
    )
    poisoned_scheduled = _unsafe_copy(scheduled, speech=poisoned_speech)
    actual = module(poisoned_scheduled)
    torch.testing.assert_close(actual.fused_embedding, expected.fused_embedding)
    torch.testing.assert_close(actual.modality_weights, expected.modality_weights)


def test_forward_rejects_wrong_type_and_empty_batch_before_nested_access() -> None:
    """Reject invalid top-level inputs and an impossible zero-size batch."""
    module = ReliabilityAwareMultimodalFusion(3, 4, 5)
    with pytest.raises(TypeError, match="ScheduledModalityOutputs.*object"):
        module(object())  # type: ignore[arg-type]

    scheduled = _scheduled()
    empty_batch = object.__new__(type(scheduled.batch))
    object.__setattr__(empty_batch, "records", ())
    empty_scheduled = _unsafe_copy(scheduled, batch=empty_batch)
    with pytest.raises(RuntimeError, match="B > 0"):
        module(empty_scheduled)


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("speech_present_when_unavailable", "speech prediction must be None"),
        ("speech_missing_when_available", "speech prediction must be"),
        ("physiology_present_when_unavailable", "physiology prediction must be None"),
        ("physiology_missing_when_available", "physiology prediction must be"),
    ],
)
def test_forward_rejects_prediction_presence_contradictions(
    kind: str,
    message: str,
) -> None:
    """Require scattered prediction presence to match full availability."""
    mixed = _scheduled()
    if kind == "speech_present_when_unavailable":
        target = _scheduled(((False, False),))
        malformed = _unsafe_copy(target, speech=mixed.speech)
    elif kind == "speech_missing_when_available":
        malformed = _unsafe_copy(_scheduled(((True, False),)), speech=None)
    elif kind == "physiology_present_when_unavailable":
        target = _scheduled(((False, False),))
        malformed = _unsafe_copy(target, physiology=mixed.physiology)
    else:
        malformed = _unsafe_copy(_scheduled(((False, True),)), physiology=None)
    with pytest.raises(RuntimeError, match=message):
        ReliabilityAwareMultimodalFusion(3, 4, 5)(malformed)


@pytest.mark.parametrize(
    ("field_name", "value_factory", "message"),
    [
        (
            "sample_valid",
            lambda prediction: torch.tensor([True, False, False, False]),
            "sample_valid",
        ),
        (
            "sample_valid",
            lambda prediction: torch.ones(4),
            "sample_valid",
        ),
        (
            "embedding",
            lambda prediction: torch.zeros((4, 2)),
            "embedding",
        ),
        (
            "reliability",
            lambda prediction: torch.zeros((4, 2)),
            "reliability",
        ),
        (
            "reliability",
            lambda prediction: torch.tensor([[1.2], [0.4], [0.0], [0.0]]),
            "reliability",
        ),
        (
            "embedding",
            lambda prediction: torch.full_like(
                prediction.embedding,
                float("nan"),
            ),
            "finite",
        ),
        (
            "embedding",
            lambda prediction: prediction.embedding.double(),
            "dtype/device",
        ),
        (
            "embedding",
            lambda prediction: torch.empty(
                prediction.embedding.shape,
                dtype=prediction.embedding.dtype,
                device="meta",
            ),
            "dtype/device",
        ),
    ],
)
def test_forward_rejects_malformed_used_speech_fields(
    field_name: str,
    value_factory: Any,
    message: str,
) -> None:
    """Validate only fusion-used prediction fields with clear context."""
    scheduled = _scheduled()
    assert scheduled.speech is not None
    malformed_speech = _unsafe_copy(
        scheduled.speech,
        **{field_name: value_factory(scheduled.speech)},
    )
    malformed = _unsafe_copy(scheduled, speech=malformed_speech)
    with pytest.raises(RuntimeError, match=f"speech.*{message}"):
        ReliabilityAwareMultimodalFusion(3, 4, 5)(malformed)


@pytest.mark.parametrize("field_name", ["embedding", "reliability"])
def test_forward_rejects_nonzero_unavailable_used_fields(field_name: str) -> None:
    """Prevent projection bias or stale values from representing missing rows."""
    scheduled = _scheduled()
    assert scheduled.speech is not None
    value = getattr(scheduled.speech, field_name).clone()
    value[2] = 1
    malformed_speech = _unsafe_copy(scheduled.speech, **{field_name: value})
    malformed = _unsafe_copy(scheduled, speech=malformed_speech)
    with pytest.raises(RuntimeError, match="unavailable"):
        ReliabilityAwareMultimodalFusion(3, 4, 5)(malformed)


@pytest.mark.parametrize(
    ("field_name", "wrong_value", "message"),
    [
        ("embedding", torch.zeros((4, 3)), "embedding"),
        ("reliability", torch.zeros((4, 2)), "reliability"),
    ],
)
def test_forward_rejects_malformed_used_physiology_fields(
    field_name: str,
    wrong_value: Tensor,
    message: str,
) -> None:
    """Apply the same strict used-field contract to physiology outputs."""
    scheduled = _scheduled()
    assert scheduled.physiology is not None
    malformed_physiology = _unsafe_copy(
        scheduled.physiology,
        **{field_name: wrong_value},
    )
    malformed = _unsafe_copy(
        scheduled,
        physiology=malformed_physiology,
    )
    with pytest.raises(RuntimeError, match=f"physiology.*{message}"):
        ReliabilityAwareMultimodalFusion(3, 4, 5)(malformed)


def test_input_objects_are_unchanged_and_output_uses_new_tensors() -> None:
    """Preserve scheduler outputs while returning independent fusion tensors."""
    scheduled, _ = _mixed_with_known_scores()
    assert scheduled.speech is not None
    assert scheduled.physiology is not None
    speech_before = scheduled.speech.embedding.detach().clone()
    physiology_before = scheduled.physiology.embedding.detach().clone()
    reliability_before = scheduled.speech.reliability.detach().clone()
    availability_before = scheduled.availability.speech_available.clone()
    output = ReliabilityAwareMultimodalFusion(3, 4, 5)(scheduled)
    assert output.scheduled_outputs is scheduled
    assert output.availability is scheduled.availability
    assert torch.equal(scheduled.speech.embedding.detach(), speech_before)
    assert torch.equal(scheduled.physiology.embedding.detach(), physiology_before)
    assert torch.equal(scheduled.speech.reliability.detach(), reliability_before)
    assert torch.equal(
        scheduled.availability.speech_available,
        availability_before,
    )
    assert (
        output.projected_speech_embedding.data_ptr()
        != scheduled.speech.embedding.data_ptr()
    )
    speech_after = scheduled.speech.embedding.detach().clone()
    reliability_after = scheduled.physiology.reliability.detach().clone()
    output.projected_speech_embedding[0, 0] = 99
    output.modality_weights[0, 0] = 0
    assert torch.equal(scheduled.speech.embedding.detach(), speech_after)
    assert torch.equal(
        scheduled.physiology.reliability.detach(),
        reliability_after,
    )


def test_forward_rejects_internally_mixed_parameter_precision() -> None:
    """Reject partial module dtype conversion before invoking a child layer."""
    module = ReliabilityAwareMultimodalFusion(3, 4, 5)
    module.physiology_projection.double()
    with pytest.raises(RuntimeError, match="parameters.*dtype/device"):
        module(_scheduled())


def test_dual_modality_initial_and_full_correction_gradient_behavior() -> None:
    """Verify zero-head first-step gradients then the complete correction path."""
    scheduled, leaves = _mixed_with_known_scores()
    module = ReliabilityAwareMultimodalFusion(3, 4, 5, dropout=0.0)
    module.eval()
    output = module(scheduled)
    loss_weights = torch.tensor([1.0, -0.4, 0.8, 0.2, -0.7])
    (output.fused_embedding[0] * loss_weights).sum().backward()

    speech_linear = cast(nn.Linear, module.speech_projection[1])
    physiology_linear = cast(nn.Linear, module.physiology_projection[1])
    correction_early = cast(nn.Linear, module.correction_network[1])
    correction_head = cast(nn.Linear, module.correction_network[-1])
    _assert_finite_nonzero_gradient(speech_linear.weight)
    _assert_finite_nonzero_gradient(physiology_linear.weight)
    _assert_finite_nonzero_gradient(correction_head.weight)
    _assert_zero_or_none_gradient(correction_early.weight)
    _assert_finite_nonzero_gradient(leaves["speech_embedding"])
    _assert_finite_nonzero_gradient(leaves["physiology_embedding"])
    _assert_finite_nonzero_gradient(leaves["speech_reliability"])
    _assert_finite_nonzero_gradient(leaves["physiology_reliability"])

    module.zero_grad(set_to_none=True)
    for leaf in leaves.values():
        leaf.grad = None
    with torch.no_grad():
        correction_head.weight.fill_(0.05)
        correction_head.bias.copy_(torch.tensor([0.08, -0.03]))
    output = module(scheduled)
    (output.fused_embedding[0] * loss_weights).sum().backward()
    _assert_finite_nonzero_gradient(correction_early.weight)
    _assert_finite_nonzero_gradient(leaves["speech_embedding"])
    _assert_finite_nonzero_gradient(leaves["physiology_embedding"])
    _assert_finite_nonzero_gradient(leaves["speech_reliability"])
    _assert_finite_nonzero_gradient(leaves["physiology_reliability"])


def test_dual_modality_gate_gradients_reach_both_routed_reliability_heads() -> None:
    """Backpropagate base-score gradients through both compact classifiers."""
    scheduler = _scheduler()
    scheduler.eval()
    scheduled = scheduler(_batch(((True, True),)))
    module = ReliabilityAwareMultimodalFusion(3, 4, 5, dropout=0.0)
    module.eval()
    output = module(scheduled)
    loss_weights = torch.tensor([1.0, -0.5, 0.7, -0.2, 0.9])
    (output.fused_embedding[0] * loss_weights).sum().backward()

    speech_reliability_head = cast(
        nn.Linear,
        scheduler.speech_classifier.reliability_head,
    )
    physiology_reliability_head = cast(
        nn.Linear,
        scheduler.physiology_classifier.reliability_head,
    )
    _assert_finite_nonzero_gradient(speech_reliability_head.weight)
    _assert_finite_nonzero_gradient(physiology_reliability_head.weight)


@pytest.mark.parametrize("modality", ["speech", "physiology"])
def test_single_modality_gradient_boundaries(modality: str) -> None:
    """Keep single-modality gates/corrections irrelevant to fused features."""
    patterns = ((True, False),) if modality == "speech" else ((False, True),)
    scheduled = _scheduled(patterns)
    scheduled, leaves = _replace_inputs_with_leaves(scheduled)
    module = ReliabilityAwareMultimodalFusion(3, 4, 5, dropout=0.0)
    module.eval()
    correction_head = cast(nn.Linear, module.correction_network[-1])
    with torch.no_grad():
        correction_head.weight.fill_(0.07)
        correction_head.bias.copy_(torch.tensor([0.09, -0.04]))
    output = module(scheduled)
    output.fused_embedding.sum().backward()
    _assert_zero_or_none_gradient(correction_head.weight)
    _assert_zero_or_none_gradient(
        cast(nn.Linear, module.correction_network[1]).weight
    )
    if modality == "speech":
        _assert_finite_nonzero_gradient(
            cast(nn.Linear, module.speech_projection[1]).weight
        )
        _assert_zero_or_none_gradient(
            cast(nn.Linear, module.physiology_projection[1]).weight
        )
        _assert_finite_nonzero_gradient(leaves["speech_embedding"])
        _assert_zero_or_none_gradient(leaves["speech_reliability"])
    else:
        _assert_finite_nonzero_gradient(
            cast(nn.Linear, module.physiology_projection[1]).weight
        )
        _assert_zero_or_none_gradient(
            cast(nn.Linear, module.speech_projection[1]).weight
        )
        _assert_finite_nonzero_gradient(leaves["physiology_embedding"])
        _assert_zero_or_none_gradient(leaves["physiology_reliability"])


def test_train_eval_dropout_determinism_and_state_stability() -> None:
    """Use standard mode propagation without changing structure or metadata."""
    torch.manual_seed(19)
    scheduled, _ = _mixed_with_known_scores()
    module = ReliabilityAwareMultimodalFusion(3, 4, 5, dropout=0.5)
    parameter_ids = tuple(id(parameter) for parameter in module.parameters())
    state_keys = tuple(module.state_dict())
    module.train()
    train_outputs = [module(scheduled) for _ in range(4)]
    assert module.speech_projection[-1].training
    assert module.physiology_projection[-1].training
    assert module.correction_network[-2].training
    assert any(
        not torch.equal(
            train_outputs[0].fused_embedding,
            output.fused_embedding,
        )
        for output in train_outputs[1:]
    )
    for output in train_outputs:
        assert not bool(output.fused_embedding[3].any())
        assert torch.equal(
            output.sample_valid,
            train_outputs[0].sample_valid,
        )
        assert torch.equal(
            output.base_gate_scores,
            train_outputs[0].base_gate_scores,
        )

    module.eval()
    first = module(scheduled)
    second = module(scheduled)
    torch.testing.assert_close(first.fused_embedding, second.fused_embedding)
    torch.testing.assert_close(first.modality_weights, second.modality_weights)
    assert tuple(id(parameter) for parameter in module.parameters()) == parameter_ids
    assert tuple(module.state_dict()) == state_keys


def test_checkpoint_round_trip_and_state_content() -> None:
    """Restore identical construction without serializing runtime tensors."""
    torch.manual_seed(23)
    source = ReliabilityAwareMultimodalFusion(
        3,
        4,
        5,
        correction_hidden_dim=6,
        dropout=0.2,
        max_logit_correction=1.7,
        gate_epsilon=0.02,
    )
    source.eval()
    scheduled, _ = _mixed_with_known_scores()
    expected = source(scheduled)
    state = source.state_dict()
    forbidden = (
        "batch",
        "classifier",
        "availability",
        "embedding",
        "score",
        "weight_output",
        "absolute_path",
    )
    assert not any(
        token in key
        for key in state
        for token in forbidden
        if token != "embedding"
    )
    restored = ReliabilityAwareMultimodalFusion(
        3,
        4,
        5,
        correction_hidden_dim=6,
        dropout=0.2,
        max_logit_correction=1.7,
        gate_epsilon=0.02,
    )
    restored.load_state_dict(state, strict=True)
    restored.eval()
    actual = restored(scheduled)
    torch.testing.assert_close(expected.fused_embedding, actual.fused_embedding)
    torch.testing.assert_close(expected.modality_weights, actual.modality_weights)


@pytest.mark.parametrize(
    "target",
    [
        ReliabilityAwareMultimodalFusion(2, 4, 5),
        ReliabilityAwareMultimodalFusion(3, 5, 5),
        ReliabilityAwareMultimodalFusion(3, 4, 6),
        ReliabilityAwareMultimodalFusion(3, 4, 5, correction_hidden_dim=7),
        ReliabilityAwareMultimodalFusion(3, 4, 5, dropout=0.2),
        ReliabilityAwareMultimodalFusion(3, 4, 5, max_logit_correction=1.0),
        ReliabilityAwareMultimodalFusion(3, 4, 5, gate_epsilon=0.02),
    ],
)
def test_checkpoint_rejects_incompatible_constructor_fingerprints(
    target: ReliabilityAwareMultimodalFusion,
) -> None:
    """Reject every public architecture/numeric configuration mismatch."""
    source = ReliabilityAwareMultimodalFusion(3, 4, 5)
    fingerprint = target.get_extra_state()
    with pytest.raises(RuntimeError):
        target.load_state_dict(source.state_dict(), strict=True)
    assert target.get_extra_state() == fingerprint


@pytest.mark.parametrize(
    ("field_name", "wrong_value"),
    [
        ("modality_order", ("physiology", "speech")),
        ("base_gate_policy", "binary_logit"),
        ("correction_policy", "reads_base_scores"),
        ("missing_policy", "ordinary_softmax"),
        ("state_version", 999),
    ],
)
def test_checkpoint_rejects_corrupted_semantic_policy(
    field_name: str,
    wrong_value: object,
) -> None:
    """Reject same-shape checkpoints with incompatible semantic policies."""
    source = ReliabilityAwareMultimodalFusion(3, 4, 5)
    state = source.state_dict()
    extra_state = dict(cast(dict[str, object], state["_extra_state"]))
    extra_state[field_name] = wrong_value
    state["_extra_state"] = extra_state
    target = ReliabilityAwareMultimodalFusion(3, 4, 5)
    fingerprint = target.get_extra_state()
    with pytest.raises(RuntimeError, match="configuration"):
        target.load_state_dict(state, strict=True)
    assert target.get_extra_state() == fingerprint


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_float32_and_float64_core_paths(dtype: torch.dtype) -> None:
    """Preserve configured precision through scores, weights, and fusion."""
    scheduled, _ = _mixed_with_known_scores(dtype=dtype)
    module = ReliabilityAwareMultimodalFusion(3, 4, 5, dropout=0.0).to(
        dtype=dtype
    )
    output = module(scheduled)
    assert output.fused_embedding.dtype == dtype
    assert output.base_gate_scores.dtype == dtype
    assert output.modality_weights.dtype == dtype
    assert bool(torch.isfinite(output.fused_embedding).all())


def test_output_is_frozen_and_rejects_inconsistent_direct_construction() -> None:
    """Protect output references and validate the public weighted-sum contract."""
    output = ReliabilityAwareMultimodalFusion(3, 4, 5)(_scheduled())
    with pytest.raises(FrozenInstanceError):
        output.sample_valid = torch.zeros(4, dtype=torch.bool)  # type: ignore[misc]
    with pytest.raises(ValueError, match="weighted sum"):
        replace(output, fused_embedding=torch.ones_like(output.fused_embedding))


def test_scope_has_no_classifier_loss_data_scheduler_or_enhancement_logic() -> None:
    """Keep stage 12B limited to reliability-aware feature fusion."""
    source = (
        Path(fusion_module.__file__).read_text(encoding="utf-8")
        if fusion_module.__file__ is not None
        else ""
    )
    forbidden = (
        "arousal_logits",
        "valence_logits",
        "quadrant_logits",
        "cross_entropy",
        "optimizer",
        "backward(",
        "DataLoader",
        "Dataset",
        "collate",
        "MultimodalBatchScheduler(",
        "speech_classifier(",
        "physiology_classifier(",
        "fused_probabilities",
        "clean_speech",
        "reconstruct_waveform",
        "denoise_output",
        "noise_subtraction",
        "speech_enhancement",
        "BatchNorm",
    )
    assert not any(term in source for term in forbidden)
