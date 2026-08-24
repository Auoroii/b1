"""CPU tests for physiology reliability and learned gate estimation."""

import inspect
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
import torch
from torch import Tensor, nn

import emotion_model.physiology.reliability_estimator as reliability_module
from emotion_model.common import masked_mean_std
from emotion_model.physiology import (
    PhysioReliabilityEstimator,
    PhysioReliabilityOutput,
)


def _module(
    *,
    temporal_dim: int = 4,
    quality_feature_dim: int | None = None,
    hidden_dim: int | None = 5,
    dropout: float = 0.0,
    max_logit_correction: float = 2.0,
    prior_epsilon: float = 1e-4,
) -> PhysioReliabilityEstimator:
    """Construct a compact deterministic estimator."""
    torch.manual_seed(961)
    return PhysioReliabilityEstimator(
        temporal_dim,
        quality_feature_dim=quality_feature_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        max_logit_correction=max_logit_correction,
        prior_epsilon=prior_epsilon,
    )


def _inputs() -> tuple[Tensor, Tensor, Tensor]:
    """Return sequence, valid mask, and observable coverage with one missing row."""
    sequence = torch.arange(32, dtype=torch.float32).reshape(2, 4, 4) / 10
    mask = torch.tensor(
        [
            [True, True, False, True],
            [False, False, False, False],
        ]
    )
    coverage = torch.tensor(
        [
            [[1.0], [0.5], [0.25], [0.75]],
            [[0.0], [0.0], [0.0], [0.0]],
        ]
    )
    return sequence, mask, coverage


def _set_nonzero_output(module: PhysioReliabilityEstimator) -> None:
    """Enable gradients through the context path with controlled output weights."""
    with torch.no_grad():
        values = torch.linspace(
            -0.35,
            0.45,
            module.hidden_dim,
        ).reshape(1, -1)
        module.output_layer.weight.copy_(values)
        module.output_layer.bias.fill_(0.2)


def _assert_finite_nonzero(gradient: Tensor | None) -> None:
    """Require an existing finite gradient with nonzero signal."""
    assert gradient is not None
    assert bool(torch.isfinite(gradient).all())
    assert bool(gradient.abs().sum() > 0)


def _assert_finite_zero(gradient: Tensor | None) -> None:
    """Require an existing finite, exactly zero gradient."""
    assert gradient is not None
    assert bool(torch.isfinite(gradient).all())
    assert torch.equal(gradient, torch.zeros_like(gradient))


def _assert_zero_or_none(gradient: Tensor | None) -> None:
    """Require no gradient or an exactly zero finite gradient."""
    if gradient is None:
        return
    assert bool(torch.isfinite(gradient).all())
    assert torch.equal(gradient, torch.zeros_like(gradient))


@pytest.mark.parametrize("quality_feature_dim", [None, 3])
def test_constructor_registers_fixed_compact_network(
    quality_feature_dim: int | None,
) -> None:
    """Create all configured parameters eagerly without later-stage modules."""
    module = _module(quality_feature_dim=quality_feature_dim)

    assert module.temporal_dim == 4
    assert module.hidden_dim == 5
    assert module.base_context_dim == 10
    assert isinstance(module.base_context_network, nn.Sequential)
    assert isinstance(module.output_layer, nn.Linear)
    assert torch.equal(
        module.output_layer.weight,
        torch.zeros_like(module.output_layer.weight),
    )
    assert torch.equal(
        module.output_layer.bias,
        torch.zeros_like(module.output_layer.bias),
    )
    if quality_feature_dim is None:
        assert module.quality_projection is None
    else:
        assert isinstance(module.quality_projection, nn.Sequential)
    assert not any(isinstance(child, nn.LazyLinear) for child in module.modules())
    assert not any(
        isinstance(child, nn.modules.batchnorm._BatchNorm)
        for child in module.modules()
    )
    assert not any(
        isinstance(child, (nn.RNNBase, nn.Conv1d))
        for child in module.modules()
    )


def test_scalar_quality_feature_avoids_layer_norm_one() -> None:
    """Preserve scalar observable-quality information."""
    module = _module(quality_feature_dim=1)
    assert module.quality_projection is not None
    assert isinstance(module.quality_projection[0], nn.Identity)


def test_hidden_dim_defaults_to_temporal_dim() -> None:
    """Use a compact default context width without lazy inference."""
    module = _module(hidden_dim=None)
    assert module.hidden_dim == module.temporal_dim == 4
    assert module.output_layer.in_features == 4


@pytest.mark.parametrize(
    ("argument", "value", "exception", "message"),
    [
        ("temporal_dim", 0, ValueError, "temporal_dim"),
        ("temporal_dim", True, TypeError, "temporal_dim"),
        ("temporal_dim", 1.5, TypeError, "temporal_dim"),
        ("quality_feature_dim", 0, ValueError, "quality_feature_dim"),
        ("quality_feature_dim", True, TypeError, "quality_feature_dim"),
        ("hidden_dim", 0, ValueError, "hidden_dim"),
        ("hidden_dim", 1.5, TypeError, "hidden_dim"),
        ("dropout", -0.1, ValueError, "dropout"),
        ("dropout", 1.0, ValueError, "dropout"),
        ("dropout", float("nan"), ValueError, "dropout"),
        ("dropout", True, TypeError, "dropout"),
        ("max_logit_correction", 0.0, ValueError, "max_logit_correction"),
        (
            "max_logit_correction",
            float("inf"),
            ValueError,
            "max_logit_correction",
        ),
        ("max_logit_correction", True, TypeError, "max_logit_correction"),
        ("prior_epsilon", 0.0, ValueError, "prior_epsilon"),
        ("prior_epsilon", 0.5, ValueError, "prior_epsilon"),
        ("prior_epsilon", float("nan"), ValueError, "prior_epsilon"),
        ("prior_epsilon", True, TypeError, "prior_epsilon"),
    ],
)
def test_constructor_rejects_invalid_configuration(
    argument: str,
    value: object,
    exception: type[Exception],
    message: str,
) -> None:
    """Reject invalid dimensions and numerical policy values."""
    arguments: dict[str, Any] = {"temporal_dim": 4}
    arguments[argument] = value
    with pytest.raises(exception, match=message):
        PhysioReliabilityEstimator(**arguments)


def test_forward_output_contract_and_frozen_dataclass() -> None:
    """Return explicit score semantics and safe missing-sample outputs."""
    module = _module().eval()
    sequence, mask, coverage = _inputs()
    output = module(sequence, mask, coverage)

    assert isinstance(output, PhysioReliabilityOutput)
    assert output.physio_reliability.shape == (2, 1)
    assert output.learned_correction.shape == (2, 1)
    assert output.physio_reliability.dtype == sequence.dtype
    assert output.physio_reliability.device == sequence.device
    assert output.quality_prior is None
    assert output.score_type == "learned_gate_score"
    assert torch.equal(output.sample_valid, torch.tensor([True, False]))
    assert output.physio_reliability[0].item() == pytest.approx(0.5)
    assert output.physio_reliability[1].item() == pytest.approx(0.0)
    assert torch.equal(
        output.learned_correction,
        torch.zeros_like(output.learned_correction),
    )
    with pytest.raises(FrozenInstanceError):
        output.score_type = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("sequence", "mask", "coverage", "exception", "message"),
    [
        (
            torch.ones(2, 4),
            torch.ones((2, 4), dtype=torch.bool),
            torch.ones(2, 4, 1),
            ValueError,
            r"\[B, T, temporal_dim\]",
        ),
        (
            torch.ones((2, 4, 4), dtype=torch.int64),
            torch.ones((2, 4), dtype=torch.bool),
            torch.ones(2, 4, 1),
            TypeError,
            "floating",
        ),
        (
            torch.ones(2, 4, 4),
            torch.ones((2, 4), dtype=torch.float32),
            torch.ones(2, 4, 1),
            TypeError,
            "torch.bool",
        ),
        (
            torch.ones(2, 4, 4),
            torch.ones((2, 1), dtype=torch.bool),
            torch.ones(2, 4, 1),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones(2, 4, 3),
            torch.ones((2, 4), dtype=torch.bool),
            torch.ones(2, 4, 1),
            ValueError,
            "temporal_dim",
        ),
        (
            torch.ones(2, 4, 4),
            torch.ones((2, 4), dtype=torch.bool),
            torch.ones(2, 4),
            ValueError,
            "channel_coverage",
        ),
        (
            torch.ones(2, 4, 4),
            torch.ones((2, 4), dtype=torch.bool),
            torch.ones((2, 4, 1), dtype=torch.int64),
            TypeError,
            "floating",
        ),
        (
            torch.empty(0, 4, 4),
            torch.empty((0, 4), dtype=torch.bool),
            torch.empty(0, 4, 1),
            ValueError,
            "batch size",
        ),
        (
            torch.empty(2, 0, 4),
            torch.empty((2, 0), dtype=torch.bool),
            torch.empty(2, 0, 1),
            ValueError,
            "time size",
        ),
    ],
)
def test_forward_rejects_invalid_core_inputs(
    sequence: Tensor,
    mask: Tensor,
    coverage: Tensor,
    exception: type[Exception],
    message: str,
) -> None:
    """Reject malformed core inputs without broadcasting or coercion."""
    with pytest.raises(exception, match=message):
        _module()(sequence, mask, coverage)


def test_forward_rejects_non_tensor_core_inputs() -> None:
    """Reject non-tensor sequence, mask, and coverage clearly."""
    module = _module()
    sequence, mask, coverage = _inputs()
    with pytest.raises(TypeError, match="physio_sequence"):
        module(sequence.tolist(), mask, coverage)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="physio_time_mask"):
        module(sequence, mask.tolist(), coverage)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="channel_coverage"):
        module(sequence, mask, coverage.tolist())  # type: ignore[arg-type]


def test_forward_rejects_core_dtype_and_device_mismatches() -> None:
    """Require explicit parameter, sequence, mask, and coverage alignment."""
    sequence, mask, coverage = _inputs()
    with pytest.raises(TypeError, match="share dtype"):
        _module()(sequence, mask, coverage.double())
    with pytest.raises(ValueError, match="share a device"):
        _module()(sequence, mask.to(device="meta"), coverage)
    with pytest.raises(ValueError, match="share a device"):
        _module()(sequence, mask, coverage.to(device="meta"))
    with pytest.raises(ValueError, match="share dtype"):
        _module().double()(sequence, mask, coverage)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_valid_sequence_nonfinite_is_rejected(bad_value: float) -> None:
    """Reject non-finite sequence values at valid positions."""
    sequence, mask, coverage = _inputs()
    sequence[0, 1, 2] = bad_value
    with pytest.raises(ValueError, match="physio_sequence.*finite"):
        _module()(sequence, mask, coverage)


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), -float("inf"), -0.1, 1.1],
)
def test_invalid_valid_coverage_is_rejected(bad_value: float) -> None:
    """Require finite valid availability fractions in the closed unit interval."""
    sequence, mask, coverage = _inputs()
    coverage[0, 1, 0] = bad_value
    with pytest.raises(ValueError, match="channel_coverage"):
        _module()(sequence, mask, coverage)


def test_padding_nonfinite_values_are_safe_and_inputs_unchanged() -> None:
    """Remove invalid placeholders before both public masked statistics."""
    module = _module().eval()
    sequence, mask, coverage = _inputs()
    sequence[~mask] = float("nan")
    sequence[1, 2] = float("inf")
    coverage[~mask] = float("nan")
    coverage[1, 1] = float("inf")
    sequence_before = sequence.clone()
    mask_before = mask.clone()
    coverage_before = coverage.clone()
    output = module(sequence, mask, coverage)

    assert torch.allclose(sequence, sequence_before, equal_nan=True)
    assert torch.equal(mask, mask_before)
    assert torch.allclose(coverage, coverage_before, equal_nan=True)
    assert bool(torch.isfinite(output.physio_reliability).all())
    assert bool(torch.isfinite(output.learned_correction).all())


def test_padding_values_do_not_change_valid_score() -> None:
    """Make public outputs independent of every invalid placeholder."""
    module = _module().eval()
    _set_nonzero_output(module)
    sequence, mask, coverage = _inputs()
    baseline = module(sequence, mask, coverage)
    changed_sequence = sequence.clone()
    changed_coverage = coverage.clone()
    changed_sequence[~mask] = 1.0e30
    changed_coverage[~mask] = float("nan")
    actual = module(changed_sequence, mask, changed_coverage)

    assert torch.equal(
        baseline.physio_reliability,
        actual.physio_reliability,
    )
    assert torch.equal(
        baseline.learned_correction,
        actual.learned_correction,
    )


def test_unconfigured_quality_features_are_rejected() -> None:
    """Reject quality input when no projection was configured."""
    sequence, mask, coverage = _inputs()
    with pytest.raises(ValueError, match="must be None"):
        _module()(
            sequence,
            mask,
            coverage,
            physio_quality_features=torch.ones(2, 3),
        )


def test_non_tensor_optional_inputs_are_rejected() -> None:
    """Reject list-like quality features and priors without coercion."""
    sequence, mask, coverage = _inputs()
    module = _module(quality_feature_dim=3)
    with pytest.raises(TypeError, match="physio_quality_features"):
        module(
            sequence,
            mask,
            coverage,
            physio_quality_features=[[0.1, 0.2, 0.3]] * 2,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="physio_quality_prior"):
        module(
            sequence,
            mask,
            coverage,
            physio_quality_prior=[[0.5], [0.5]],  # type: ignore[arg-type]
        )


def test_configured_but_omitted_quality_projection_is_skipped() -> None:
    """Use only base context without manufacturing a quality observation."""
    module = _module(quality_feature_dim=3).eval()
    sequence, mask, coverage = _inputs()
    call_count = 0
    assert module.quality_projection is not None

    def count_call(
        _module: nn.Module,
        _arguments: tuple[Tensor, ...],
    ) -> None:
        nonlocal call_count
        call_count += 1

    handle = module.quality_projection.register_forward_pre_hook(count_call)
    try:
        output = module(sequence, mask, coverage)
    finally:
        handle.remove()

    assert call_count == 0
    assert output.score_type == "learned_gate_score"
    assert output.quality_prior is None


@pytest.mark.parametrize(
    ("quality_features", "exception", "message"),
    [
        (torch.ones(2, 2, 1), ValueError, "exact shape"),
        (torch.ones(1, 3), ValueError, "exact shape"),
        (torch.ones((2, 3), dtype=torch.int64), TypeError, "floating"),
        (torch.ones((2, 3), dtype=torch.float64), TypeError, "share dtype"),
        (
            torch.tensor([[1.0, float("nan"), 2.0], [1.0, 2.0, 3.0]]),
            ValueError,
            "finite",
        ),
        (
            torch.tensor([[1.0, float("inf"), 2.0], [1.0, 2.0, 3.0]]),
            ValueError,
            "finite",
        ),
    ],
)
def test_quality_feature_validation(
    quality_features: Tensor,
    exception: type[Exception],
    message: str,
) -> None:
    """Validate optional quality feature shape, dtype, and finite values."""
    sequence, mask, coverage = _inputs()
    with pytest.raises(exception, match=message):
        _module(quality_feature_dim=3)(
            sequence,
            mask,
            coverage,
            physio_quality_features=quality_features,
        )


def test_quality_feature_device_mismatch_is_rejected() -> None:
    """Reject quality features on a different device."""
    sequence, mask, coverage = _inputs()
    quality = torch.ones((2, 3), device="meta")
    with pytest.raises(ValueError, match="share a device"):
        _module(quality_feature_dim=3)(
            sequence,
            mask,
            coverage,
            physio_quality_features=quality,
        )


def test_quality_features_influence_nonzero_context_without_modification() -> None:
    """Use supplied observable features only through their configured projection."""
    module = _module(quality_feature_dim=3).eval()
    _set_nonzero_output(module)
    sequence, mask, coverage = _inputs()
    first_quality = torch.tensor([[0.1, 0.2, 0.3], [0.2, 0.2, 0.2]])
    second_quality = first_quality.clone()
    second_quality[0, 0] += 2.0
    before = first_quality.clone()

    first = module(
        sequence,
        mask,
        coverage,
        physio_quality_features=first_quality,
    )
    second = module(
        sequence,
        mask,
        coverage,
        physio_quality_features=second_quality,
    )

    assert not torch.allclose(
        first.physio_reliability[0],
        second.physio_reliability[0],
    )
    assert torch.equal(first_quality, before)


@pytest.mark.parametrize(
    ("prior", "exception", "message"),
    [
        (torch.ones(2), ValueError, "exact shape"),
        (torch.ones(1, 1), ValueError, "exact shape"),
        (torch.ones((2, 1), dtype=torch.int64), TypeError, "floating"),
        (torch.ones((2, 1), dtype=torch.float64), TypeError, "share dtype"),
        (torch.tensor([[float("nan")], [0.5]]), ValueError, "finite"),
        (torch.tensor([[float("inf")], [0.5]]), ValueError, "finite"),
        (torch.tensor([[-0.1], [0.5]]), ValueError, r"\[0, 1\]"),
        (torch.tensor([[1.1], [0.5]]), ValueError, r"\[0, 1\]"),
    ],
)
def test_quality_prior_validation(
    prior: Tensor,
    exception: type[Exception],
    message: str,
) -> None:
    """Validate optional prior shape, dtype, finite values, and unit range."""
    sequence, mask, coverage = _inputs()
    with pytest.raises(exception, match=message):
        _module()(
            sequence,
            mask,
            coverage,
            physio_quality_prior=prior,
        )


def test_quality_prior_device_mismatch_is_rejected() -> None:
    """Reject a prior on a different device."""
    sequence, mask, coverage = _inputs()
    prior = torch.ones((2, 1), device="meta")
    with pytest.raises(ValueError, match="share a device"):
        _module()(
            sequence,
            mask,
            coverage,
            physio_quality_prior=prior,
        )


def test_public_prior_is_preserved_without_modification() -> None:
    """Return exact caller boundary values while protecting only computation."""
    module = _module().eval()
    sequence = torch.randn(2, 3, 4)
    mask = torch.ones((2, 3), dtype=torch.bool)
    coverage = torch.full((2, 3, 1), 0.5)
    prior = torch.tensor([[0.0], [1.0]])
    prior_before = prior.clone()
    output = module(
        sequence,
        mask,
        coverage,
        physio_quality_prior=prior,
    )

    assert output.quality_prior is prior
    assert torch.equal(output.quality_prior, prior_before)
    assert bool(torch.isfinite(output.physio_reliability).all())
    assert 0.0 < output.physio_reliability[0].item() < 0.5
    assert 0.5 < output.physio_reliability[1].item() < 1.0


def test_sequence_and_coverage_population_statistics_enter_context() -> None:
    """Independently compare captured context with public masked mean/std."""
    module = _module().eval()
    sequence = torch.tensor(
        [
            [
                [1.0, 2.0, 3.0, 4.0],
                [3.0, 4.0, 5.0, 6.0],
                [99.0, 99.0, 99.0, 99.0],
            ]
        ]
    )
    mask = torch.tensor([[True, True, False]])
    coverage = torch.tensor([[[0.25], [0.75], [float("nan")]]])
    captured: list[Tensor] = []

    def capture(_module: nn.Module, arguments: tuple[Tensor, ...]) -> None:
        captured.append(arguments[0].detach().clone())

    handle = module.base_context_network.register_forward_pre_hook(capture)
    try:
        module(sequence, mask, coverage)
    finally:
        handle.remove()

    sequence_statistics, _ = masked_mean_std(sequence, mask)
    coverage_statistics, _ = masked_mean_std(coverage, mask)
    expected = torch.cat((sequence_statistics, coverage_statistics), dim=-1)
    assert torch.allclose(captured[0], expected)
    assert torch.allclose(
        captured[0][0, -2:],
        torch.tensor([0.5, 0.25]),
    )


def test_single_valid_time_has_zero_population_std() -> None:
    """Produce zero sequence and coverage std for a one-point sample."""
    module = _module().eval()
    sequence = torch.randn(1, 3, 4)
    mask = torch.tensor([[False, True, False]])
    coverage = torch.tensor([[[float("nan")], [0.75], [float("inf")]]])
    captured: list[Tensor] = []

    def capture(_module: nn.Module, arguments: tuple[Tensor, ...]) -> None:
        captured.append(arguments[0].detach().clone())

    handle = module.base_context_network.register_forward_pre_hook(capture)
    try:
        module(sequence, mask, coverage)
    finally:
        handle.remove()

    assert torch.equal(captured[0][0, 4:8], torch.zeros(4))
    assert captured[0][0, -1].item() == pytest.approx(0.0)


def test_fully_missing_sequence_and_coverage_statistics_are_zero() -> None:
    """Pass exact zero sequence/coverage statistics into the base context."""
    module = _module().eval()
    sequence = torch.full((2, 3, 4), float("nan"))
    mask = torch.zeros((2, 3), dtype=torch.bool)
    coverage = torch.full((2, 3, 1), float("inf"))
    captured: list[Tensor] = []

    def capture(_module: nn.Module, arguments: tuple[Tensor, ...]) -> None:
        captured.append(arguments[0].detach().clone())

    handle = module.base_context_network.register_forward_pre_hook(capture)
    try:
        output = module(sequence, mask, coverage)
    finally:
        handle.remove()

    assert torch.equal(captured[0], torch.zeros_like(captured[0]))
    assert torch.equal(
        output.physio_reliability,
        torch.zeros_like(output.physio_reliability),
    )
    assert torch.equal(output.sample_valid, torch.tensor([False, False]))


def test_statistics_validity_disagreement_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Treat disagreement between common sequence/coverage pooling as internal error."""
    original = reliability_module.masked_mean_std
    call_count = 0

    def inconsistent_pooling(
        values: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        nonlocal call_count
        statistics, valid = original(values, mask)
        call_count += 1
        if call_count == 2:
            valid = ~valid
        return statistics, valid

    monkeypatch.setattr(
        reliability_module,
        "masked_mean_std",
        inconsistent_pooling,
    )
    sequence, mask, coverage = _inputs()
    with pytest.raises(RuntimeError, match="inconsistent"):
        _module()(sequence, mask, coverage)


def test_no_prior_formula_uses_unbounded_raw_logit() -> None:
    """Compute learned gate as sigmoid(raw), not sigmoid(bounded correction)."""
    module = _module(max_logit_correction=0.01).eval()
    with torch.no_grad():
        module.output_layer.weight.zero_()
        module.output_layer.bias.fill_(8.0)
    sequence = torch.randn(1, 3, 4)
    mask = torch.ones((1, 3), dtype=torch.bool)
    coverage = torch.full((1, 3, 1), 0.5)
    output = module(sequence, mask, coverage)

    expected_score = torch.sigmoid(torch.tensor([[8.0]]))
    expected_correction = 0.01 * torch.tanh(torch.tensor([[8.0]]))
    assert torch.allclose(output.physio_reliability, expected_score)
    assert torch.allclose(output.learned_correction, expected_correction)
    assert output.physio_reliability.item() > 0.99
    assert output.learned_correction.abs().item() <= 0.01
    assert output.quality_prior is None
    assert output.score_type == "learned_gate_score"


def test_nonzero_learned_gate_changes_with_sequence_and_coverage() -> None:
    """Make both sequence statistics and availability coverage affect the gate."""
    module = _module().eval()
    _set_nonzero_output(module)
    sequence = torch.randn(1, 4, 4)
    mask = torch.ones((1, 4), dtype=torch.bool)
    coverage = torch.tensor([[[0.2], [0.4], [0.6], [0.8]]])
    changed_sequence = sequence.clone()
    changed_sequence[:, :, 0] *= 3.0
    changed_coverage = coverage.clone()
    changed_coverage[:, 0, 0] = 0.9

    baseline = module(sequence, mask, coverage).physio_reliability
    sequence_score = module(
        changed_sequence,
        mask,
        coverage,
    ).physio_reliability
    coverage_score = module(
        sequence,
        mask,
        changed_coverage,
    ).physio_reliability

    assert not torch.allclose(baseline, sequence_score)
    assert not torch.allclose(baseline, coverage_score)


def test_interior_prior_initially_passes_through() -> None:
    """Zero correction makes every valid interior prior the initial score."""
    module = _module().eval()
    sequence = torch.randn(2, 3, 4)
    mask = torch.ones((2, 3), dtype=torch.bool)
    coverage = torch.full((2, 3, 1), 0.5)
    prior = torch.tensor([[0.2], [0.8]])
    output = module(
        sequence,
        mask,
        coverage,
        physio_quality_prior=prior,
    )

    assert torch.allclose(output.physio_reliability, prior, atol=1e-7)
    assert torch.equal(
        output.learned_correction,
        torch.zeros_like(output.learned_correction),
    )
    assert output.score_type == "quality_adjusted_reliability"


def test_prior_formula_matches_independent_logit_space_reference() -> None:
    """Independently verify log(p)-log1p(-p) plus bounded correction."""
    module = _module(max_logit_correction=1.5).eval()
    with torch.no_grad():
        module.output_layer.weight.zero_()
        module.output_layer.bias.fill_(0.7)
    sequence = torch.randn(2, 3, 4)
    mask = torch.ones((2, 3), dtype=torch.bool)
    coverage = torch.full((2, 3, 1), 0.5)
    prior = torch.tensor([[0.25], [0.7]])
    output = module(
        sequence,
        mask,
        coverage,
        physio_quality_prior=prior,
    )

    raw = torch.full((2, 1), 0.7)
    correction = 1.5 * torch.tanh(raw)
    prior_logit = torch.log(prior) - torch.log1p(-prior)
    expected = torch.sigmoid(prior_logit + correction)
    assert torch.allclose(output.learned_correction, correction)
    assert torch.allclose(output.physio_reliability, expected)
    assert not torch.allclose(
        output.physio_reliability,
        torch.clamp(prior + correction, 0.0, 1.0),
    )


def test_fixed_context_prior_monotonicity_and_correction_independence() -> None:
    """Higher prior cannot lower score and prior never enters correction MLP."""
    module = _module().eval()
    _set_nonzero_output(module)
    base_sequence = torch.randn(1, 4, 4)
    sequence = base_sequence.expand(4, -1, -1).clone()
    mask = torch.ones((4, 4), dtype=torch.bool)
    coverage = torch.full((4, 4, 1), 0.5)
    prior = torch.tensor([[0.1], [0.3], [0.7], [0.9]])
    output = module(
        sequence,
        mask,
        coverage,
        physio_quality_prior=prior,
    )

    assert torch.equal(
        output.learned_correction,
        output.learned_correction[:1].expand_as(output.learned_correction),
    )
    differences = output.physio_reliability[1:] - output.physio_reliability[:-1]
    assert bool((differences >= 0.0).all())


def test_correction_is_bounded_for_extreme_raw_logits() -> None:
    """Keep prior correction within the configured logit interval."""
    module = _module(max_logit_correction=1.25).eval()
    sequence = torch.randn(2, 3, 4)
    mask = torch.ones((2, 3), dtype=torch.bool)
    coverage = torch.ones(2, 3, 1)
    prior = torch.full((2, 1), 0.5)

    with torch.no_grad():
        module.output_layer.weight.zero_()
        module.output_layer.bias.fill_(100.0)
    positive = module(
        sequence,
        mask,
        coverage,
        physio_quality_prior=prior,
    )
    with torch.no_grad():
        module.output_layer.bias.fill_(-100.0)
    negative = module(
        sequence,
        mask,
        coverage,
        physio_quality_prior=prior,
    )

    assert bool((positive.learned_correction <= 1.25).all())
    assert bool((negative.learned_correction >= -1.25).all())
    assert bool(torch.isfinite(positive.physio_reliability).all())
    assert bool(torch.isfinite(negative.physio_reliability).all())


def test_fully_missing_with_quality_and_prior_returns_safe_zeros() -> None:
    """Let no metadata manufacture an available physiology modality."""
    module = _module(quality_feature_dim=3).eval()
    _set_nonzero_output(module)
    sequence = torch.full((2, 4, 4), float("nan"), requires_grad=True)
    coverage = torch.full((2, 4, 1), float("inf"), requires_grad=True)
    mask = torch.zeros((2, 4), dtype=torch.bool)
    quality = torch.randn(2, 3, requires_grad=True)
    prior = torch.tensor([[0.2], [0.9]])
    output = module(
        sequence,
        mask,
        coverage,
        physio_quality_features=quality,
        physio_quality_prior=prior,
    )
    (
        output.physio_reliability.sum()
        + output.learned_correction.sum()
    ).backward()

    assert torch.equal(
        output.physio_reliability,
        torch.zeros_like(output.physio_reliability),
    )
    assert torch.equal(
        output.learned_correction,
        torch.zeros_like(output.learned_correction),
    )
    assert torch.equal(output.sample_valid, torch.tensor([False, False]))
    assert output.quality_prior is prior
    assert sequence.grad is not None
    assert coverage.grad is not None
    assert quality.grad is not None
    assert torch.equal(sequence.grad, torch.zeros_like(sequence.grad))
    assert torch.equal(coverage.grad, torch.zeros_like(coverage.grad))
    assert torch.equal(quality.grad, torch.zeros_like(quality.grad))
    for parameter in module.parameters():
        _assert_zero_or_none(parameter.grad)


def test_zero_initialized_first_backward_matches_true_gradient_behavior() -> None:
    """Update only the zero output head on the first learned-gate backward."""
    module = _module(quality_feature_dim=3)
    sequence = torch.randn(2, 4, 4, requires_grad=True)
    coverage = torch.rand(2, 4, 1, requires_grad=True)
    mask = torch.tensor(
        [
            [True, True, False, True],
            [False, True, True, True],
        ]
    )
    quality = torch.randn(2, 3, requires_grad=True)
    output = module(
        sequence,
        mask,
        coverage,
        physio_quality_features=quality,
    )
    coefficients = torch.tensor([[1.0], [2.0]])
    (output.physio_reliability * coefficients).sum().backward()

    _assert_finite_nonzero(module.output_layer.weight.grad)
    _assert_finite_nonzero(module.output_layer.bias.grad)
    for parameter in module.base_context_network.parameters():
        _assert_finite_zero(parameter.grad)
    assert module.quality_projection is not None
    for parameter in module.quality_projection.parameters():
        _assert_finite_zero(parameter.grad)
    _assert_finite_zero(sequence.grad)
    _assert_finite_zero(coverage.grad)
    _assert_finite_zero(quality.grad)


def test_nonzero_output_head_opens_full_context_gradient_path() -> None:
    """Propagate finite nonzero signal through every configured context source."""
    module = _module(quality_feature_dim=3)
    _set_nonzero_output(module)
    sequence = torch.randn(2, 5, 4, requires_grad=True)
    coverage = torch.rand(2, 5, 1, requires_grad=True)
    mask = torch.tensor(
        [
            [True, True, False, True, True],
            [False, True, True, True, False],
        ]
    )
    quality = torch.randn(2, 3, requires_grad=True)
    output = module(
        sequence,
        mask,
        coverage,
        physio_quality_features=quality,
    )
    coefficients = torch.tensor([[1.0], [1.7]])
    (output.physio_reliability * coefficients).sum().backward()

    _assert_finite_nonzero(module.output_layer.weight.grad)
    base_linear = module.base_context_network[1]
    assert isinstance(base_linear, nn.Linear)
    _assert_finite_nonzero(base_linear.weight.grad)
    assert module.quality_projection is not None
    quality_linear = module.quality_projection[1]
    assert isinstance(quality_linear, nn.Linear)
    _assert_finite_nonzero(quality_linear.weight.grad)
    assert sequence.grad is not None
    assert coverage.grad is not None
    _assert_finite_nonzero(quality.grad)
    assert bool(sequence.grad[mask].abs().sum() > 0)
    assert bool(coverage.grad[mask].abs().sum() > 0)
    assert torch.equal(
        sequence.grad[~mask],
        torch.zeros_like(sequence.grad[~mask]),
    )
    assert torch.equal(
        coverage.grad[~mask],
        torch.zeros_like(coverage.grad[~mask]),
    )


def test_train_dropout_changes_scores_but_not_semantics() -> None:
    """Apply context dropout only in training mode."""
    module = _module(dropout=0.7).train()
    _set_nonzero_output(module)
    sequence = torch.randn(3, 5, 4)
    mask = torch.ones((3, 5), dtype=torch.bool)
    coverage = torch.rand(3, 5, 1)
    outputs = [module(sequence, mask, coverage) for _ in range(5)]

    assert any(
        not torch.equal(
            outputs[index].physio_reliability,
            outputs[index + 1].physio_reliability,
        )
        for index in range(4)
    )
    for output in outputs:
        assert torch.equal(output.sample_valid, torch.ones(3, dtype=torch.bool))
        assert output.score_type == "learned_gate_score"


def test_eval_is_deterministic() -> None:
    """Disable context dropout randomness in evaluation mode."""
    module = _module(
        quality_feature_dim=3,
        dropout=0.6,
    ).eval()
    _set_nonzero_output(module)
    sequence, mask, coverage = _inputs()
    quality = torch.randn(2, 3)
    first = module(
        sequence,
        mask,
        coverage,
        physio_quality_features=quality,
    )
    second = module(
        sequence,
        mask,
        coverage,
        physio_quality_features=quality,
    )

    assert torch.equal(first.physio_reliability, second.physio_reliability)
    assert torch.equal(first.learned_correction, second.learned_correction)
    assert torch.equal(first.sample_valid, second.sample_valid)
    assert first.score_type == second.score_type


def test_train_eval_preserve_validity_score_type_and_numeric_ranges() -> None:
    """Keep semantics fixed across mode changes while scores remain bounded."""
    module = _module(dropout=0.5)
    _set_nonzero_output(module)
    sequence, mask, coverage = _inputs()
    prior = torch.tensor([[0.35], [0.8]])

    module.train()
    train_output = module(
        sequence,
        mask,
        coverage,
        physio_quality_prior=prior,
    )
    module.eval()
    eval_output = module(
        sequence,
        mask,
        coverage,
        physio_quality_prior=prior,
    )

    assert torch.equal(train_output.sample_valid, eval_output.sample_valid)
    assert train_output.score_type == eval_output.score_type
    for output in (train_output, eval_output):
        assert bool(
            (
                (output.physio_reliability >= 0.0)
                & (output.physio_reliability <= 1.0)
            ).all()
        )
        assert bool(
            (output.learned_correction.abs() <= module.max_logit_correction).all()
        )
        assert bool(torch.isfinite(output.physio_reliability).all())
        assert bool(torch.isfinite(output.learned_correction).all())


@pytest.mark.parametrize("quality_feature_dim", [None, 3])
def test_state_dict_round_trip_preserves_eval_output(
    quality_feature_dim: int | None,
) -> None:
    """Restore scores only under an identical explicit configuration."""
    source = _module(
        quality_feature_dim=quality_feature_dim,
        dropout=0.2,
    ).eval()
    _set_nonzero_output(source)
    target = _module(
        quality_feature_dim=quality_feature_dim,
        dropout=0.2,
    ).eval()
    target.load_state_dict(source.state_dict())
    sequence, mask, coverage = _inputs()
    quality = (
        torch.randn(2, quality_feature_dim)
        if quality_feature_dim is not None
        else None
    )
    prior = torch.tensor([[0.3], [0.8]])
    expected = source(sequence, mask, coverage, quality, prior)
    actual = target(sequence, mask, coverage, quality, prior)

    assert torch.equal(expected.physio_reliability, actual.physio_reliability)
    assert torch.equal(expected.learned_correction, actual.learned_correction)
    assert source.get_extra_state() == target.get_extra_state()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"temporal_dim": 6}, "configuration|size mismatch"),
        ({"quality_feature_dim": 3}, "configuration"),
        ({"hidden_dim": 7}, "configuration|size mismatch"),
        ({"dropout": 0.2}, "configuration"),
        ({"max_logit_correction": 1.0}, "configuration"),
        ({"prior_epsilon": 1e-3}, "configuration"),
    ],
)
def test_strict_loading_rejects_configuration_mismatch(
    overrides: dict[str, Any],
    message: str,
) -> None:
    """Reject incompatible score policies without replacing target configuration."""
    source = _module()
    target = _module(**overrides)
    original_configuration = target.get_extra_state()
    with pytest.raises(RuntimeError, match=message):
        target.load_state_dict(source.state_dict())
    assert target.get_extra_state() == original_configuration


def test_strict_loading_rejects_score_policy_mismatch() -> None:
    """Fingerprint the exact prior-plus-correction policy."""
    source = _module()
    target = _module()
    state = source.state_dict()
    incompatible_extra_state = dict(state["_extra_state"])
    incompatible_extra_state["score_policy_version"] = "direct_prior_clip_v0"
    state["_extra_state"] = incompatible_extra_state

    with pytest.raises(RuntimeError, match="score policy"):
        target.load_state_dict(state)
    assert (
        target.score_policy_version
        == "logit_prior_plus_bounded_correction_v1"
    )


def test_strict_loading_rejects_state_version_mismatch() -> None:
    """Reject an incompatible checkpoint schema without changing the target."""
    source = _module()
    target = _module()
    original_configuration = target.get_extra_state()
    state = source.state_dict()
    incompatible_extra_state = dict(state["_extra_state"])
    incompatible_extra_state["state_version"] = 999
    state["_extra_state"] = incompatible_extra_state

    with pytest.raises(RuntimeError, match="score policy"):
        target.load_state_dict(state)
    assert target.get_extra_state() == original_configuration


def test_checkpoint_extra_state_contains_only_configuration() -> None:
    """Exclude data, masks, coverage, metadata, priors, and paths."""
    state = _module(quality_feature_dim=3).get_extra_state()
    assert state == {
        "state_version": 1,
        "temporal_dim": 4,
        "quality_feature_dim": 3,
        "hidden_dim": 5,
        "dropout": 0.0,
        "max_logit_correction": 2.0,
        "prior_epsilon": 1e-4,
        "score_policy_version": "logit_prior_plus_bounded_correction_v1",
    }
    lowered = repr(state).lower()
    for forbidden in (
        "physio_sequence",
        "mask",
        "coverage",
        "quality_prior",
        "quality_features",
        ":\\",
    ):
        assert forbidden not in lowered


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("use_prior", [False, True])
def test_core_path_supports_float32_and_float64(
    dtype: torch.dtype,
    use_prior: bool,
) -> None:
    """Preserve explicitly aligned dtype through both score formulas."""
    module = _module(quality_feature_dim=3).to(dtype=dtype)
    _set_nonzero_output(module)
    sequence = torch.randn(2, 4, 4, dtype=dtype, requires_grad=True)
    coverage = torch.rand(2, 4, 1, dtype=dtype, requires_grad=True)
    mask = torch.tensor(
        [
            [True, True, False, True],
            [False, True, True, True],
        ]
    )
    quality = torch.randn(2, 3, dtype=dtype, requires_grad=True)
    prior = (
        torch.tensor([[0.25], [0.75]], dtype=dtype)
        if use_prior
        else None
    )
    output = module(sequence, mask, coverage, quality, prior)
    output.physio_reliability.sum().backward()

    assert output.physio_reliability.dtype == dtype
    assert bool(torch.isfinite(output.physio_reliability).all())
    assert sequence.grad is not None
    assert coverage.grad is not None
    assert quality.grad is not None
    assert bool(torch.isfinite(sequence.grad).all())
    assert bool(torch.isfinite(coverage.grad).all())
    assert bool(torch.isfinite(quality.grad).all())


def test_public_exports_and_stage_scope() -> None:
    """Expose stable APIs without later physiology or multimodal stages."""
    import emotion_model.physiology as physiology

    assert (
        physiology.PhysioReliabilityEstimator
        is PhysioReliabilityEstimator
    )
    assert physiology.PhysioReliabilityOutput is PhysioReliabilityOutput
    assert hasattr(physiology, "PhysiologicalEmotionBranch")
    assert hasattr(physiology, "PhysioEmotionClassifier")

    source = inspect.getsource(reliability_module)
    forbidden = (
        "PhysiologicalEmotionBranch",
        "PhysioEmotionClassifier",
        "Dataset",
        "DataLoader",
        "temporal_attention",
        "BatchNorm",
        "Conv1d",
        "GRU",
        "LSTM",
        "K-EmoCon",
        "clean_speech",
        "reconstruct_waveform",
        "denoise_output",
        "noise_subtraction",
        "speech_enhancement",
        ".detach(",
        ".cpu(",
        ".numpy(",
    )
    for identifier in forbidden:
        assert identifier not in source
    assert "not claimed to be" in source
    assert "availability fraction, not reliability" in source
