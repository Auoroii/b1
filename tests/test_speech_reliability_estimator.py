"""CPU tests for mask-safe speech reliability and learned gate scores."""

import inspect
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
import torch
from torch import Tensor, nn

import emotion_model.speech.reliability_estimator as reliability_module
from emotion_model.speech import (
    SpeechReliabilityEstimator,
    SpeechReliabilityOutput,
)

SPEECH_DIM = 4
CONDITION_DIM = 3
QUALITY_DIM = 2
HIDDEN_DIM = 6
BATCH_SIZE = 3
TIME_STEPS = 4


def _make_estimator(
    *,
    with_quality: bool = False,
    dropout: float = 0.0,
) -> SpeechReliabilityEstimator:
    """Create a deterministic compact estimator."""
    torch.manual_seed(83)
    return SpeechReliabilityEstimator(
        SPEECH_DIM,
        CONDITION_DIM,
        quality_feature_dim=QUALITY_DIM if with_quality else None,
        hidden_dim=HIDDEN_DIM,
        dropout=dropout,
        max_logit_correction=2.0,
        prior_epsilon=1e-4,
    )


def _make_sequence(
    *,
    batch_size: int = BATCH_SIZE,
    time_steps: int = TIME_STEPS,
    dtype: torch.dtype = torch.float32,
    requires_grad: bool = False,
) -> Tensor:
    """Create a deterministic speech sequence shaped [B, T, H]."""
    values = torch.arange(
        batch_size * time_steps * SPEECH_DIM,
        dtype=dtype,
    ).reshape(batch_size, time_steps, SPEECH_DIM)
    return (values / 17.0).clone().requires_grad_(requires_grad)


def _make_condition(
    *,
    batch_size: int = BATCH_SIZE,
    dtype: torch.dtype = torch.float32,
    requires_grad: bool = False,
) -> Tensor:
    """Create continuous acoustic conditions shaped [B, C]."""
    values = torch.tensor(
        [
            [0.2, -0.4, 0.8],
            [-0.7, 0.3, 1.1],
            [1.5, -0.2, 0.4],
            [0.1, 0.9, -1.0],
        ],
        dtype=dtype,
    )[:batch_size]
    return values.clone().requires_grad_(requires_grad)


def _make_quality_features(
    *,
    batch_size: int = BATCH_SIZE,
    dtype: torch.dtype = torch.float32,
    requires_grad: bool = False,
) -> Tensor:
    """Create observable quality features shaped [B, Q]."""
    values = torch.tensor(
        [[0.8, 0.1], [0.4, 0.3], [0.9, 0.05], [0.2, 0.7]],
        dtype=dtype,
    )[:batch_size]
    return values.clone().requires_grad_(requires_grad)


def _make_prior(
    *,
    batch_size: int = BATCH_SIZE,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Create an interior quality prior shaped [B, 1]."""
    values = torch.tensor([[0.2], [0.8], [0.55], [0.35]], dtype=dtype)
    return values[:batch_size].clone()


def _mixed_mask() -> Tensor:
    """Return multi-frame, single-frame, and all-padding rows."""
    return torch.tensor(
        [
            [True, True, True, False],
            [True, False, False, False],
            [False, False, False, False],
        ]
    )


def _make_output_layer_nonzero(estimator: SpeechReliabilityEstimator) -> None:
    """Enable gradients through the complete context path."""
    output_layer = estimator.context_network[-1]
    assert isinstance(output_layer, nn.Linear)
    with torch.no_grad():
        output_layer.weight.copy_(
            torch.linspace(
                -0.25,
                0.35,
                output_layer.weight.numel(),
            ).reshape_as(output_layer.weight)
        )
        output_layer.bias.fill_(0.15)


@pytest.mark.parametrize("with_quality", [False, True])
def test_constructor_creates_eager_zero_initialized_network(
    with_quality: bool,
) -> None:
    """Create all parameters eagerly with an interpretable raw-logit head."""
    estimator = _make_estimator(with_quality=with_quality)
    output_layer = estimator.context_network[-1]

    assert estimator.context_dim == (
        2 * SPEECH_DIM
        + CONDITION_DIM
        + (QUALITY_DIM if with_quality else 0)
    )
    assert not any(isinstance(module, nn.LazyLinear) for module in estimator.modules())
    assert isinstance(output_layer, nn.Linear)
    assert torch.equal(output_layer.weight, torch.zeros_like(output_layer.weight))
    assert torch.equal(output_layer.bias, torch.zeros_like(output_layer.bias))


@pytest.mark.parametrize(
    ("argument", "value", "expected_exception"),
    [
        ("speech_hidden_dim", 0, ValueError),
        ("speech_hidden_dim", True, TypeError),
        ("condition_dim", 0, ValueError),
        ("condition_dim", False, TypeError),
        ("quality_feature_dim", 0, ValueError),
        ("quality_feature_dim", True, TypeError),
        ("hidden_dim", 0, ValueError),
        ("hidden_dim", False, TypeError),
    ],
)
def test_constructor_rejects_invalid_dimensions(
    argument: str,
    value: object,
    expected_exception: type[Exception],
) -> None:
    """Reject non-positive and boolean dimensions."""
    arguments: dict[str, Any] = {
        "speech_hidden_dim": SPEECH_DIM,
        "condition_dim": CONDITION_DIM,
        argument: value,
    }

    with pytest.raises(expected_exception, match=argument):
        SpeechReliabilityEstimator(**arguments)


@pytest.mark.parametrize(
    ("argument", "value", "expected_exception"),
    [
        ("dropout", -0.01, ValueError),
        ("dropout", 1.01, ValueError),
        ("dropout", float("nan"), ValueError),
        ("dropout", True, TypeError),
        ("dropout", "0.1", TypeError),
        ("max_logit_correction", 0.0, ValueError),
        ("max_logit_correction", -1.0, ValueError),
        ("max_logit_correction", float("inf"), ValueError),
        ("max_logit_correction", True, TypeError),
        ("prior_epsilon", 0.0, ValueError),
        ("prior_epsilon", 0.5, ValueError),
        ("prior_epsilon", -0.1, ValueError),
        ("prior_epsilon", float("nan"), ValueError),
        ("prior_epsilon", True, TypeError),
    ],
)
def test_constructor_rejects_invalid_numeric_configuration(
    argument: str,
    value: object,
    expected_exception: type[Exception],
) -> None:
    """Reject invalid dropout, correction bounds, and prior epsilon."""
    arguments: dict[str, Any] = {
        "speech_hidden_dim": SPEECH_DIM,
        "condition_dim": CONDITION_DIM,
        argument: value,
    }

    with pytest.raises(expected_exception, match=argument):
        SpeechReliabilityEstimator(**arguments)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("with_prior", [False, True])
def test_output_contract_initial_values_and_score_type(
    dtype: torch.dtype,
    with_prior: bool,
) -> None:
    """Return typed finite outputs and distinguish both score semantics."""
    estimator = _make_estimator().to(dtype=dtype).eval()
    sequence = _make_sequence(dtype=dtype)
    condition = _make_condition(dtype=dtype)
    prior = _make_prior(dtype=dtype) if with_prior else None
    mask = _mixed_mask()

    output = estimator(sequence, condition, mask, speech_quality_prior=prior)

    assert isinstance(output, SpeechReliabilityOutput)
    assert output.speech_reliability.shape == (BATCH_SIZE, 1)
    assert output.learned_correction.shape == (BATCH_SIZE, 1)
    assert output.sample_valid.shape == (BATCH_SIZE,)
    assert output.speech_reliability.dtype == dtype
    assert output.learned_correction.dtype == dtype
    assert bool((output.speech_reliability >= 0.0).all())
    assert bool((output.speech_reliability <= 1.0).all())
    assert bool((output.learned_correction.abs() <= 2.0).all())
    assert torch.equal(output.sample_valid, torch.tensor([True, True, False]))
    assert torch.equal(output.learned_correction, torch.zeros_like(output.learned_correction))
    if prior is None:
        assert output.quality_prior is None
        assert output.score_type == "learned_gate_score"
        torch.testing.assert_close(
            output.speech_reliability[:2],
            torch.full((2, 1), 0.5, dtype=dtype),
        )
    else:
        assert output.quality_prior is prior
        assert output.score_type == "quality_adjusted_reliability"
        torch.testing.assert_close(output.speech_reliability[:2], prior[:2])
    assert output.speech_reliability[2].item() == 0.0
    with pytest.raises(FrozenInstanceError):
        output.score_type = "changed"


@pytest.mark.parametrize(
    ("sequence", "expected_exception", "message"),
    [
        (torch.ones((3, 4)), ValueError, "exact shape"),
        (torch.ones((3, 4, SPEECH_DIM + 1)), ValueError, "hidden dimension"),
        (torch.ones((3, 4, SPEECH_DIM), dtype=torch.long), TypeError, "floating point"),
    ],
)
def test_forward_rejects_invalid_sequence_contract(
    sequence: Tensor,
    expected_exception: type[Exception],
    message: str,
) -> None:
    """Reject invalid speech ranks, hidden widths, and dtypes."""
    with pytest.raises(expected_exception, match=message):
        _make_estimator()(sequence, _make_condition(), _mixed_mask())


@pytest.mark.parametrize(
    ("mask", "expected_exception", "message"),
    [
        (torch.ones((3, 4)), TypeError, "torch.bool"),
        (torch.ones((3, 3), dtype=torch.bool), ValueError, "exactly match"),
        (torch.ones((3, 4, 1), dtype=torch.bool), ValueError, "exact shape"),
    ],
)
def test_forward_rejects_invalid_mask_contract(
    mask: Tensor,
    expected_exception: type[Exception],
    message: str,
) -> None:
    """Reject non-boolean and non-exact masks without broadcasting."""
    with pytest.raises(expected_exception, match=message):
        _make_estimator()(_make_sequence(), _make_condition(), mask)


@pytest.mark.parametrize(
    ("condition", "expected_exception", "message"),
    [
        (torch.ones((3, CONDITION_DIM, 1)), ValueError, "exact shape"),
        (torch.ones((2, CONDITION_DIM)), ValueError, "exact shape"),
        (torch.ones((3, CONDITION_DIM + 1)), ValueError, "exact shape"),
        (torch.ones((3, CONDITION_DIM), dtype=torch.long), TypeError, "floating point"),
        (torch.ones((3, CONDITION_DIM), dtype=torch.float64), TypeError, "same dtype"),
        (
            torch.tensor([[0.0, 1.0, 2.0], [0.0, float("nan"), 1.0], [1.0, 2.0, 3.0]]),
            ValueError,
            "finite",
        ),
        (
            torch.tensor([[0.0, 1.0, 2.0], [0.0, float("inf"), 1.0], [1.0, 2.0, 3.0]]),
            ValueError,
            "finite",
        ),
    ],
)
def test_forward_rejects_invalid_condition_contract(
    condition: Tensor,
    expected_exception: type[Exception],
    message: str,
) -> None:
    """Reject condition shape, dtype, and finite-value violations."""
    with pytest.raises(expected_exception, match=message):
        _make_estimator()(_make_sequence(), condition, _mixed_mask())


def test_unconfigured_quality_features_are_rejected() -> None:
    """Do not silently accept quality features without a configured dimension."""
    with pytest.raises(ValueError, match="quality_feature_dim"):
        _make_estimator()(
            _make_sequence(),
            _make_condition(),
            _mixed_mask(),
            _make_quality_features(),
        )


@pytest.mark.parametrize(
    ("features", "expected_exception", "message"),
    [
        (torch.ones((3, QUALITY_DIM, 1)), ValueError, "exact shape"),
        (torch.ones((2, QUALITY_DIM)), ValueError, "exact shape"),
        (torch.ones((3, QUALITY_DIM + 1)), ValueError, "exact shape"),
        (torch.ones((3, QUALITY_DIM), dtype=torch.long), TypeError, "floating point"),
        (torch.ones((3, QUALITY_DIM), dtype=torch.float64), TypeError, "same dtype"),
        (
            torch.tensor([[0.1, 0.2], [float("nan"), 0.3], [0.4, 0.5]]),
            ValueError,
            "finite",
        ),
        (
            torch.tensor([[0.1, 0.2], [float("inf"), 0.3], [0.4, 0.5]]),
            ValueError,
            "finite",
        ),
    ],
)
def test_forward_rejects_invalid_quality_features(
    features: Tensor,
    expected_exception: type[Exception],
    message: str,
) -> None:
    """Validate configured optional quality feature tensors strictly."""
    with pytest.raises(expected_exception, match=message):
        _make_estimator(with_quality=True)(
            _make_sequence(),
            _make_condition(),
            _mixed_mask(),
            features,
        )


@pytest.mark.parametrize(
    ("prior", "expected_exception", "message"),
    [
        (torch.ones(3), ValueError, "exact shape"),
        (torch.ones((3, 2)), ValueError, "exact shape"),
        (torch.ones((2, 1)), ValueError, "exact shape"),
        (torch.ones((3, 1), dtype=torch.long), TypeError, "floating point"),
        (torch.ones((3, 1), dtype=torch.float64), TypeError, "same dtype"),
        (torch.tensor([[0.2], [float("nan")], [0.8]]), ValueError, "finite"),
        (torch.tensor([[0.2], [float("inf")], [0.8]]), ValueError, "finite"),
        (torch.tensor([[0.2], [-0.01], [0.8]]), ValueError, r"\[0, 1\]"),
        (torch.tensor([[0.2], [1.01], [0.8]]), ValueError, r"\[0, 1\]"),
    ],
)
def test_forward_rejects_invalid_quality_prior(
    prior: Tensor,
    expected_exception: type[Exception],
    message: str,
) -> None:
    """Reject malformed, non-finite, and out-of-range priors without clipping."""
    with pytest.raises(expected_exception, match=message):
        _make_estimator()(
            _make_sequence(),
            _make_condition(),
            _mixed_mask(),
            speech_quality_prior=prior,
        )


@pytest.mark.parametrize("target", ["sequence_nan", "sequence_inf"])
def test_valid_nonfinite_sequence_is_rejected(target: str) -> None:
    """Reject NaN and Inf at valid speech time positions."""
    sequence = _make_sequence()
    sequence[0, 0, 1] = float("nan") if target == "sequence_nan" else float("inf")

    with pytest.raises(ValueError, match="valid time"):
        _make_estimator()(sequence, _make_condition(), _mixed_mask())


def test_padding_values_are_ignored_and_all_inputs_remain_unchanged() -> None:
    """Prevent arbitrary padding from affecting a nonzero learned score."""
    estimator = _make_estimator(with_quality=True).eval()
    _make_output_layer_nonzero(estimator)
    mask = _mixed_mask()
    baseline_sequence = _make_sequence()
    changed_sequence = baseline_sequence.clone()
    changed_sequence[0, 3] = torch.tensor(
        [float("nan"), float("inf"), float("-inf"), 1.0e30]
    )
    changed_sequence[1, 1:] = 1.0e30
    changed_sequence[2] = float("nan")
    condition = _make_condition()
    features = _make_quality_features()
    prior = _make_prior()
    originals = (
        changed_sequence.clone(),
        condition.clone(),
        mask.clone(),
        features.clone(),
        prior.clone(),
    )

    baseline = estimator(
        baseline_sequence,
        condition,
        mask,
        features,
        prior,
    )
    changed = estimator(changed_sequence, condition, mask, features, prior)

    torch.testing.assert_close(changed.speech_reliability, baseline.speech_reliability)
    torch.testing.assert_close(changed.learned_correction, baseline.learned_correction)
    for actual, expected in zip(
        (changed_sequence, condition, mask, features, prior),
        originals,
        strict=True,
    ):
        torch.testing.assert_close(actual, expected, equal_nan=True)


def test_manual_population_mean_std_and_context_order() -> None:
    """Independently verify mean/std, condition, and quality context segments."""
    estimator = _make_estimator(with_quality=True).eval()
    sequence = torch.tensor(
        [
            [
                [1.0, 2.0, 3.0, 4.0],
                [3.0, 4.0, 5.0, 6.0],
                [999.0, 999.0, 999.0, 999.0],
            ]
        ]
    )
    mask = torch.tensor([[True, True, False]])
    condition = torch.tensor([[7.0, 8.0, 9.0]])
    features = torch.tensor([[0.2, 0.4]])
    captured_context: list[Tensor] = []

    def capture_context(
        _module: nn.Module,
        inputs: tuple[Tensor, ...],
    ) -> None:
        captured_context.append(inputs[0].detach().clone())

    handle = estimator.context_network.register_forward_pre_hook(capture_context)
    try:
        estimator(sequence, condition, mask, features)
    finally:
        handle.remove()

    expected = torch.tensor(
        [[2.0, 3.0, 4.0, 5.0, 1.0, 1.0, 1.0, 1.0, 7.0, 8.0, 9.0, 0.2, 0.4]]
    )
    assert len(captured_context) == 1
    torch.testing.assert_close(captured_context[0], expected)


def test_configured_quality_features_may_be_omitted() -> None:
    """Use only speech statistics and condition when observations are absent."""
    estimator = _make_estimator(with_quality=True).eval()
    captured_context: list[Tensor] = []

    def capture_context(
        _module: nn.Module,
        inputs: tuple[Tensor, ...],
    ) -> None:
        captured_context.append(inputs[0].detach().clone())

    handle = estimator.context_network.register_forward_pre_hook(capture_context)
    try:
        output = estimator(_make_sequence(), _make_condition(), _mixed_mask())
    finally:
        handle.remove()

    assert output.score_type == "learned_gate_score"
    assert len(captured_context) == 1
    assert torch.equal(
        captured_context[0][:, -QUALITY_DIM:],
        torch.zeros((BATCH_SIZE, QUALITY_DIM)),
    )


def test_single_valid_frame_has_zero_population_std() -> None:
    """Produce finite zero std for a single valid time point."""
    estimator = _make_estimator().eval()
    sequence = _make_sequence(batch_size=1)
    mask = torch.tensor([[True, False, False, False]])
    captured_context: list[Tensor] = []

    def capture_context(
        _module: nn.Module,
        inputs: tuple[Tensor, ...],
    ) -> None:
        captured_context.append(inputs[0].detach().clone())

    handle = estimator.context_network.register_forward_pre_hook(capture_context)
    try:
        output = estimator(sequence, _make_condition(batch_size=1), mask)
    finally:
        handle.remove()

    assert output.sample_valid.item()
    assert len(captured_context) == 1
    assert torch.equal(
        captured_context[0][:, SPEECH_DIM : 2 * SPEECH_DIM],
        torch.zeros((1, SPEECH_DIM)),
    )
    assert bool(torch.isfinite(output.speech_reliability).all())


def test_controlled_prior_formula_boundaries_and_monotonicity() -> None:
    """Match the bounded-logit formula and preserve prior monotonicity."""
    estimator = _make_estimator().eval()
    output_layer = estimator.context_network[-1]
    assert isinstance(output_layer, nn.Linear)
    with torch.no_grad():
        output_layer.bias.fill_(0.4)
    sequence = _make_sequence(batch_size=4)
    sequence[:] = sequence[0]
    condition = _make_condition(batch_size=4)
    condition[:] = condition[0]
    mask = torch.ones((4, TIME_STEPS), dtype=torch.bool)
    prior = torch.tensor([[0.0], [0.2], [0.8], [1.0]])

    output = estimator(
        sequence,
        condition,
        mask,
        speech_quality_prior=prior,
    )

    expected_correction = 2.0 * torch.tanh(torch.tensor(0.4))
    protected_prior = prior.clamp(1e-4, 1.0 - 1e-4)
    independent_prior_logit = (
        torch.log(protected_prior)
        - torch.log1p(-protected_prior)
    )
    expected = torch.sigmoid(independent_prior_logit + expected_correction)
    torch.testing.assert_close(
        output.learned_correction,
        torch.full((4, 1), expected_correction),
    )
    torch.testing.assert_close(output.speech_reliability, expected)
    assert bool(
        (
            output.speech_reliability[1:]
            >= output.speech_reliability[:-1]
        ).all()
    )
    assert bool(torch.isfinite(output.speech_reliability).all())
    assert output.quality_prior is prior
    assert torch.equal(output.quality_prior, torch.tensor([[0.0], [0.2], [0.8], [1.0]]))


def test_no_prior_uses_unbounded_raw_logit_before_sigmoid() -> None:
    """Independently verify the learned gate does not sigmoid the correction."""
    estimator = SpeechReliabilityEstimator(
        SPEECH_DIM,
        CONDITION_DIM,
        hidden_dim=HIDDEN_DIM,
        dropout=0.0,
        max_logit_correction=0.1,
    ).eval()
    output_layer = estimator.context_network[-1]
    assert isinstance(output_layer, nn.Linear)
    with torch.no_grad():
        output_layer.bias.fill_(1.5)
    sequence = _make_sequence(batch_size=2)
    condition = _make_condition(batch_size=2)
    mask = torch.ones((2, TIME_STEPS), dtype=torch.bool)

    output = estimator(sequence, condition, mask)

    expected_gate = torch.sigmoid(torch.tensor(1.5))
    expected_diagnostic = 0.1 * torch.tanh(torch.tensor(1.5))
    torch.testing.assert_close(
        output.speech_reliability,
        torch.full((2, 1), expected_gate),
    )
    torch.testing.assert_close(
        output.learned_correction,
        torch.full((2, 1), expected_diagnostic),
    )
    assert output.quality_prior is None
    assert output.score_type == "learned_gate_score"


def test_prior_never_enters_learned_correction_context() -> None:
    """Keep correction identical for identical context and different priors."""
    estimator = _make_estimator().eval()
    _make_output_layer_nonzero(estimator)
    sequence = _make_sequence(batch_size=2)
    sequence[1] = sequence[0]
    condition = _make_condition(batch_size=2)
    condition[1] = condition[0]
    mask = torch.ones((2, TIME_STEPS), dtype=torch.bool)
    prior = torch.tensor([[0.1], [0.9]])

    output = estimator(
        sequence,
        condition,
        mask,
        speech_quality_prior=prior,
    )

    torch.testing.assert_close(
        output.learned_correction[0],
        output.learned_correction[1],
    )
    assert output.speech_reliability[1] > output.speech_reliability[0]


def test_correction_is_bounded_for_extreme_raw_logits() -> None:
    """Bound the diagnostic and applied correction by construction."""
    estimator = _make_estimator().eval()
    output_layer = estimator.context_network[-1]
    assert isinstance(output_layer, nn.Linear)
    for bias in (-100.0, 100.0):
        with torch.no_grad():
            output_layer.bias.fill_(bias)
        output = estimator(_make_sequence(), _make_condition(), _mixed_mask())
        assert bool((output.learned_correction.abs() <= 2.0).all())


def test_nonzero_context_parameters_make_sequence_affect_gate() -> None:
    """Use masked sequence statistics in the learned score."""
    estimator = _make_estimator().eval()
    _make_output_layer_nonzero(estimator)
    sequence = _make_sequence()
    changed_sequence = sequence.clone()
    changed_sequence[0, :3, 0] += torch.tensor([0.5, -0.7, 1.2])
    mask = _mixed_mask()

    baseline = estimator(sequence, _make_condition(), mask)
    changed = estimator(changed_sequence, _make_condition(), mask)

    assert not torch.allclose(
        baseline.speech_reliability[0],
        changed.speech_reliability[0],
    )


def test_full_padding_with_prior_and_features_is_strictly_zero() -> None:
    """Prevent quality information from reviving an invalid speech sample."""
    estimator = _make_estimator(with_quality=True).eval()
    _make_output_layer_nonzero(estimator)
    mask = torch.zeros((2, TIME_STEPS), dtype=torch.bool)
    prior = torch.tensor([[0.3], [0.9]])

    output = estimator(
        _make_sequence(batch_size=2),
        _make_condition(batch_size=2),
        mask,
        _make_quality_features(batch_size=2),
        prior,
    )

    assert torch.equal(output.sample_valid, torch.zeros(2, dtype=torch.bool))
    assert torch.equal(output.speech_reliability, torch.zeros((2, 1)))
    assert torch.equal(output.learned_correction, torch.zeros((2, 1)))
    assert output.quality_prior is prior


def test_all_padding_nan_forward_backward_is_finite_and_zero() -> None:
    """Safely backpropagate through an all-padding NaN speech batch."""
    estimator = _make_estimator(with_quality=True)
    _make_output_layer_nonzero(estimator)
    sequence = torch.full(
        (2, TIME_STEPS, SPEECH_DIM),
        float("nan"),
        requires_grad=True,
    )
    condition = _make_condition(batch_size=2, requires_grad=True)
    features = _make_quality_features(batch_size=2, requires_grad=True)
    mask = torch.zeros((2, TIME_STEPS), dtype=torch.bool)
    prior = torch.tensor([[0.0], [1.0]])

    output = estimator(sequence, condition, mask, features, prior)
    (output.speech_reliability.sum() + output.learned_correction.sum()).backward()

    assert torch.equal(output.speech_reliability, torch.zeros((2, 1)))
    assert torch.equal(output.learned_correction, torch.zeros((2, 1)))
    for tensor in (sequence, condition, features):
        assert tensor.grad is not None
        assert bool(torch.isfinite(tensor.grad).all())
        assert torch.equal(tensor.grad, torch.zeros_like(tensor.grad))
    parameter_gradients = [
        parameter.grad
        for parameter in estimator.parameters()
        if parameter.grad is not None
    ]
    assert parameter_gradients
    assert all(bool(torch.isfinite(gradient).all()) for gradient in parameter_gradients)


def test_train_dropout_changes_scores_and_eval_is_deterministic() -> None:
    """Apply dropout only in training once the output path is nonzero."""
    estimator = _make_estimator(with_quality=True, dropout=0.7)
    _make_output_layer_nonzero(estimator)
    sequence = _make_sequence(batch_size=4, time_steps=6)
    condition = _make_condition(batch_size=4)
    features = _make_quality_features(batch_size=4)
    mask = torch.ones((4, 6), dtype=torch.bool)

    estimator.train()
    first_train = estimator(sequence, condition, mask, features)
    second_train = estimator(sequence, condition, mask, features)
    estimator.eval()
    first_eval = estimator(sequence, condition, mask, features)
    second_eval = estimator(sequence, condition, mask, features)

    assert not torch.allclose(
        first_train.speech_reliability,
        second_train.speech_reliability,
    )
    torch.testing.assert_close(
        first_eval.speech_reliability,
        second_eval.speech_reliability,
    )


def test_state_dict_round_trip_preserves_nonzero_eval_outputs() -> None:
    """Restore context, correction, and gate parameters completely."""
    source = _make_estimator(with_quality=True, dropout=0.2).eval()
    _make_output_layer_nonzero(source)
    saved_state = {
        name: value.detach().clone()
        for name, value in source.state_dict().items()
    }
    restored = _make_estimator(with_quality=True, dropout=0.2).eval()
    load_result = restored.load_state_dict(saved_state)
    inputs = (
        _make_sequence(),
        _make_condition(),
        _mixed_mask(),
        _make_quality_features(),
        _make_prior(),
    )

    expected = source(*inputs)
    actual = restored(*inputs)

    assert load_result.missing_keys == []
    assert load_result.unexpected_keys == []
    torch.testing.assert_close(actual.speech_reliability, expected.speech_reliability)
    torch.testing.assert_close(actual.learned_correction, expected.learned_correction)
    assert actual.score_type == expected.score_type


def test_initial_backward_reaches_only_zero_initialized_output_layer() -> None:
    """Record the exact first-step gradient behavior of zero output weights."""
    estimator = _make_estimator(with_quality=True)
    sequence = _make_sequence(requires_grad=True)
    condition = _make_condition(requires_grad=True)
    features = _make_quality_features(requires_grad=True)
    mask = _mixed_mask()
    output_layer = estimator.context_network[-1]
    first_linear = estimator.context_network[1]
    assert isinstance(output_layer, nn.Linear)
    assert isinstance(first_linear, nn.Linear)

    output = estimator(sequence, condition, mask, features)
    output.speech_reliability.sum().backward()

    assert output_layer.weight.grad is not None
    assert output_layer.bias.grad is not None
    assert bool(torch.isfinite(output_layer.weight.grad).all())
    assert bool(output_layer.weight.grad.abs().sum() > 0)
    assert bool(output_layer.bias.grad.abs().sum() > 0)
    assert first_linear.weight.grad is not None
    assert torch.equal(
        first_linear.weight.grad,
        torch.zeros_like(first_linear.weight.grad),
    )
    early_parameters = [
        parameter
        for module in list(estimator.context_network.children())[:-1]
        for parameter in module.parameters()
    ]
    assert early_parameters
    for parameter in early_parameters:
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad).all())
        assert torch.equal(parameter.grad, torch.zeros_like(parameter.grad))
    for tensor in (sequence, condition, features):
        assert tensor.grad is not None
        assert torch.equal(tensor.grad, torch.zeros_like(tensor.grad))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_nonzero_output_weight_propagates_context_gradients(
    dtype: torch.dtype,
) -> None:
    """Backpropagate finite nonzero gradients through every valid context source."""
    estimator = _make_estimator(with_quality=True).to(dtype=dtype)
    _make_output_layer_nonzero(estimator)
    torch.manual_seed(101)
    sequence = torch.randn(
        (BATCH_SIZE, TIME_STEPS, SPEECH_DIM),
        dtype=dtype,
        requires_grad=True,
    )
    condition = torch.randn(
        (BATCH_SIZE, CONDITION_DIM),
        dtype=dtype,
        requires_grad=True,
    )
    features = torch.randn(
        (BATCH_SIZE, QUALITY_DIM),
        dtype=dtype,
        requires_grad=True,
    )
    mask = _mixed_mask()
    first_linear = estimator.context_network[1]
    assert isinstance(first_linear, nn.Linear)

    output = estimator(sequence, condition, mask, features)
    coefficients = torch.tensor([[1.0], [2.0], [3.0]], dtype=dtype)
    (output.speech_reliability * coefficients).sum().backward()

    for tensor in (sequence, condition, features):
        assert tensor.grad is not None
        assert bool(torch.isfinite(tensor.grad).all())
        assert bool(tensor.grad.abs().sum() > 0)
    assert torch.equal(
        sequence.grad[~mask],
        torch.zeros_like(sequence.grad[~mask]),
    )
    assert first_linear.weight.grad is not None
    assert bool(torch.isfinite(first_linear.weight.grad).all())
    assert bool(first_linear.weight.grad.abs().sum() > 0)


def test_stage_six_b_source_excludes_out_of_scope_identifiers() -> None:
    """Exclude prohibited enhancement and later branch assembly identifiers."""
    source = inspect.getsource(reliability_module)
    prohibited_identifiers = (
        "clean" + "_speech",
        "reconstruct" + "_waveform",
        "denoise" + "_output",
        "noise" + "_subtraction",
        "speech" + "_enhancement",
        "AntiNoise" + "SpeechBranch",
        "Speech" + "Classifier",
    )

    assert all(identifier not in source for identifier in prohibited_identifiers)
