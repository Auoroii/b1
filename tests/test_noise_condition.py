"""CPU tests for continuous acoustic/noise-condition encoding."""

from dataclasses import FrozenInstanceError
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from emotion_model.speech import NoiseConditionEncoder, NoiseConditionOutput

NUM_LAYERS = 12
INPUT_DIM = 3
NOISE_DIM = 5


def _make_hidden_states(
    *,
    batch_size: int = 3,
    time_steps: int = 4,
    input_dim: int = INPUT_DIM,
    dtype: torch.dtype = torch.float32,
    requires_grad: bool = False,
) -> tuple[Tensor, ...]:
    """Create deterministic floating states shaped H x [B, T, D]."""
    base = torch.arange(
        batch_size * time_steps * input_dim,
        dtype=dtype,
    ).reshape(batch_size, time_steps, input_dim)
    base = base / 10.0
    return tuple(
        (base + layer_index * 0.17).clone().requires_grad_(requires_grad)
        for layer_index in range(NUM_LAYERS)
    )


def _mixed_validity_mask() -> Tensor:
    """Return valid, single-frame, and fully padded sample masks."""
    return torch.tensor(
        [
            [True, True, True, False],
            [True, False, False, False],
            [False, False, False, False],
        ]
    )


def _make_encoder(
    *,
    input_dim: int = INPUT_DIM,
    noise_dim: int = NOISE_DIM,
    quality_feature_dim: int | None = None,
    projection_hidden_dim: int | None = None,
) -> NoiseConditionEncoder:
    """Construct a deterministic encoder without dropout."""
    torch.manual_seed(19)
    return NoiseConditionEncoder(
        input_dim,
        noise_dim,
        quality_feature_dim=quality_feature_dim,
        projection_hidden_dim=projection_hidden_dim,
        dropout=0.0,
    )


def test_constructor_creates_all_parameters_before_forward() -> None:
    """Create shared, attention, and optional quality modules eagerly."""
    encoder = _make_encoder(
        quality_feature_dim=4,
        projection_hidden_dim=7,
    )
    parameter_names_before = tuple(name for name, _ in encoder.named_parameters())

    assert encoder.input_dim == INPUT_DIM
    assert encoder.noise_dim == NOISE_DIM
    assert encoder.expected_num_layers == NUM_LAYERS
    assert encoder.quality_feature_dim == 4
    assert encoder.projection_hidden_dim == 7
    assert parameter_names_before
    assert not any(isinstance(module, nn.LazyLinear) for module in encoder.modules())

    encoder(_make_hidden_states(), _mixed_validity_mask())

    assert tuple(name for name, _ in encoder.named_parameters()) == parameter_names_before


@pytest.mark.parametrize(
    ("argument", "value", "expected_exception"),
    [
        ("input_dim", 0, ValueError),
        ("input_dim", -1, ValueError),
        ("input_dim", True, TypeError),
        ("noise_dim", 0, ValueError),
        ("noise_dim", -2, ValueError),
        ("expected_num_layers", 0, ValueError),
        ("expected_num_layers", False, TypeError),
        ("quality_feature_dim", 0, ValueError),
        ("quality_feature_dim", -1, ValueError),
        ("projection_hidden_dim", 0, ValueError),
        ("projection_hidden_dim", -1, ValueError),
    ],
)
def test_constructor_rejects_invalid_dimensions(
    argument: str,
    value: object,
    expected_exception: type[Exception],
) -> None:
    """Reject non-positive and boolean dimension arguments."""
    arguments: dict[str, Any] = {
        "input_dim": INPUT_DIM,
        "noise_dim": NOISE_DIM,
        argument: value,
    }

    with pytest.raises(expected_exception, match=argument):
        NoiseConditionEncoder(**arguments)


@pytest.mark.parametrize(
    ("dropout", "expected_exception"),
    [
        (-0.01, ValueError),
        (1.01, ValueError),
        (True, TypeError),
        ("0.1", TypeError),
    ],
)
def test_constructor_rejects_invalid_dropout(
    dropout: object,
    expected_exception: type[Exception],
) -> None:
    """Reject dropout outside PyTorch's legal interval or invalid types."""
    with pytest.raises(expected_exception, match="dropout"):
        NoiseConditionEncoder(INPUT_DIM, NOISE_DIM, dropout=dropout)  # type: ignore[arg-type]


@pytest.mark.parametrize("dropout", [0.0, 1.0])
def test_constructor_accepts_dropout_interval_endpoints(dropout: float) -> None:
    """Accept both legal dropout endpoints."""
    encoder = NoiseConditionEncoder(INPUT_DIM, NOISE_DIM, dropout=dropout)

    assert isinstance(encoder, NoiseConditionEncoder)


def test_output_shapes_validity_attention_constraints_and_frozen_dataclass() -> None:
    """Return finite typed outputs and exact all-padding behavior."""
    encoder = _make_encoder()
    hidden_states = _make_hidden_states()
    valid_mask = _mixed_validity_mask()

    output = encoder(hidden_states, valid_mask)

    assert isinstance(output, NoiseConditionOutput)
    assert output.noise_condition.shape == (3, NOISE_DIM)
    assert output.noise_layer_weights.shape == (3, NUM_LAYERS)
    assert output.sample_valid.shape == (3,)
    assert output.noise_condition.dtype == hidden_states[0].dtype
    assert output.noise_layer_weights.dtype == hidden_states[0].dtype
    assert output.sample_valid.dtype == torch.bool
    assert output.noise_condition.device == hidden_states[0].device
    assert output.noise_layer_weights.device == hidden_states[0].device
    assert output.sample_valid.device == hidden_states[0].device
    assert torch.equal(output.sample_valid, torch.tensor([True, True, False]))
    torch.testing.assert_close(
        output.noise_layer_weights[:2].sum(dim=1),
        torch.ones(2),
    )
    assert bool((output.noise_layer_weights >= 0).all())
    assert torch.equal(
        output.noise_layer_weights[2],
        torch.zeros(NUM_LAYERS),
    )
    assert torch.equal(output.noise_condition[2], torch.zeros(NOISE_DIM))
    assert bool(torch.isfinite(output.noise_condition).all())
    assert bool(torch.isfinite(output.noise_layer_weights).all())
    with pytest.raises(FrozenInstanceError):
        output.sample_valid = torch.ones(3, dtype=torch.bool)


@pytest.mark.parametrize("layer_count", [11, 13])
def test_forward_rejects_incorrect_layer_count(layer_count: int) -> None:
    """Require exactly the configured 12 Transformer states."""
    encoder = _make_encoder()
    hidden_states = _make_hidden_states()
    supplied_states = (
        hidden_states[:layer_count]
        if layer_count == 11
        else hidden_states + hidden_states[:1]
    )

    with pytest.raises(ValueError, match=rf"exactly 12.*received {layer_count}"):
        encoder(supplied_states, _mixed_validity_mask())


@pytest.mark.parametrize(
    "hidden_states",
    [
        "not tensor layers",
        (item for item in _make_hidden_states()),
        (*_make_hidden_states()[:-1], object()),
    ],
)
def test_forward_rejects_non_sequence_or_non_tensor_layers(
    hidden_states: object,
) -> None:
    """Reject strings, generators, and non-tensor layer elements."""
    encoder = _make_encoder()

    with pytest.raises(TypeError, match="hidden_states|layer 12"):
        encoder(hidden_states, _mixed_validity_mask())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        (torch.ones((3, 4)), "exact shape"),
        (torch.ones((2, 4, INPUT_DIM)), "identical"),
        (torch.ones((3, 5, INPUT_DIM)), "identical"),
        (torch.ones((3, 4, INPUT_DIM + 1)), "input_dim"),
    ],
)
def test_forward_rejects_inconsistent_layer_shapes(
    replacement: Tensor,
    message: str,
) -> None:
    """Reject rank, batch, time, and hidden-width mismatches."""
    encoder = _make_encoder()
    hidden_states = list(_make_hidden_states())
    hidden_states[6] = replacement

    with pytest.raises(ValueError, match=message):
        encoder(hidden_states, _mixed_validity_mask())


def test_forward_rejects_nonfloating_and_mixed_hidden_dtypes() -> None:
    """Require floating states with one shared dtype."""
    encoder = _make_encoder()
    integer_states = list(_make_hidden_states())
    integer_states[4] = torch.ones((3, 4, INPUT_DIM), dtype=torch.long)
    with pytest.raises(TypeError, match="floating point"):
        encoder(integer_states, _mixed_validity_mask())

    mixed_states = list(_make_hidden_states())
    mixed_states[4] = mixed_states[4].double()
    with pytest.raises(TypeError, match="same dtype"):
        encoder(mixed_states, _mixed_validity_mask())


@pytest.mark.parametrize(
    ("valid_mask", "expected_exception", "message"),
    [
        (torch.ones((3, 4)), TypeError, "torch.bool"),
        (torch.ones((3, 4, 1), dtype=torch.bool), ValueError, "exact shape"),
        (torch.ones((3, 3), dtype=torch.bool), ValueError, "exactly match"),
    ],
)
def test_forward_rejects_invalid_feature_masks(
    valid_mask: Tensor,
    expected_exception: type[Exception],
    message: str,
) -> None:
    """Reject non-boolean, wrong-rank, and mismatched masks without broadcast."""
    encoder = _make_encoder()

    with pytest.raises(expected_exception, match=message):
        encoder(_make_hidden_states(), valid_mask)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_forward_rejects_nonfinite_valid_hidden_values(bad_value: float) -> None:
    """Reject non-finite hidden values at a True mask position."""
    encoder = _make_encoder()
    hidden_states = list(_make_hidden_states())
    hidden_states[8] = hidden_states[8].clone()
    hidden_states[8][0, 0, 1] = bad_value

    with pytest.raises(ValueError, match=r"layer 9.*valid feature"):
        encoder(hidden_states, _mixed_validity_mask())


def test_padding_nonfinite_and_extreme_values_do_not_affect_outputs_or_inputs() -> None:
    """Ignore arbitrary padding contents without modifying caller tensors."""
    encoder = _make_encoder().eval()
    valid_mask = _mixed_validity_mask()
    original_mask = valid_mask.clone()
    baseline_states = _make_hidden_states()
    changed_states = tuple(state.clone() for state in baseline_states)
    for layer_index, state in enumerate(changed_states):
        state[0, 3] = torch.tensor([float("nan"), float("inf"), float("-inf")])
        state[1, 1:] = 1.0e30 + layer_index
        state[2] = float("nan")
    original_changed = tuple(state.clone() for state in changed_states)

    baseline = encoder(baseline_states, valid_mask)
    changed = encoder(changed_states, valid_mask)

    torch.testing.assert_close(changed.noise_condition, baseline.noise_condition)
    torch.testing.assert_close(
        changed.noise_layer_weights,
        baseline.noise_layer_weights,
    )
    assert torch.equal(changed.sample_valid, baseline.sample_valid)
    assert torch.equal(valid_mask, original_mask)
    for state, original in zip(changed_states, original_changed, strict=True):
        torch.testing.assert_close(state, original, equal_nan=True)


@pytest.mark.parametrize(
    ("values", "valid_mask", "expected_statistics"),
    [
        ([1.0, 3.0, 999.0], [True, True, False], [2.0, 1.0]),
        ([5.0, float("nan")], [True, False], [5.0, 0.0]),
    ],
)
def test_masked_population_mean_std_are_passed_to_shared_projection(
    values: list[float],
    valid_mask: list[bool],
    expected_statistics: list[float],
) -> None:
    """Observe exact masked mean/population-std inputs to the shared projection."""
    encoder = _make_encoder(input_dim=1, noise_dim=2).eval()
    base = torch.tensor(values).reshape(1, len(values), 1)
    hidden_states = tuple(base + layer_index for layer_index in range(NUM_LAYERS))
    mask = torch.tensor([valid_mask])
    captured_inputs: list[Tensor] = []

    def capture_projection_input(
        _module: nn.Module,
        inputs: tuple[Tensor, ...],
    ) -> None:
        captured_inputs.append(inputs[0].detach().clone())

    handle = encoder.layer_projection.register_forward_pre_hook(capture_projection_input)
    try:
        output = encoder(hidden_states, mask)
    finally:
        handle.remove()

    assert len(captured_inputs) == 1
    expected = torch.tensor(
        [
            [
                [
                    expected_statistics[0] + layer_index,
                    expected_statistics[1],
                ]
                for layer_index in range(NUM_LAYERS)
            ]
        ]
    )
    torch.testing.assert_close(captured_inputs[0], expected)
    assert bool(torch.isfinite(output.noise_condition).all())


def test_changing_one_layer_valid_content_changes_condition() -> None:
    """Make an individual WavLM layer participate in learned aggregation."""
    encoder = _make_encoder().eval()
    valid_mask = torch.ones((1, 4), dtype=torch.bool)
    baseline_states = _make_hidden_states(batch_size=1)
    changed_states = list(state.clone() for state in baseline_states)
    changed_states[5][0, :, 0] = torch.tensor([0.0, 12.0, -4.0, 7.0])

    baseline = encoder(baseline_states, valid_mask)
    changed = encoder(changed_states, valid_mask)

    assert not torch.allclose(changed.noise_condition, baseline.noise_condition)


def test_attention_weights_are_used_in_the_reported_condition() -> None:
    """Match the public condition to an independent weighted-layer reference."""
    encoder = _make_encoder().eval()
    hidden_states = _make_hidden_states(batch_size=2)
    valid_mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
        ]
    )
    captured_representations: list[Tensor] = []

    def capture_projected_layers(
        _module: nn.Module,
        _inputs: tuple[Tensor, ...],
        output: Tensor,
    ) -> None:
        captured_representations.append(output.detach().clone())

    handle = encoder.layer_projection.register_forward_hook(capture_projected_layers)
    try:
        output = encoder(hidden_states, valid_mask)
    finally:
        handle.remove()

    assert len(captured_representations) == 1
    expected_condition = torch.sum(
        output.noise_layer_weights.unsqueeze(-1) * captured_representations[0],
        dim=1,
    )
    torch.testing.assert_close(output.noise_condition, expected_condition)


def test_identical_layers_produce_uniform_trainable_attention() -> None:
    """Handle identical layer inputs with finite uniform learned attention."""
    encoder = _make_encoder()
    base = _make_hidden_states(batch_size=1)[0]
    hidden_states = tuple(base.clone().requires_grad_() for _ in range(NUM_LAYERS))
    valid_mask = torch.ones((1, 4), dtype=torch.bool)

    output = encoder(hidden_states, valid_mask)
    output.noise_condition.square().sum().backward()

    torch.testing.assert_close(
        output.noise_layer_weights,
        torch.full((1, NUM_LAYERS), 1.0 / NUM_LAYERS),
    )
    assert all(state.grad is not None for state in hidden_states)


def test_dropout_is_train_only_and_eval_is_deterministic() -> None:
    """Apply projection dropout in train mode and disable it in eval mode."""
    torch.manual_seed(29)
    encoder = NoiseConditionEncoder(
        INPUT_DIM,
        NOISE_DIM,
        dropout=1.0,
    )
    hidden_states = _make_hidden_states(batch_size=1)
    valid_mask = torch.ones((1, 4), dtype=torch.bool)

    encoder.train()
    training_output = encoder(hidden_states, valid_mask)
    encoder.eval()
    first_eval = encoder(hidden_states, valid_mask)
    second_eval = encoder(hidden_states, valid_mask)

    assert torch.equal(training_output.noise_condition, torch.zeros((1, NOISE_DIM)))
    assert not torch.equal(first_eval.noise_condition, torch.zeros((1, NOISE_DIM)))
    torch.testing.assert_close(
        first_eval.noise_condition,
        second_eval.noise_condition,
    )
    torch.testing.assert_close(
        first_eval.noise_layer_weights,
        second_eval.noise_layer_weights,
    )


def test_unconfigured_quality_features_are_rejected() -> None:
    """Reject quality observations when no quality dimension was configured."""
    encoder = _make_encoder()

    with pytest.raises(ValueError, match="must be None"):
        encoder(
            _make_hidden_states(),
            _mixed_validity_mask(),
            torch.ones((3, 4)),
        )


def test_configured_quality_features_may_be_omitted() -> None:
    """Use only the learned condition when no quality observation is supplied."""
    encoder = _make_encoder(quality_feature_dim=4)

    output = encoder(_make_hidden_states(), _mixed_validity_mask())

    assert output.noise_condition.shape == (3, NOISE_DIM)
    assert torch.equal(output.noise_condition[2], torch.zeros(NOISE_DIM))


@pytest.mark.parametrize(
    ("quality_features", "expected_exception", "message"),
    [
        (torch.ones((3, 4, 1)), ValueError, "exact shape"),
        (torch.ones((3, 3)), ValueError, "exact shape"),
        (torch.ones((2, 4)), ValueError, "exact shape"),
        (torch.ones((3, 4), dtype=torch.long), TypeError, "floating point"),
        (torch.ones((3, 4), dtype=torch.float64), TypeError, "same dtype"),
        (
            torch.tensor(
                [
                    [0.0, 1.0, 2.0, 3.0],
                    [0.0, float("nan"), 2.0, 3.0],
                    [0.0, 1.0, 2.0, 3.0],
                ]
            ),
            ValueError,
            "finite",
        ),
        (
            torch.tensor(
                [
                    [0.0, 1.0, 2.0, 3.0],
                    [0.0, float("inf"), 2.0, 3.0],
                    [0.0, 1.0, 2.0, 3.0],
                ]
            ),
            ValueError,
            "finite",
        ),
    ],
)
def test_forward_rejects_invalid_quality_features(
    quality_features: Tensor,
    expected_exception: type[Exception],
    message: str,
) -> None:
    """Reject quality rank, shape, batch, dtype, and finite-value errors."""
    encoder = _make_encoder(quality_feature_dim=4)

    with pytest.raises(expected_exception, match=message):
        encoder(
            _make_hidden_states(),
            _mixed_validity_mask(),
            quality_features,
        )


def test_quality_features_have_small_initial_effect_and_do_not_modify_inputs() -> None:
    """Apply observable quality through the small initialized learnable scale."""
    encoder = _make_encoder(quality_feature_dim=4).eval()
    hidden_states = _make_hidden_states()
    valid_mask = _mixed_validity_mask()
    quality_a = torch.zeros((3, 4))
    quality_b = torch.tensor(
        [
            [1.0, -1.0, 0.5, 2.0],
            [-0.5, 0.25, 2.0, -1.0],
            [3.0, -2.0, 1.0, 0.0],
        ]
    )
    original_quality_b = quality_b.clone()
    assert encoder.quality_scale is not None

    without_observation = encoder(hidden_states, valid_mask)
    with_quality_a = encoder(hidden_states, valid_mask, quality_a)
    with_quality_b = encoder(hidden_states, valid_mask, quality_b)

    torch.testing.assert_close(
        encoder.quality_scale.detach(),
        torch.tensor(0.01),
    )
    assert not torch.allclose(
        with_quality_a.noise_condition[:2],
        with_quality_b.noise_condition[:2],
    )
    quality_delta = (
        with_quality_b.noise_condition[:2]
        - without_observation.noise_condition[:2]
    )
    assert float(quality_delta.detach().abs().max()) < 0.02
    assert torch.equal(with_quality_b.noise_condition[2], torch.zeros(NOISE_DIM))
    assert torch.equal(quality_b, original_quality_b)


def test_state_dict_round_trip_preserves_quality_condition_outputs() -> None:
    """Save and restore all eager projection, attention, and quality parameters."""
    source = _make_encoder(
        quality_feature_dim=4,
        projection_hidden_dim=7,
    ).eval()
    saved_state = {
        name: value.detach().clone()
        for name, value in source.state_dict().items()
    }
    torch.manual_seed(31)
    restored = NoiseConditionEncoder(
        INPUT_DIM,
        NOISE_DIM,
        quality_feature_dim=4,
        projection_hidden_dim=7,
        dropout=0.0,
    ).eval()
    load_result = restored.load_state_dict(saved_state)
    hidden_states = _make_hidden_states()
    valid_mask = _mixed_validity_mask()
    quality_features = torch.tensor(
        [
            [1.0, -1.0, 0.5, 2.0],
            [-0.5, 0.25, 2.0, -1.0],
            [3.0, -2.0, 1.0, 0.0],
        ]
    )

    expected = source(hidden_states, valid_mask, quality_features)
    actual = restored(hidden_states, valid_mask, quality_features)

    assert load_result.missing_keys == []
    assert load_result.unexpected_keys == []
    torch.testing.assert_close(actual.noise_condition, expected.noise_condition)
    torch.testing.assert_close(
        actual.noise_layer_weights,
        expected.noise_layer_weights,
    )
    assert torch.equal(actual.sample_valid, expected.sample_valid)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_core_gradients_are_finite_for_float32_and_float64(
    dtype: torch.dtype,
) -> None:
    """Backpropagate to every hidden layer, shared projection, and attention."""
    encoder = _make_encoder().to(dtype=dtype)
    hidden_states = _make_hidden_states(
        batch_size=2,
        dtype=dtype,
        requires_grad=True,
    )
    valid_mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
        ]
    )

    output = encoder(hidden_states, valid_mask)
    output.noise_condition.square().sum().backward()

    for hidden_state in hidden_states:
        assert hidden_state.grad is not None
        assert bool(torch.isfinite(hidden_state.grad).all())
    for parameter in encoder.layer_projection.parameters():
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad).all())
    for parameter in encoder.layer_attention.parameters():
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad).all())


def test_quality_gradients_reach_input_projection_and_scale() -> None:
    """Backpropagate through every configured quality-fusion component."""
    encoder = _make_encoder(quality_feature_dim=4)
    hidden_states = _make_hidden_states(batch_size=2)
    valid_mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
        ]
    )
    quality_features = torch.tensor(
        [[1.0, -1.0, 0.5, 2.0], [-0.5, 0.25, 2.0, -1.0]],
        requires_grad=True,
    )

    output = encoder(hidden_states, valid_mask, quality_features)
    output.noise_condition.square().sum().backward()

    assert quality_features.grad is not None
    assert bool(torch.isfinite(quality_features.grad).all())
    assert bool(quality_features.grad.abs().sum() > 0)
    assert encoder.quality_projection is not None
    for parameter in encoder.quality_projection.parameters():
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad).all())
    assert encoder.quality_scale is not None
    assert encoder.quality_scale.grad is not None
    assert bool(torch.isfinite(encoder.quality_scale.grad).all())


def test_all_padding_backward_is_finite_with_quality_features() -> None:
    """Keep an all-invalid batch graph-connected without NaN gradients."""
    encoder = _make_encoder(quality_feature_dim=4)
    hidden_states = tuple(
        torch.full(
            (2, 4, INPUT_DIM),
            float("nan"),
            requires_grad=True,
        )
        for _ in range(NUM_LAYERS)
    )
    valid_mask = torch.zeros((2, 4), dtype=torch.bool)
    quality_features = torch.randn((2, 4), requires_grad=True)

    output = encoder(hidden_states, valid_mask, quality_features)
    (output.noise_condition.sum() + output.noise_layer_weights.sum()).backward()

    assert torch.equal(output.sample_valid, torch.zeros(2, dtype=torch.bool))
    assert torch.equal(output.noise_condition, torch.zeros((2, NOISE_DIM)))
    assert torch.equal(
        output.noise_layer_weights,
        torch.zeros((2, NUM_LAYERS)),
    )
    for hidden_state in hidden_states:
        assert hidden_state.grad is not None
        assert bool(torch.isfinite(hidden_state.grad).all())
    assert quality_features.grad is not None
    assert bool(torch.isfinite(quality_features.grad).all())
    computed_gradients = [
        parameter.grad
        for parameter in encoder.parameters()
        if parameter.grad is not None
    ]
    assert computed_gradients
    assert all(bool(torch.isfinite(gradient).all()) for gradient in computed_gradients)
