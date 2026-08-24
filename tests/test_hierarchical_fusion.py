"""CPU tests for mask-safe hierarchical WavLM feature fusion."""

import inspect
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
import torch
from torch import Tensor, nn

import emotion_model.speech.hierarchical_fusion as fusion_module
from emotion_model.speech import (
    HierarchicalFeatureFusion,
    HierarchicalFeatureFusionOutput,
)

NUM_LAYERS = 12
WAVLM_DIM = 3
SPEECH_DIM = 4
CONDITION_DIM = 2


def _make_hidden_states(
    *,
    batch_size: int = 3,
    time_steps: int = 4,
    dtype: torch.dtype = torch.float32,
    requires_grad: bool = False,
) -> tuple[Tensor, ...]:
    """Create ordered WavLM-like states shaped H x [B, T, D]."""
    base = torch.arange(
        batch_size * time_steps * WAVLM_DIM,
        dtype=dtype,
    ).reshape(batch_size, time_steps, WAVLM_DIM)
    base = base / 10.0
    return tuple(
        (base + layer_index * 0.23).clone().requires_grad_(requires_grad)
        for layer_index in range(NUM_LAYERS)
    )


def _make_modulated_feature(
    *,
    batch_size: int = 3,
    time_steps: int = 4,
    dtype: torch.dtype = torch.float32,
    requires_grad: bool = False,
) -> Tensor:
    """Create deterministic modulated emotion features shaped [B, T, H]."""
    values = torch.arange(
        batch_size * time_steps * SPEECH_DIM,
        dtype=dtype,
    ).reshape(batch_size, time_steps, SPEECH_DIM)
    return (values / 20.0).clone().requires_grad_(requires_grad)


def _make_condition(
    *,
    batch_size: int = 3,
    dtype: torch.dtype = torch.float32,
    requires_grad: bool = False,
) -> Tensor:
    """Create finite continuous conditions shaped [B, condition_dim]."""
    values = torch.tensor(
        [[1.0, -1.0], [-0.5, 0.75], [2.0, 0.25]],
        dtype=dtype,
    )[:batch_size]
    return values.clone().requires_grad_(requires_grad)


def _mixed_mask() -> Tensor:
    """Return multi-frame, single-frame, and fully padded rows."""
    return torch.tensor(
        [
            [True, True, True, False],
            [True, False, False, False],
            [False, False, False, False],
        ]
    )


def _make_fusion(
    mode: str,
    *,
    dropout: float = 0.0,
) -> HierarchicalFeatureFusion:
    """Create a deterministic compact fusion module."""
    torch.manual_seed(61)
    return HierarchicalFeatureFusion(
        WAVLM_DIM,
        SPEECH_DIM,
        CONDITION_DIM,
        weighting_mode=mode,
        fusion_hidden_dim=5,
        dropout=dropout,
        residual_scale_init=0.1,
    )


def _condition_for_mode(mode: str, *, batch_size: int = 3) -> Tensor | None:
    """Return the required dynamic condition and no global condition."""
    return _make_condition(batch_size=batch_size) if mode == "dynamic" else None


@pytest.mark.parametrize("mode", ["global", "dynamic"])
def test_constructor_creates_all_eager_parameters(mode: str) -> None:
    """Create 12 independent projections and mode-specific weighting eagerly."""
    fusion = _make_fusion(mode)
    parameter_names = tuple(name for name, _ in fusion.named_parameters())

    assert fusion.wavlm_dim == WAVLM_DIM
    assert fusion.speech_hidden_dim == SPEECH_DIM
    assert fusion.condition_dim == CONDITION_DIM
    assert fusion.expected_num_layers == NUM_LAYERS
    assert fusion.weighting_mode == mode
    assert fusion.fusion_hidden_dim == 5
    assert len(fusion.layer_projections) == NUM_LAYERS
    assert len({id(projection) for projection in fusion.layer_projections}) == NUM_LAYERS
    assert parameter_names
    assert not any(isinstance(module, nn.LazyLinear) for module in fusion.modules())
    if mode == "global":
        assert fusion.global_layer_logits is not None
        assert fusion.dynamic_weighting is None
    else:
        assert fusion.global_layer_logits is None
        assert fusion.dynamic_weighting is not None

    fusion(
        _make_hidden_states(),
        _make_modulated_feature(),
        _mixed_mask(),
        _condition_for_mode(mode),
    )

    assert tuple(name for name, _ in fusion.named_parameters()) == parameter_names


@pytest.mark.parametrize(
    ("argument", "value", "expected_exception"),
    [
        ("wavlm_dim", 0, ValueError),
        ("wavlm_dim", True, TypeError),
        ("speech_hidden_dim", 0, ValueError),
        ("speech_hidden_dim", False, TypeError),
        ("condition_dim", 0, ValueError),
        ("condition_dim", True, TypeError),
        ("expected_num_layers", 0, ValueError),
        ("expected_num_layers", 11, ValueError),
        ("expected_num_layers", 13, ValueError),
        ("expected_num_layers", False, TypeError),
        ("fusion_hidden_dim", 0, ValueError),
        ("fusion_hidden_dim", True, TypeError),
    ],
)
def test_constructor_rejects_invalid_dimensions(
    argument: str,
    value: object,
    expected_exception: type[Exception],
) -> None:
    """Reject non-positive and boolean dimensions."""
    arguments: dict[str, Any] = {
        "wavlm_dim": WAVLM_DIM,
        "speech_hidden_dim": SPEECH_DIM,
        "condition_dim": CONDITION_DIM,
        argument: value,
    }

    with pytest.raises(expected_exception, match=argument):
        HierarchicalFeatureFusion(**arguments)


@pytest.mark.parametrize(
    ("mode", "expected_exception"),
    [
        ("sample", ValueError),
        ("GLOBAL", ValueError),
        (1, TypeError),
    ],
)
def test_constructor_rejects_invalid_weighting_mode(
    mode: object,
    expected_exception: type[Exception],
) -> None:
    """Only accept exact global and dynamic mode names."""
    with pytest.raises(expected_exception, match="weighting_mode"):
        HierarchicalFeatureFusion(
            WAVLM_DIM,
            SPEECH_DIM,
            CONDITION_DIM,
            weighting_mode=mode,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("argument", "value", "expected_exception"),
    [
        ("dropout", -0.01, ValueError),
        ("dropout", 1.01, ValueError),
        ("dropout", True, TypeError),
        ("dropout", "0.1", TypeError),
        ("residual_scale_init", -0.01, ValueError),
        ("residual_scale_init", 1.01, ValueError),
        ("residual_scale_init", float("nan"), ValueError),
        ("residual_scale_init", float("inf"), ValueError),
        ("residual_scale_init", True, TypeError),
    ],
)
def test_constructor_rejects_invalid_dropout_and_scale(
    argument: str,
    value: object,
    expected_exception: type[Exception],
) -> None:
    """Reject invalid probability and residual-scale initialization."""
    arguments: dict[str, Any] = {
        "wavlm_dim": WAVLM_DIM,
        "speech_hidden_dim": SPEECH_DIM,
        "condition_dim": CONDITION_DIM,
        argument: value,
    }

    with pytest.raises(expected_exception, match=argument):
        HierarchicalFeatureFusion(**arguments)


@pytest.mark.parametrize("mode", ["global", "dynamic"])
def test_output_shapes_masks_weights_and_full_padding(mode: str) -> None:
    """Preserve time and enforce layer-weight validity for both modes."""
    fusion = _make_fusion(mode).eval()
    hidden_states = _make_hidden_states()
    modulated_feature = _make_modulated_feature()
    valid_mask = _mixed_mask()

    output = fusion(
        hidden_states,
        modulated_feature,
        valid_mask,
        _condition_for_mode(mode),
    )

    assert isinstance(output, HierarchicalFeatureFusionOutput)
    assert output.speech_sequence.shape == (3, 4, SPEECH_DIM)
    assert output.speech_layer_weights.shape == (3, NUM_LAYERS)
    assert output.feature_attention_mask.shape == (3, 4)
    assert output.feature_attention_mask.dtype == torch.bool
    assert output.sample_valid.shape == (3,)
    assert output.sample_valid.dtype == torch.bool
    assert output.speech_sequence.dtype == hidden_states[0].dtype
    assert output.speech_layer_weights.dtype == hidden_states[0].dtype
    assert torch.equal(output.feature_attention_mask, valid_mask)
    assert torch.equal(output.sample_valid, torch.tensor([True, True, False]))
    assert torch.equal(
        output.speech_sequence[~valid_mask],
        torch.zeros((8, SPEECH_DIM)),
    )
    assert torch.equal(
        output.speech_layer_weights[2],
        torch.zeros(NUM_LAYERS),
    )
    torch.testing.assert_close(
        output.speech_layer_weights[:2].sum(dim=1),
        torch.ones(2),
    )
    assert bool((output.speech_layer_weights >= 0).all())
    assert bool(torch.isfinite(output.speech_layer_weights).all())
    assert bool(torch.isfinite(output.speech_sequence).all())
    with pytest.raises(FrozenInstanceError):
        output.sample_valid = torch.ones(3, dtype=torch.bool)


def test_global_initial_weights_are_uniform_shared_and_trainable() -> None:
    """Use one trainable dataset-wide distribution for all valid samples."""
    fusion = _make_fusion("global").eval()

    output = fusion(
        _make_hidden_states(),
        _make_modulated_feature(),
        _mixed_mask(),
    )

    expected = torch.full((NUM_LAYERS,), 1.0 / NUM_LAYERS)
    torch.testing.assert_close(output.speech_layer_weights[0], expected)
    torch.testing.assert_close(output.speech_layer_weights[1], expected)
    assert fusion.global_layer_logits is not None
    assert fusion.global_layer_logits.requires_grad


@pytest.mark.parametrize("layer_count", [11, 13])
def test_forward_rejects_wrong_layer_count(layer_count: int) -> None:
    """Require exactly 12 repeatable WavLM layer tensors."""
    fusion = _make_fusion("global")
    hidden_states = _make_hidden_states()
    supplied_states = (
        hidden_states[:11]
        if layer_count == 11
        else hidden_states + hidden_states[:1]
    )

    with pytest.raises(ValueError, match=rf"exactly 12.*received {layer_count}"):
        fusion(supplied_states, _make_modulated_feature(), _mixed_mask())


@pytest.mark.parametrize(
    "hidden_states",
    [
        "not layers",
        (state for state in _make_hidden_states()),
        (*_make_hidden_states()[:-1], object()),
    ],
)
def test_forward_rejects_nonrepeatable_or_nontensor_layers(
    hidden_states: object,
) -> None:
    """Reject strings, generators, and non-tensor layer members."""
    fusion = _make_fusion("global")

    with pytest.raises(TypeError, match="hidden_states|layer 12"):
        fusion(
            hidden_states,  # type: ignore[arg-type]
            _make_modulated_feature(),
            _mixed_mask(),
        )


@pytest.mark.parametrize(
    ("replacement", "expected_exception", "message"),
    [
        (torch.ones((3, 4)), ValueError, "exact shape"),
        (torch.ones((2, 4, WAVLM_DIM)), ValueError, "identical"),
        (torch.ones((3, 5, WAVLM_DIM)), ValueError, "identical"),
        (torch.ones((3, 4, WAVLM_DIM + 1)), ValueError, "wavlm_dim"),
        (
            torch.ones((3, 4, WAVLM_DIM), dtype=torch.long),
            TypeError,
            "floating point",
        ),
        (
            torch.ones((3, 4, WAVLM_DIM), dtype=torch.float64),
            TypeError,
            "same dtype",
        ),
    ],
)
def test_forward_rejects_invalid_hidden_layer_contract(
    replacement: Tensor,
    expected_exception: type[Exception],
    message: str,
) -> None:
    """Reject layer rank, shape, width, and dtype mismatches."""
    fusion = _make_fusion("global")
    hidden_states = list(_make_hidden_states())
    hidden_states[6] = replacement

    with pytest.raises(expected_exception, match=message):
        fusion(hidden_states, _make_modulated_feature(), _mixed_mask())


@pytest.mark.parametrize(
    ("modulated_feature", "valid_mask", "expected_exception", "message"),
    [
        (
            torch.ones((3, 4)),
            torch.ones((3, 4), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones((2, 4, SPEECH_DIM)),
            torch.ones((3, 4), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones((3, 5, SPEECH_DIM)),
            torch.ones((3, 5), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones((3, 4, SPEECH_DIM + 1)),
            torch.ones((3, 4), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones((3, 4, SPEECH_DIM), dtype=torch.long),
            torch.ones((3, 4), dtype=torch.bool),
            TypeError,
            "floating point",
        ),
        (
            torch.ones((3, 4, SPEECH_DIM), dtype=torch.float64),
            torch.ones((3, 4), dtype=torch.bool),
            TypeError,
            "same dtype",
        ),
        (
            torch.ones((3, 4, SPEECH_DIM)),
            torch.ones((3, 4)),
            TypeError,
            "torch.bool",
        ),
        (
            torch.ones((3, 4, SPEECH_DIM)),
            torch.ones((3, 3), dtype=torch.bool),
            ValueError,
            "exactly match",
        ),
    ],
)
def test_forward_rejects_invalid_modulated_feature_and_mask(
    modulated_feature: Tensor,
    valid_mask: Tensor,
    expected_exception: type[Exception],
    message: str,
) -> None:
    """Reject modulated feature and mask rank, shape, width, and dtype errors."""
    fusion = _make_fusion("global")

    with pytest.raises(expected_exception, match=message):
        fusion(_make_hidden_states(), modulated_feature, valid_mask)


@pytest.mark.parametrize(
    ("target", "bad_value", "message"),
    [
        ("hidden", float("nan"), "layer 5"),
        ("hidden", float("inf"), "layer 5"),
        ("modulated", float("nan"), "modulated_feature"),
        ("modulated", float("-inf"), "modulated_feature"),
    ],
)
def test_forward_rejects_nonfinite_valid_features(
    target: str,
    bad_value: float,
    message: str,
) -> None:
    """Reject non-finite WavLM or modulated values at valid positions."""
    fusion = _make_fusion("global")
    hidden_states = list(_make_hidden_states())
    modulated_feature = _make_modulated_feature()
    if target == "hidden":
        hidden_states[4] = hidden_states[4].clone()
        hidden_states[4][0, 0, 1] = bad_value
    else:
        modulated_feature[0, 0, 1] = bad_value

    with pytest.raises(ValueError, match=message):
        fusion(hidden_states, modulated_feature, _mixed_mask())


def test_padding_values_do_not_pollute_outputs_or_modify_inputs() -> None:
    """Sanitize arbitrary padding before and after each independent projection."""
    fusion = _make_fusion("global").eval()
    valid_mask = _mixed_mask()
    original_mask = valid_mask.clone()
    baseline_states = _make_hidden_states()
    changed_states = tuple(state.clone() for state in baseline_states)
    baseline_modulated = _make_modulated_feature()
    changed_modulated = baseline_modulated.clone()
    for layer_index, state in enumerate(changed_states):
        state[0, 3] = torch.tensor([float("nan"), float("inf"), float("-inf")])
        state[1, 1:] = 1.0e30 + layer_index
        state[2] = float("nan")
    changed_modulated[0, 3] = float("nan")
    changed_modulated[1, 1:] = 1.0e30
    changed_modulated[2] = float("nan")
    original_states = tuple(state.clone() for state in changed_states)
    original_modulated = changed_modulated.clone()

    baseline = fusion(baseline_states, baseline_modulated, valid_mask)
    changed = fusion(changed_states, changed_modulated, valid_mask)

    torch.testing.assert_close(changed.speech_sequence, baseline.speech_sequence)
    torch.testing.assert_close(
        changed.speech_layer_weights,
        baseline.speech_layer_weights,
    )
    assert torch.equal(valid_mask, original_mask)
    for state, original in zip(changed_states, original_states, strict=True):
        torch.testing.assert_close(state, original, equal_nan=True)
    torch.testing.assert_close(
        changed_modulated,
        original_modulated,
        equal_nan=True,
    )


def test_dynamic_requires_valid_condition_contract() -> None:
    """Require finite shape-, dtype-, and batch-matched dynamic conditions."""
    fusion = _make_fusion("dynamic")
    hidden_states = _make_hidden_states()
    modulated_feature = _make_modulated_feature()
    valid_mask = _mixed_mask()

    with pytest.raises(ValueError, match="required"):
        fusion(hidden_states, modulated_feature, valid_mask)
    invalid_conditions: list[tuple[Tensor, type[Exception], str]] = [
        (torch.ones((3, CONDITION_DIM, 1)), ValueError, "exact shape"),
        (torch.ones((2, CONDITION_DIM)), ValueError, "exact shape"),
        (torch.ones((3, CONDITION_DIM + 1)), ValueError, "exact shape"),
        (
            torch.ones((3, CONDITION_DIM), dtype=torch.long),
            TypeError,
            "floating point",
        ),
        (
            torch.ones((3, CONDITION_DIM), dtype=torch.float64),
            TypeError,
            "same dtype",
        ),
        (
            torch.tensor([[1.0, 0.0], [float("nan"), 1.0], [0.0, 1.0]]),
            ValueError,
            "finite",
        ),
        (
            torch.tensor([[1.0, 0.0], [float("inf"), 1.0], [0.0, 1.0]]),
            ValueError,
            "finite",
        ),
    ]
    for condition, expected_exception, message in invalid_conditions:
        with pytest.raises(expected_exception, match=message):
            fusion(hidden_states, modulated_feature, valid_mask, condition)


def test_global_validates_but_ignores_optional_condition() -> None:
    """Keep global weights and outputs independent of any supplied condition."""
    fusion = _make_fusion("global").eval()
    hidden_states = _make_hidden_states()
    modulated_feature = _make_modulated_feature()
    valid_mask = _mixed_mask()
    condition_a = _make_condition()
    condition_b = torch.tensor([[5.0, -2.0], [0.25, 7.0], [-3.0, 1.0]])

    without_condition = fusion(hidden_states, modulated_feature, valid_mask)
    with_a = fusion(hidden_states, modulated_feature, valid_mask, condition_a)
    with_b = fusion(hidden_states, modulated_feature, valid_mask, condition_b)

    torch.testing.assert_close(with_a.speech_sequence, without_condition.speech_sequence)
    torch.testing.assert_close(with_b.speech_sequence, without_condition.speech_sequence)
    torch.testing.assert_close(
        with_a.speech_layer_weights,
        without_condition.speech_layer_weights,
    )
    torch.testing.assert_close(
        with_b.speech_layer_weights,
        without_condition.speech_layer_weights,
    )
    with pytest.raises(ValueError, match="exact shape"):
        fusion(
            hidden_states,
            modulated_feature,
            valid_mask,
            torch.ones((2, CONDITION_DIM)),
        )


def test_dynamic_condition_changes_layer_weights() -> None:
    """Generate sample-specific layer distributions from continuous conditions."""
    fusion = _make_fusion("dynamic").eval()
    hidden_states = _make_hidden_states(batch_size=2)
    modulated_feature = _make_modulated_feature(batch_size=2)
    valid_mask = torch.ones((2, 4), dtype=torch.bool)
    condition = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])

    output = fusion(hidden_states, modulated_feature, valid_mask, condition)

    assert not torch.allclose(
        output.speech_layer_weights[0],
        output.speech_layer_weights[1],
    )
    torch.testing.assert_close(
        output.speech_layer_weights.sum(dim=1),
        torch.ones(2),
    )


def test_scalar_dynamic_condition_preserves_sample_variation() -> None:
    """Keep scalar condition differences instead of erasing them in normalization."""
    torch.manual_seed(71)
    fusion = HierarchicalFeatureFusion(
        WAVLM_DIM,
        SPEECH_DIM,
        condition_dim=1,
        weighting_mode="dynamic",
        fusion_hidden_dim=5,
        dropout=0.0,
    ).eval()
    hidden_states = _make_hidden_states(batch_size=2)
    modulated_feature = _make_modulated_feature(batch_size=2)
    valid_mask = torch.ones((2, hidden_states[0].shape[1]), dtype=torch.bool)
    condition = torch.tensor([[-1.0], [1.0]])

    output = fusion(hidden_states, modulated_feature, valid_mask, condition)

    assert not torch.allclose(
        output.speech_layer_weights[0],
        output.speech_layer_weights[1],
    )


def test_layer_weights_drive_ordered_hierarchical_sum() -> None:
    """Match the fusion input to an independent 12-layer weighted reference."""
    fusion = _make_fusion("global").eval()
    hidden_states = _make_hidden_states(batch_size=1)
    modulated_feature = _make_modulated_feature(batch_size=1)
    valid_mask = torch.ones((1, 4), dtype=torch.bool)
    captured_projected: list[Tensor] = []
    captured_projection_inputs: list[Tensor] = []
    captured_fusion_input: list[Tensor] = []
    handles = []

    def capture_projection(
        _module: nn.Module,
        _inputs: tuple[Tensor, ...],
        output: Tensor,
    ) -> None:
        captured_projection_inputs.append(_inputs[0].detach().clone())
        captured_projected.append(output.detach().clone())

    def capture_fusion_input(
        _module: nn.Module,
        inputs: tuple[Tensor, ...],
    ) -> None:
        captured_fusion_input.append(inputs[0].detach().clone())

    for projection in fusion.layer_projections:
        handles.append(projection.register_forward_hook(capture_projection))
    handles.append(
        fusion.fusion_network.register_forward_pre_hook(capture_fusion_input)
    )
    try:
        output = fusion(hidden_states, modulated_feature, valid_mask)
    finally:
        for handle in handles:
            handle.remove()

    assert len(captured_projected) == NUM_LAYERS
    assert len(captured_projection_inputs) == NUM_LAYERS
    assert len(captured_fusion_input) == 1
    for actual_input, expected_input in zip(
        captured_projection_inputs,
        hidden_states,
        strict=True,
    ):
        torch.testing.assert_close(actual_input, expected_input)
    expected_hierarchical = torch.zeros_like(captured_projected[0])
    for layer_index, projected_layer in enumerate(captured_projected):
        expected_hierarchical = (
            expected_hierarchical
            + output.speech_layer_weights[:, layer_index, None, None]
            * projected_layer
        )
    actual_hierarchical = captured_fusion_input[0][..., :SPEECH_DIM]
    torch.testing.assert_close(actual_hierarchical, expected_hierarchical)
    torch.testing.assert_close(
        captured_fusion_input[0][..., SPEECH_DIM:],
        modulated_feature,
    )


def test_controlled_residual_fusion_formula_uses_modulated_baseline() -> None:
    """Verify compact residual FFN fusion with a fixed final-layer bias."""
    fusion = _make_fusion("global").eval()
    output_layer = fusion.fusion_network[-1]
    assert isinstance(output_layer, nn.Linear)
    with torch.no_grad():
        output_layer.weight.zero_()
        output_layer.bias.copy_(torch.tensor([0.4, -0.2, 0.1, 0.3]))
        fusion.residual_scale.fill_(0.25)
    hidden_states = _make_hidden_states(batch_size=1)
    modulated_feature = _make_modulated_feature(batch_size=1)
    valid_mask = torch.tensor([[True, True, False, False]])

    output = fusion(hidden_states, modulated_feature, valid_mask)

    expected = modulated_feature + 0.25 * output_layer.bias
    expected = torch.where(
        valid_mask.unsqueeze(-1),
        expected,
        torch.zeros_like(expected),
    )
    torch.testing.assert_close(output.speech_sequence, expected)


def test_valid_layer_and_modulated_changes_affect_sequence() -> None:
    """Make both hierarchical and modulated sources affect valid output."""
    fusion = _make_fusion("global").eval()
    valid_mask = torch.ones((1, 4), dtype=torch.bool)
    hidden_states = _make_hidden_states(batch_size=1)
    modulated_feature = _make_modulated_feature(batch_size=1)
    baseline = fusion(hidden_states, modulated_feature, valid_mask)

    changed_states = list(state.clone() for state in hidden_states)
    changed_states[5][0, :, 0] = torch.tensor([2.0, -1.0, 4.0, 0.5])
    changed_layer = fusion(changed_states, modulated_feature, valid_mask)
    changed_modulated = fusion(
        hidden_states,
        modulated_feature + 0.5,
        valid_mask,
    )

    assert not torch.allclose(
        changed_layer.speech_sequence,
        baseline.speech_sequence,
    )
    assert not torch.allclose(
        changed_modulated.speech_sequence,
        baseline.speech_sequence,
    )


def test_single_valid_time_point_is_finite() -> None:
    """Retain a one-frame sequence without pooling or numerical failure."""
    fusion = _make_fusion("dynamic").eval()
    hidden_states = _make_hidden_states(batch_size=1)
    modulated_feature = _make_modulated_feature(batch_size=1)
    valid_mask = torch.tensor([[True, False, False, False]])

    output = fusion(
        hidden_states,
        modulated_feature,
        valid_mask,
        _make_condition(batch_size=1),
    )

    assert output.sample_valid.item()
    assert bool(torch.isfinite(output.speech_sequence).all())
    assert torch.equal(
        output.speech_sequence[0, 1:],
        torch.zeros((3, SPEECH_DIM)),
    )


@pytest.mark.parametrize("mode", ["global", "dynamic"])
def test_train_dropout_changes_outputs_and_eval_is_deterministic(mode: str) -> None:
    """Apply fusion and dynamic-weight dropout only during training."""
    fusion = _make_fusion(mode, dropout=0.5)
    hidden_states = _make_hidden_states(batch_size=2, time_steps=6)
    modulated_feature = _make_modulated_feature(batch_size=2, time_steps=6)
    valid_mask = torch.ones((2, 6), dtype=torch.bool)
    condition = _condition_for_mode(mode, batch_size=2)

    fusion.train()
    first_train = fusion(hidden_states, modulated_feature, valid_mask, condition)
    second_train = fusion(hidden_states, modulated_feature, valid_mask, condition)
    fusion.eval()
    first_eval = fusion(hidden_states, modulated_feature, valid_mask, condition)
    second_eval = fusion(hidden_states, modulated_feature, valid_mask, condition)

    assert not torch.allclose(
        first_train.speech_sequence,
        second_train.speech_sequence,
    )
    torch.testing.assert_close(
        first_eval.speech_sequence,
        second_eval.speech_sequence,
    )
    torch.testing.assert_close(
        first_eval.speech_layer_weights,
        second_eval.speech_layer_weights,
    )


@pytest.mark.parametrize("mode", ["global", "dynamic"])
def test_state_dict_round_trip_preserves_eval_outputs(mode: str) -> None:
    """Restore all layer projections, weighting, fusion, and scale parameters."""
    source = _make_fusion(mode, dropout=0.2).eval()
    saved_state = {
        name: value.detach().clone()
        for name, value in source.state_dict().items()
    }
    torch.manual_seed(67)
    restored = HierarchicalFeatureFusion(
        WAVLM_DIM,
        SPEECH_DIM,
        CONDITION_DIM,
        weighting_mode=mode,
        fusion_hidden_dim=5,
        dropout=0.2,
        residual_scale_init=0.1,
    ).eval()
    load_result = restored.load_state_dict(saved_state)
    hidden_states = _make_hidden_states()
    modulated_feature = _make_modulated_feature()
    valid_mask = _mixed_mask()
    condition = _condition_for_mode(mode)

    expected = source(hidden_states, modulated_feature, valid_mask, condition)
    actual = restored(hidden_states, modulated_feature, valid_mask, condition)

    assert load_result.missing_keys == []
    assert load_result.unexpected_keys == []
    torch.testing.assert_close(actual.speech_sequence, expected.speech_sequence)
    torch.testing.assert_close(
        actual.speech_layer_weights,
        expected.speech_layer_weights,
    )
    assert torch.equal(actual.feature_attention_mask, expected.feature_attention_mask)
    assert torch.equal(actual.sample_valid, expected.sample_valid)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_global_gradients_reach_all_sources_and_parameters(dtype: torch.dtype) -> None:
    """Backpropagate through projections, global logits, fusion, and inputs."""
    fusion = _make_fusion("global").to(dtype=dtype)
    hidden_states = _make_hidden_states(
        batch_size=2,
        dtype=dtype,
        requires_grad=True,
    )
    modulated_feature = _make_modulated_feature(
        batch_size=2,
        dtype=dtype,
        requires_grad=True,
    )
    valid_mask = torch.tensor(
        [
            [True, True, True, False],
            [True, False, False, False],
        ]
    )

    output = fusion(hidden_states, modulated_feature, valid_mask)
    coefficients = torch.arange(
        output.speech_sequence.numel(),
        dtype=dtype,
    ).reshape_as(output.speech_sequence)
    (output.speech_sequence * coefficients).sum().backward()

    for hidden_state in hidden_states:
        assert hidden_state.grad is not None
        assert bool(torch.isfinite(hidden_state.grad).all())
        assert bool(hidden_state.grad[valid_mask].abs().sum() > 0)
        assert torch.equal(
            hidden_state.grad[~valid_mask],
            torch.zeros_like(hidden_state.grad[~valid_mask]),
        )
    assert modulated_feature.grad is not None
    assert bool(torch.isfinite(modulated_feature.grad).all())
    assert bool(modulated_feature.grad[valid_mask].abs().sum() > 0)
    assert torch.equal(
        modulated_feature.grad[~valid_mask],
        torch.zeros_like(modulated_feature.grad[~valid_mask]),
    )
    for projection in fusion.layer_projections:
        projection_gradients: list[Tensor] = []
        for parameter in projection.parameters():
            assert parameter.grad is not None
            assert bool(torch.isfinite(parameter.grad).all())
            projection_gradients.append(parameter.grad)
        assert any(
            bool(gradient.abs().sum() > 0)
            for gradient in projection_gradients
        )
    assert fusion.global_layer_logits is not None
    assert fusion.global_layer_logits.grad is not None
    assert bool(torch.isfinite(fusion.global_layer_logits.grad).all())
    assert bool(fusion.global_layer_logits.grad.abs().sum() > 0)
    fusion_gradients: list[Tensor] = []
    for parameter in fusion.fusion_network.parameters():
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad).all())
        fusion_gradients.append(parameter.grad)
    assert any(bool(gradient.abs().sum() > 0) for gradient in fusion_gradients)
    assert fusion.residual_scale.grad is not None
    assert bool(torch.isfinite(fusion.residual_scale.grad).all())
    assert bool(fusion.residual_scale.grad.abs().sum() > 0)


def test_dynamic_gradients_reach_condition_and_weighting_network() -> None:
    """Backpropagate through sample-specific condition-generated weights."""
    fusion = _make_fusion("dynamic")
    hidden_states = _make_hidden_states(batch_size=2)
    modulated_feature = _make_modulated_feature(batch_size=2)
    valid_mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
        ]
    )
    condition = _make_condition(batch_size=2, requires_grad=True)

    output = fusion(hidden_states, modulated_feature, valid_mask, condition)
    coefficients = torch.arange(
        output.speech_sequence.numel(),
        dtype=output.speech_sequence.dtype,
    ).reshape_as(output.speech_sequence)
    (output.speech_sequence * coefficients).sum().backward()

    assert condition.grad is not None
    assert bool(torch.isfinite(condition.grad).all())
    assert bool(condition.grad.abs().sum() > 0)
    assert fusion.dynamic_weighting is not None
    computed_gradients = [
        parameter.grad
        for parameter in fusion.dynamic_weighting.parameters()
        if parameter.grad is not None
    ]
    assert computed_gradients
    assert all(bool(torch.isfinite(gradient).all()) for gradient in computed_gradients)
    assert any(bool(gradient.abs().sum() > 0) for gradient in computed_gradients)
    dynamic_linear_layers = [
        module
        for module in fusion.dynamic_weighting.modules()
        if isinstance(module, nn.Linear)
    ]
    assert len(dynamic_linear_layers) == 2
    for linear_layer in dynamic_linear_layers:
        assert linear_layer.weight.grad is not None
        assert bool(torch.isfinite(linear_layer.weight.grad).all())
        assert bool(linear_layer.weight.grad.abs().sum() > 0)


@pytest.mark.parametrize("mode", ["global", "dynamic"])
def test_all_padding_nan_inputs_have_finite_zero_forward_backward(mode: str) -> None:
    """Prevent NaN and bias leakage for completely invalid speech batches."""
    fusion = _make_fusion(mode)
    hidden_states = tuple(
        torch.full(
            (2, 4, WAVLM_DIM),
            float("nan"),
            requires_grad=True,
        )
        for _ in range(NUM_LAYERS)
    )
    modulated_feature = torch.full(
        (2, 4, SPEECH_DIM),
        float("nan"),
        requires_grad=True,
    )
    valid_mask = torch.zeros((2, 4), dtype=torch.bool)
    condition = (
        _make_condition(batch_size=2, requires_grad=True)
        if mode == "dynamic"
        else None
    )

    output = fusion(
        hidden_states,
        modulated_feature,
        valid_mask,
        condition,
    )
    (output.speech_sequence.sum() + output.speech_layer_weights.sum()).backward()

    assert torch.equal(output.sample_valid, torch.zeros(2, dtype=torch.bool))
    assert torch.equal(
        output.speech_sequence,
        torch.zeros((2, 4, SPEECH_DIM)),
    )
    assert torch.equal(
        output.speech_layer_weights,
        torch.zeros((2, NUM_LAYERS)),
    )
    for hidden_state in hidden_states:
        assert hidden_state.grad is not None
        assert bool(torch.isfinite(hidden_state.grad).all())
        assert torch.equal(hidden_state.grad, torch.zeros_like(hidden_state.grad))
    assert modulated_feature.grad is not None
    assert bool(torch.isfinite(modulated_feature.grad).all())
    assert torch.equal(
        modulated_feature.grad,
        torch.zeros_like(modulated_feature.grad),
    )
    if condition is not None:
        assert condition.grad is not None
        assert bool(torch.isfinite(condition.grad).all())
        assert torch.equal(condition.grad, torch.zeros_like(condition.grad))
    computed_gradients = [
        parameter.grad
        for parameter in fusion.parameters()
        if parameter.grad is not None
    ]
    assert computed_gradients
    assert all(bool(torch.isfinite(gradient).all()) for gradient in computed_gradients)


def test_stage_six_a_source_excludes_out_of_scope_identifiers() -> None:
    """Exclude prohibited enhancement and later speech-branch business names."""
    source = inspect.getsource(fusion_module)
    prohibited_identifiers = (
        "clean" + "_speech",
        "reconstruct" + "_waveform",
        "denoise" + "_output",
        "noise" + "_subtraction",
        "speech" + "_enhancement",
        "Speech" + "ReliabilityEstimator",
        "AntiNoise" + "SpeechBranch",
    )

    assert all(identifier not in source for identifier in prohibited_identifiers)
