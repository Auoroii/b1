"""CPU tests for mask-safe temporal speech emotion representations."""

from dataclasses import FrozenInstanceError
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from emotion_model.speech import (
    EmotionRepresentationLearner,
    EmotionRepresentationOutput,
)

INPUT_DIM = 3
SPEECH_HIDDEN_DIM = 4


def _make_hidden_state(
    *,
    batch_size: int = 3,
    time_steps: int = 4,
    dtype: torch.dtype = torch.float32,
    requires_grad: bool = False,
) -> Tensor:
    """Create deterministic input shaped [B, T, input_dim]."""
    values = torch.arange(
        batch_size * time_steps * INPUT_DIM,
        dtype=dtype,
    ).reshape(batch_size, time_steps, INPUT_DIM)
    return (values / 10.0).clone().requires_grad_(requires_grad)


def _mixed_mask() -> Tensor:
    """Return multi-frame, single-frame, and fully padded rows."""
    return torch.tensor(
        [
            [True, True, True, False],
            [True, False, False, False],
            [False, False, False, False],
        ]
    )


def _make_learner(*, dropout: float = 0.0) -> EmotionRepresentationLearner:
    """Create a deterministic compact learner."""
    torch.manual_seed(41)
    return EmotionRepresentationLearner(
        INPUT_DIM,
        SPEECH_HIDDEN_DIM,
        num_layers=1,
        num_attention_heads=2,
        feedforward_dim=8,
        dropout=dropout,
    )


def test_constructor_creates_compact_eager_modules() -> None:
    """Create projection and Transformer parameters before forward."""
    learner = _make_learner()
    parameter_names = tuple(name for name, _ in learner.named_parameters())

    assert learner.input_dim == INPUT_DIM
    assert learner.speech_hidden_dim == SPEECH_HIDDEN_DIM
    assert learner.num_layers == 1
    assert learner.num_attention_heads == 2
    assert learner.feedforward_dim == 8
    assert parameter_names
    assert not any(isinstance(module, nn.LazyLinear) for module in learner.modules())

    learner(_make_hidden_state(), _mixed_mask())

    assert tuple(name for name, _ in learner.named_parameters()) == parameter_names


@pytest.mark.parametrize(
    ("argument", "value", "expected_exception"),
    [
        ("input_dim", 0, ValueError),
        ("input_dim", True, TypeError),
        ("speech_hidden_dim", 0, ValueError),
        ("speech_hidden_dim", False, TypeError),
        ("num_layers", 0, ValueError),
        ("num_layers", True, TypeError),
        ("num_attention_heads", 0, ValueError),
        ("num_attention_heads", False, TypeError),
        ("feedforward_dim", 0, ValueError),
        ("feedforward_dim", True, TypeError),
    ],
)
def test_constructor_rejects_invalid_dimensions(
    argument: str,
    value: object,
    expected_exception: type[Exception],
) -> None:
    """Reject non-positive and boolean model dimensions."""
    arguments: dict[str, Any] = {
        "input_dim": INPUT_DIM,
        "speech_hidden_dim": SPEECH_HIDDEN_DIM,
        "num_attention_heads": 2,
        argument: value,
    }

    with pytest.raises(expected_exception, match=argument):
        EmotionRepresentationLearner(**arguments)


def test_constructor_rejects_hidden_size_not_divisible_by_heads() -> None:
    """Require exact attention-head divisibility."""
    with pytest.raises(ValueError, match="divisible"):
        EmotionRepresentationLearner(
            INPUT_DIM,
            speech_hidden_dim=5,
            num_attention_heads=2,
        )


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
    """Reject invalid dropout values and types."""
    with pytest.raises(expected_exception, match="dropout"):
        EmotionRepresentationLearner(
            INPUT_DIM,
            SPEECH_HIDDEN_DIM,
            num_attention_heads=2,
            dropout=dropout,  # type: ignore[arg-type]
        )


def test_default_feedforward_dimension_is_four_times_hidden() -> None:
    """Use the documented compact default feed-forward width."""
    learner = EmotionRepresentationLearner(
        INPUT_DIM,
        SPEECH_HIDDEN_DIM,
        num_attention_heads=2,
    )

    assert learner.feedforward_dim == 4 * SPEECH_HIDDEN_DIM


def test_output_shapes_mask_validity_and_frozen_dataclass() -> None:
    """Retain time, propagate validity, and zero every invalid query."""
    learner = _make_learner().eval()
    hidden_state = _make_hidden_state()
    valid_mask = _mixed_mask()

    output = learner(hidden_state, valid_mask)

    assert isinstance(output, EmotionRepresentationOutput)
    assert output.emotion_feature.shape == (3, 4, SPEECH_HIDDEN_DIM)
    assert output.emotion_feature.dtype == hidden_state.dtype
    assert output.emotion_feature.device == hidden_state.device
    assert output.feature_attention_mask.dtype == torch.bool
    assert output.feature_attention_mask.shape == (3, 4)
    assert output.feature_attention_mask.device == hidden_state.device
    assert torch.equal(output.feature_attention_mask, valid_mask)
    assert torch.equal(output.sample_valid, torch.tensor([True, True, False]))
    assert torch.equal(
        output.emotion_feature[~valid_mask],
        torch.zeros((8, SPEECH_HIDDEN_DIM)),
    )
    assert bool(torch.isfinite(output.emotion_feature).all())
    with pytest.raises(FrozenInstanceError):
        output.sample_valid = torch.ones(3, dtype=torch.bool)


def test_transformer_receives_inverted_mask_for_valid_rows_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invert True-valid polarity only at the Transformer key-padding boundary."""
    learner = _make_learner().eval()
    hidden_state = _make_hidden_state()
    valid_mask = torch.tensor(
        [
            [True, False, True, False],
            [False, False, False, False],
            [True, True, False, False],
        ]
    )
    original_forward = learner.transformer_encoder.forward
    captured_masks: list[Tensor] = []

    def recording_forward(*args: object, **kwargs: object) -> Tensor:
        key_padding_mask = kwargs["src_key_padding_mask"]
        assert isinstance(key_padding_mask, Tensor)
        captured_masks.append(key_padding_mask.detach().clone())
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(learner.transformer_encoder, "forward", recording_forward)
    output = learner(hidden_state, valid_mask)

    assert len(captured_masks) == 1
    assert torch.equal(
        captured_masks[0],
        torch.tensor(
            [
                [False, True, False, True],
                [False, False, True, True],
            ]
        ),
    )
    assert torch.equal(output.feature_attention_mask, valid_mask)
    assert torch.equal(output.sample_valid, torch.tensor([True, False, True]))
    assert torch.equal(
        output.emotion_feature[1],
        torch.zeros((4, SPEECH_HIDDEN_DIM)),
    )


@pytest.mark.parametrize(
    ("hidden_state", "valid_mask", "expected_exception", "message"),
    [
        (
            torch.ones((3, 4)),
            torch.ones((3, 4), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones((3, 4, INPUT_DIM), dtype=torch.long),
            torch.ones((3, 4), dtype=torch.bool),
            TypeError,
            "floating point",
        ),
        (
            torch.ones((3, 4, INPUT_DIM + 1)),
            torch.ones((3, 4), dtype=torch.bool),
            ValueError,
            "expected 3",
        ),
        (
            torch.ones((3, 4, INPUT_DIM)),
            torch.ones((3, 4)),
            TypeError,
            "torch.bool",
        ),
        (
            torch.ones((3, 4, INPUT_DIM)),
            torch.ones((3, 4, 1), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones((3, 4, INPUT_DIM)),
            torch.ones((3, 3), dtype=torch.bool),
            ValueError,
            "exactly match",
        ),
    ],
)
def test_forward_rejects_invalid_shapes_and_dtypes(
    hidden_state: Tensor,
    valid_mask: Tensor,
    expected_exception: type[Exception],
    message: str,
) -> None:
    """Reject rank, feature, mask, and dtype contract violations."""
    learner = _make_learner()

    with pytest.raises(expected_exception, match=message):
        learner(hidden_state, valid_mask)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_forward_rejects_nonfinite_valid_hidden_values(bad_value: float) -> None:
    """Reject non-finite values selected by a True feature mask."""
    learner = _make_learner()
    hidden_state = _make_hidden_state()
    hidden_state[0, 1, 2] = bad_value

    with pytest.raises(ValueError, match="valid feature"):
        learner(hidden_state, _mixed_mask())


def test_padding_values_do_not_affect_outputs_or_modify_inputs() -> None:
    """Sanitize padding before projection and Transformer attention."""
    learner = _make_learner().eval()
    valid_mask = _mixed_mask()
    original_mask = valid_mask.clone()
    baseline = _make_hidden_state()
    changed = baseline.clone()
    changed[0, 3] = torch.tensor([float("nan"), float("inf"), float("-inf")])
    changed[1, 1:] = 1.0e30
    changed[2] = float("nan")
    original_changed = changed.clone()

    baseline_output = learner(baseline, valid_mask)
    changed_output = learner(changed, valid_mask)

    torch.testing.assert_close(
        changed_output.emotion_feature,
        baseline_output.emotion_feature,
    )
    assert torch.equal(changed_output.sample_valid, baseline_output.sample_valid)
    assert torch.equal(valid_mask, original_mask)
    torch.testing.assert_close(changed, original_changed, equal_nan=True)


def test_single_valid_frame_is_finite_and_padding_is_zero() -> None:
    """Process a one-key sample without NaN and retain its time axis."""
    learner = _make_learner().eval()
    hidden_state = _make_hidden_state(batch_size=1)
    valid_mask = torch.tensor([[True, False, False, False]])

    output = learner(hidden_state, valid_mask)

    assert output.sample_valid.item()
    assert bool(torch.isfinite(output.emotion_feature).all())
    assert torch.equal(
        output.emotion_feature[0, 1:],
        torch.zeros((3, SPEECH_HIDDEN_DIM)),
    )


def test_all_padding_nan_input_forward_and_backward_are_finite() -> None:
    """Skip Transformer attention for all-invalid rows and keep a zero graph."""
    learner = _make_learner()
    hidden_state = torch.full(
        (2, 4, INPUT_DIM),
        float("nan"),
        requires_grad=True,
    )
    valid_mask = torch.zeros((2, 4), dtype=torch.bool)

    output = learner(hidden_state, valid_mask)
    output.emotion_feature.sum().backward()

    assert torch.equal(output.sample_valid, torch.zeros(2, dtype=torch.bool))
    assert torch.equal(
        output.emotion_feature,
        torch.zeros((2, 4, SPEECH_HIDDEN_DIM)),
    )
    assert hidden_state.grad is not None
    assert bool(torch.isfinite(hidden_state.grad).all())
    assert torch.equal(hidden_state.grad, torch.zeros_like(hidden_state.grad))


def test_train_dropout_changes_outputs_and_eval_is_deterministic() -> None:
    """Enable stochastic projection/Transformer dropout only during training."""
    learner = _make_learner(dropout=0.5)
    hidden_state = _make_hidden_state(batch_size=2, time_steps=6)
    valid_mask = torch.ones((2, 6), dtype=torch.bool)

    learner.train()
    first_train = learner(hidden_state, valid_mask)
    second_train = learner(hidden_state, valid_mask)
    learner.eval()
    first_eval = learner(hidden_state, valid_mask)
    second_eval = learner(hidden_state, valid_mask)

    assert not torch.allclose(
        first_train.emotion_feature,
        second_train.emotion_feature,
    )
    torch.testing.assert_close(
        first_eval.emotion_feature,
        second_eval.emotion_feature,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gradients_reach_input_projection_transformer_and_valid_input(
    dtype: torch.dtype,
) -> None:
    """Backpropagate finite gradients for float32 and float64 CPU tensors."""
    learner = _make_learner().to(dtype=dtype)
    hidden_state = _make_hidden_state(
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

    output = learner(hidden_state, valid_mask)
    coefficients = torch.arange(
        output.emotion_feature.numel(),
        dtype=dtype,
    ).reshape_as(output.emotion_feature)
    (output.emotion_feature * coefficients).sum().backward()

    assert hidden_state.grad is not None
    assert bool(torch.isfinite(hidden_state.grad).all())
    assert bool(hidden_state.grad[valid_mask].abs().sum() > 0)
    assert torch.equal(
        hidden_state.grad[~valid_mask],
        torch.zeros_like(hidden_state.grad[~valid_mask]),
    )
    for parameter in learner.input_projection.parameters():
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad).all())
    for parameter in learner.transformer_encoder.parameters():
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad).all())
    projection_linear = learner.input_projection[1]
    assert isinstance(projection_linear, nn.Linear)
    assert projection_linear.weight.grad is not None
    assert bool(projection_linear.weight.grad.abs().sum() > 0)
    transformer_layer = learner.transformer_encoder.layers[0]
    attention_gradient = transformer_layer.self_attn.in_proj_weight.grad
    feedforward_gradient = transformer_layer.linear1.weight.grad
    assert attention_gradient is not None
    assert feedforward_gradient is not None
    assert bool(attention_gradient.abs().sum() > 0)
    assert bool(feedforward_gradient.abs().sum() > 0)


def test_state_dict_round_trip_preserves_eval_output() -> None:
    """Restore all eager projection and Transformer parameters."""
    source = _make_learner(dropout=0.2).eval()
    saved_state = {
        name: value.detach().clone()
        for name, value in source.state_dict().items()
    }
    torch.manual_seed(43)
    restored = EmotionRepresentationLearner(
        INPUT_DIM,
        SPEECH_HIDDEN_DIM,
        num_layers=1,
        num_attention_heads=2,
        feedforward_dim=8,
        dropout=0.2,
    ).eval()
    load_result = restored.load_state_dict(saved_state)
    hidden_state = _make_hidden_state()
    valid_mask = _mixed_mask()

    expected = source(hidden_state, valid_mask)
    actual = restored(hidden_state, valid_mask)

    assert load_result.missing_keys == []
    assert load_result.unexpected_keys == []
    torch.testing.assert_close(actual.emotion_feature, expected.emotion_feature)
    assert torch.equal(actual.feature_attention_mask, expected.feature_attention_mask)
    assert torch.equal(actual.sample_valid, expected.sample_valid)
