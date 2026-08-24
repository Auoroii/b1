"""CPU tests for mask-safe residual FiLM feature modulation."""

import inspect
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
import torch
from torch import Tensor, nn

import emotion_model.speech.adaptive_modulation as adaptive_module
import emotion_model.speech.emotion_representation as emotion_module
from emotion_model.speech import (
    AdaptiveFeatureModulation,
    AdaptiveFeatureModulationOutput,
)

FEATURE_DIM = 4
CONDITION_DIM = 3


def _make_emotion_feature(
    *,
    batch_size: int = 3,
    time_steps: int = 4,
    dtype: torch.dtype = torch.float32,
    requires_grad: bool = False,
) -> Tensor:
    """Create deterministic input shaped [B, T, feature_dim]."""
    values = torch.arange(
        batch_size * time_steps * FEATURE_DIM,
        dtype=dtype,
    ).reshape(batch_size, time_steps, FEATURE_DIM)
    return (values / 10.0).clone().requires_grad_(requires_grad)


def _make_condition(
    *,
    batch_size: int = 3,
    dtype: torch.dtype = torch.float32,
    requires_grad: bool = False,
) -> Tensor:
    """Create deterministic continuous conditions shaped [B, condition_dim]."""
    values = torch.tensor(
        [
            [1.0, -1.0, 0.5],
            [-0.5, 0.25, 2.0],
            [3.0, -2.0, 1.0],
        ],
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


def _make_modulator(*, dropout: float = 0.0) -> AdaptiveFeatureModulation:
    """Create a deterministic zero-initialized modulator."""
    torch.manual_seed(47)
    return AdaptiveFeatureModulation(
        FEATURE_DIM,
        CONDITION_DIM,
        hidden_dim=5,
        dropout=dropout,
        residual_scale_init=0.1,
    )


def _condition_output_layers(
    modulator: AdaptiveFeatureModulation,
) -> tuple[nn.Linear, nn.Linear]:
    """Return the zero-initialized gamma and beta output layers."""
    gamma_output = modulator.gamma_mlp[-1]
    beta_output = modulator.beta_mlp[-1]
    assert isinstance(gamma_output, nn.Linear)
    assert isinstance(beta_output, nn.Linear)
    return gamma_output, beta_output


def _make_condition_path_nonzero(modulator: AdaptiveFeatureModulation) -> None:
    """Give both FiLM output layers small deterministic non-zero parameters."""
    gamma_output, beta_output = _condition_output_layers(modulator)
    generator = torch.Generator().manual_seed(53)
    with torch.no_grad():
        gamma_output.weight.copy_(
            0.03 * torch.randn(gamma_output.weight.shape, generator=generator)
        )
        gamma_output.bias.fill_(0.02)
        beta_output.weight.copy_(
            0.03 * torch.randn(beta_output.weight.shape, generator=generator)
        )
        beta_output.bias.fill_(-0.01)


def test_constructor_creates_all_parameters_and_zero_output_layers() -> None:
    """Create eager feature, condition, and residual parameters."""
    modulator = _make_modulator()
    parameter_names = tuple(name for name, _ in modulator.named_parameters())
    gamma_output, beta_output = _condition_output_layers(modulator)

    assert modulator.feature_dim == FEATURE_DIM
    assert modulator.condition_dim == CONDITION_DIM
    assert modulator.hidden_dim == 5
    assert parameter_names
    assert not any(isinstance(module, nn.LazyLinear) for module in modulator.modules())
    assert torch.equal(gamma_output.weight, torch.zeros_like(gamma_output.weight))
    assert torch.equal(gamma_output.bias, torch.zeros_like(gamma_output.bias))
    assert torch.equal(beta_output.weight, torch.zeros_like(beta_output.weight))
    assert torch.equal(beta_output.bias, torch.zeros_like(beta_output.bias))
    torch.testing.assert_close(
        modulator.residual_scale.detach(),
        torch.tensor(0.1),
    )

    modulator(_make_emotion_feature(), _make_condition(), _mixed_mask())

    assert tuple(name for name, _ in modulator.named_parameters()) == parameter_names


@pytest.mark.parametrize(
    ("argument", "value", "expected_exception"),
    [
        ("feature_dim", 0, ValueError),
        ("feature_dim", True, TypeError),
        ("condition_dim", 0, ValueError),
        ("condition_dim", False, TypeError),
        ("hidden_dim", 0, ValueError),
        ("hidden_dim", True, TypeError),
    ],
)
def test_constructor_rejects_invalid_dimensions(
    argument: str,
    value: object,
    expected_exception: type[Exception],
) -> None:
    """Reject invalid feature, condition, and hidden dimensions."""
    arguments: dict[str, Any] = {
        "feature_dim": FEATURE_DIM,
        "condition_dim": CONDITION_DIM,
        argument: value,
    }

    with pytest.raises(expected_exception, match=argument):
        AdaptiveFeatureModulation(**arguments)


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
    """Require legal dropout and controlled finite residual initialization."""
    arguments: dict[str, Any] = {
        "feature_dim": FEATURE_DIM,
        "condition_dim": CONDITION_DIM,
        argument: value,
    }

    with pytest.raises(expected_exception, match=argument):
        AdaptiveFeatureModulation(**arguments)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_initial_output_is_strict_masked_identity_with_zero_gamma_beta(
    dtype: torch.dtype,
) -> None:
    """Guarantee exact identity initialization for float32 and float64."""
    modulator = _make_modulator().to(dtype=dtype)
    emotion_feature = _make_emotion_feature(dtype=dtype)
    valid_mask = _mixed_mask()
    condition = _make_condition(dtype=dtype)
    sanitized_feature = torch.where(
        valid_mask.unsqueeze(-1),
        emotion_feature,
        torch.zeros_like(emotion_feature),
    )

    output = modulator(emotion_feature, condition, valid_mask)

    assert isinstance(output, AdaptiveFeatureModulationOutput)
    assert output.modulated_feature.shape == (3, 4, FEATURE_DIM)
    assert output.gamma.shape == (3, FEATURE_DIM)
    assert output.beta.shape == (3, FEATURE_DIM)
    assert output.modulated_feature.dtype == dtype
    assert output.gamma.dtype == dtype
    assert output.beta.dtype == dtype
    assert torch.equal(output.gamma, torch.zeros_like(output.gamma))
    assert torch.equal(output.beta, torch.zeros_like(output.beta))
    assert torch.equal(output.modulated_feature, sanitized_feature)
    assert torch.equal(
        output.modulated_feature[~valid_mask],
        torch.zeros((8, FEATURE_DIM), dtype=dtype),
    )
    with pytest.raises(FrozenInstanceError):
        output.gamma = torch.ones_like(output.gamma)


@pytest.mark.parametrize(
    ("emotion_feature", "condition", "valid_mask", "expected_exception", "message"),
    [
        (
            torch.ones((3, 4)),
            torch.ones((3, CONDITION_DIM)),
            torch.ones((3, 4), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones((3, 4, FEATURE_DIM), dtype=torch.long),
            torch.ones((3, CONDITION_DIM)),
            torch.ones((3, 4), dtype=torch.bool),
            TypeError,
            "emotion_feature must be floating",
        ),
        (
            torch.ones((3, 4, FEATURE_DIM + 1)),
            torch.ones((3, CONDITION_DIM)),
            torch.ones((3, 4), dtype=torch.bool),
            ValueError,
            "expected 4",
        ),
        (
            torch.ones((3, 4, FEATURE_DIM)),
            torch.ones((3, CONDITION_DIM, 1)),
            torch.ones((3, 4), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones((3, 4, FEATURE_DIM)),
            torch.ones((2, CONDITION_DIM)),
            torch.ones((3, 4), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones((3, 4, FEATURE_DIM)),
            torch.ones((3, CONDITION_DIM + 1)),
            torch.ones((3, 4), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones((3, 4, FEATURE_DIM)),
            torch.ones((3, CONDITION_DIM), dtype=torch.long),
            torch.ones((3, 4), dtype=torch.bool),
            TypeError,
            "noise_condition must be floating",
        ),
        (
            torch.ones((3, 4, FEATURE_DIM)),
            torch.ones((3, CONDITION_DIM), dtype=torch.float64),
            torch.ones((3, 4), dtype=torch.bool),
            TypeError,
            "same dtype",
        ),
        (
            torch.ones((3, 4, FEATURE_DIM)),
            torch.ones((3, CONDITION_DIM)),
            torch.ones((3, 4)),
            TypeError,
            "torch.bool",
        ),
        (
            torch.ones((3, 4, FEATURE_DIM)),
            torch.ones((3, CONDITION_DIM)),
            torch.ones((3, 3), dtype=torch.bool),
            ValueError,
            "exactly match",
        ),
    ],
)
def test_forward_rejects_invalid_shapes_and_dtypes(
    emotion_feature: Tensor,
    condition: Tensor,
    valid_mask: Tensor,
    expected_exception: type[Exception],
    message: str,
) -> None:
    """Reject rank, dimension, batch, dtype, and mask contract errors."""
    modulator = _make_modulator()

    with pytest.raises(expected_exception, match=message):
        modulator(emotion_feature, condition, valid_mask)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_forward_rejects_nonfinite_valid_emotion_values(bad_value: float) -> None:
    """Reject non-finite emotion features selected by a True mask."""
    modulator = _make_modulator()
    emotion_feature = _make_emotion_feature()
    emotion_feature[0, 0, 2] = bad_value

    with pytest.raises(ValueError, match="valid feature"):
        modulator(emotion_feature, _make_condition(), _mixed_mask())


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_forward_rejects_nonfinite_condition_values(bad_value: float) -> None:
    """Reject every non-finite continuous condition value."""
    modulator = _make_modulator()
    condition = _make_condition()
    condition[1, 1] = bad_value

    with pytest.raises(ValueError, match="only finite"):
        modulator(_make_emotion_feature(), condition, _mixed_mask())


def test_padding_values_do_not_affect_outputs_or_modify_inputs() -> None:
    """Clear padding before LayerNorm and preserve every caller input."""
    modulator = _make_modulator().eval()
    valid_mask = _mixed_mask()
    original_mask = valid_mask.clone()
    condition = _make_condition()
    original_condition = condition.clone()
    baseline = _make_emotion_feature()
    changed = baseline.clone()
    changed[0, 3] = torch.tensor([float("nan"), float("inf"), float("-inf"), 1.0e30])
    changed[1, 1:] = 1.0e30
    changed[2] = float("nan")
    original_changed = changed.clone()

    baseline_output = modulator(baseline, condition, valid_mask)
    changed_output = modulator(changed, condition, valid_mask)

    torch.testing.assert_close(
        changed_output.modulated_feature,
        baseline_output.modulated_feature,
    )
    torch.testing.assert_close(changed_output.gamma, baseline_output.gamma)
    torch.testing.assert_close(changed_output.beta, baseline_output.beta)
    torch.testing.assert_close(changed, original_changed, equal_nan=True)
    assert torch.equal(condition, original_condition)
    assert torch.equal(valid_mask, original_mask)


def test_film_formula_matches_independent_reference() -> None:
    """Verify residual FiLM math without the forbidden extra normalized term."""
    modulator = _make_modulator().eval()
    gamma_output, beta_output = _condition_output_layers(modulator)
    with torch.no_grad():
        gamma_output.bias.copy_(torch.tensor([0.2, -0.3, 0.1, 0.4]))
        beta_output.bias.copy_(torch.tensor([-0.1, 0.2, 0.05, -0.2]))
        modulator.residual_scale.fill_(0.25)
    emotion_feature = _make_emotion_feature(batch_size=1)
    condition = _make_condition(batch_size=1)
    valid_mask = torch.tensor([[True, True, False, False]])
    sanitized = torch.where(
        valid_mask.unsqueeze(-1),
        emotion_feature,
        torch.zeros_like(emotion_feature),
    )

    output = modulator(emotion_feature, condition, valid_mask)

    normalized = modulator.feature_norm(sanitized)
    expected_modulation = (
        normalized * torch.tanh(output.gamma).unsqueeze(1)
        + output.beta.unsqueeze(1)
    )
    expected = sanitized + 0.25 * expected_modulation
    expected = torch.where(
        valid_mask.unsqueeze(-1),
        expected,
        torch.zeros_like(expected),
    )
    torch.testing.assert_close(output.modulated_feature, expected)


def test_first_backward_updates_output_layers_but_not_early_condition_path() -> None:
    """Document gradients induced by exact zero output-layer initialization."""
    modulator = _make_modulator()
    emotion_feature = _make_emotion_feature(requires_grad=True)
    condition = _make_condition(requires_grad=True)
    valid_mask = _mixed_mask()
    gamma_output, beta_output = _condition_output_layers(modulator)

    output = modulator(emotion_feature, condition, valid_mask)
    coefficients = torch.arange(
        output.modulated_feature.numel(),
        dtype=output.modulated_feature.dtype,
    ).reshape_as(output.modulated_feature)
    (output.modulated_feature * coefficients).sum().backward()

    assert gamma_output.weight.grad is not None
    assert gamma_output.bias.grad is not None
    assert beta_output.weight.grad is not None
    assert beta_output.bias.grad is not None
    assert bool(torch.isfinite(gamma_output.weight.grad).all())
    assert bool(torch.isfinite(beta_output.weight.grad).all())
    assert bool(gamma_output.weight.grad.abs().sum() > 0)
    assert bool(beta_output.weight.grad.abs().sum() > 0)
    assert modulator.residual_scale.grad is not None
    assert bool(torch.isfinite(modulator.residual_scale.grad).all())
    assert torch.equal(
        modulator.residual_scale.grad,
        torch.zeros_like(modulator.residual_scale.grad),
    )
    assert condition.grad is not None
    assert torch.equal(condition.grad, torch.zeros_like(condition.grad))
    gamma_early_linear = modulator.gamma_mlp[1]
    beta_early_linear = modulator.beta_mlp[1]
    assert isinstance(gamma_early_linear, nn.Linear)
    assert isinstance(beta_early_linear, nn.Linear)
    assert gamma_early_linear.weight.grad is not None
    assert beta_early_linear.weight.grad is not None
    assert torch.equal(
        gamma_early_linear.weight.grad,
        torch.zeros_like(gamma_early_linear.weight.grad),
    )
    assert torch.equal(
        beta_early_linear.weight.grad,
        torch.zeros_like(beta_early_linear.weight.grad),
    )
    assert emotion_feature.grad is not None
    assert bool(torch.isfinite(emotion_feature.grad).all())
    assert torch.equal(
        emotion_feature.grad[~valid_mask],
        torch.zeros_like(emotion_feature.grad[~valid_mask]),
    )


def test_nonzero_output_layers_enable_condition_and_early_mlp_gradients() -> None:
    """Propagate condition gradients after FiLM output layers become non-zero."""
    modulator = _make_modulator()
    _make_condition_path_nonzero(modulator)
    emotion_feature = _make_emotion_feature(requires_grad=True)
    condition = _make_condition(requires_grad=True)
    valid_mask = _mixed_mask()

    output = modulator(emotion_feature, condition, valid_mask)
    output.modulated_feature.square().sum().backward()

    assert condition.grad is not None
    assert bool(torch.isfinite(condition.grad).all())
    assert bool(condition.grad.abs().sum() > 0)
    for condition_mlp in (modulator.gamma_mlp, modulator.beta_mlp):
        early_linear = condition_mlp[1]
        assert isinstance(early_linear, nn.Linear)
        assert early_linear.weight.grad is not None
        assert bool(torch.isfinite(early_linear.weight.grad).all())
        assert bool(early_linear.weight.grad.abs().sum() > 0)
    assert emotion_feature.grad is not None
    assert bool(torch.isfinite(emotion_feature.grad).all())
    assert bool(emotion_feature.grad[valid_mask].abs().sum() > 0)
    assert torch.equal(
        emotion_feature.grad[~valid_mask],
        torch.zeros_like(emotion_feature.grad[~valid_mask]),
    )


def test_train_dropout_changes_nonzero_modulation_and_eval_is_deterministic() -> None:
    """Apply condition and residual dropout only in training mode."""
    modulator = _make_modulator(dropout=0.5)
    _make_condition_path_nonzero(modulator)
    emotion_feature = _make_emotion_feature(batch_size=2, time_steps=6)
    condition = _make_condition(batch_size=2)
    valid_mask = torch.ones((2, 6), dtype=torch.bool)

    modulator.train()
    first_train = modulator(emotion_feature, condition, valid_mask)
    second_train = modulator(emotion_feature, condition, valid_mask)
    modulator.eval()
    first_eval = modulator(emotion_feature, condition, valid_mask)
    second_eval = modulator(emotion_feature, condition, valid_mask)

    assert not torch.allclose(
        first_train.modulated_feature,
        second_train.modulated_feature,
    )
    torch.testing.assert_close(
        first_eval.modulated_feature,
        second_eval.modulated_feature,
    )
    torch.testing.assert_close(first_eval.gamma, second_eval.gamma)
    torch.testing.assert_close(first_eval.beta, second_eval.beta)


def test_all_padding_nan_features_remain_zero_with_nonzero_gamma_beta() -> None:
    """Keep public temporal output zero for invalid speech under any condition."""
    modulator = _make_modulator()
    _make_condition_path_nonzero(modulator)
    emotion_feature = torch.full(
        (2, 4, FEATURE_DIM),
        float("nan"),
        requires_grad=True,
    )
    condition = _make_condition(batch_size=2, requires_grad=True)
    valid_mask = torch.zeros((2, 4), dtype=torch.bool)

    output = modulator(emotion_feature, condition, valid_mask)
    output.modulated_feature.sum().backward()

    assert torch.equal(
        output.modulated_feature,
        torch.zeros((2, 4, FEATURE_DIM)),
    )
    assert bool(torch.isfinite(output.gamma).all())
    assert bool(torch.isfinite(output.beta).all())
    assert emotion_feature.grad is not None
    assert bool(torch.isfinite(emotion_feature.grad).all())
    assert condition.grad is not None
    assert bool(torch.isfinite(condition.grad).all())


def test_state_dict_round_trip_preserves_nonzero_modulation() -> None:
    """Restore feature norm, condition MLPs, and residual scale."""
    source = _make_modulator(dropout=0.2).eval()
    _make_condition_path_nonzero(source)
    saved_state = {
        name: value.detach().clone()
        for name, value in source.state_dict().items()
    }
    torch.manual_seed(59)
    restored = AdaptiveFeatureModulation(
        FEATURE_DIM,
        CONDITION_DIM,
        hidden_dim=5,
        dropout=0.2,
        residual_scale_init=0.1,
    ).eval()
    load_result = restored.load_state_dict(saved_state)
    emotion_feature = _make_emotion_feature()
    condition = _make_condition()
    valid_mask = _mixed_mask()

    expected = source(emotion_feature, condition, valid_mask)
    actual = restored(emotion_feature, condition, valid_mask)

    assert load_result.missing_keys == []
    assert load_result.unexpected_keys == []
    torch.testing.assert_close(actual.modulated_feature, expected.modulated_feature)
    torch.testing.assert_close(actual.gamma, expected.gamma)
    torch.testing.assert_close(actual.beta, expected.beta)


def test_stage_five_sources_exclude_prohibited_business_identifiers() -> None:
    """Keep both stage-five source modules free of prohibited interface names."""
    source = inspect.getsource(emotion_module) + inspect.getsource(adaptive_module)
    prohibited_identifiers = (
        "clean" + "_speech",
        "reconstruct" + "_waveform",
        "denoise" + "_output",
        "noise" + "_subtraction",
        "speech" + "_enhancement",
    )

    assert all(identifier not in source for identifier in prohibited_identifiers)
