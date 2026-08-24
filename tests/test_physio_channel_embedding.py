"""CPU tests for independent physiology channel embeddings."""

import inspect
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
import torch
from torch import Tensor, nn

import emotion_model.physiology.channel_embedding as embedding_module
from emotion_model.physiology import (
    PhysioChannelEmbedding,
    PhysioChannelEmbeddingOutput,
    PhysioChannelSpec,
    PhysioSignalKind,
)


def _specs(count: int = 3) -> tuple[PhysioChannelSpec, ...]:
    """Return ordered explicit semantics without relying on field-name guesses."""
    available = (
        PhysioChannelSpec(
            "cardiac_waveform",
            PhysioSignalKind.ECG_WAVEFORM,
            128.0,
            "mV",
        ),
        PhysioChannelSpec(
            "beat_rate",
            PhysioSignalKind.HEART_RATE,
            1.0,
            "beats/min",
        ),
        PhysioChannelSpec(
            "beat_interval",
            PhysioSignalKind.RR_INTERVAL,
            4.0,
            "s",
        ),
    )
    return available[:count]


def _module(
    *,
    channels: int = 3,
    channel_dim: int = 4,
    dropout: float = 0.0,
    identity: bool = True,
) -> PhysioChannelEmbedding:
    """Construct a compact embedding module."""
    torch.manual_seed(901)
    return PhysioChannelEmbedding(
        _specs(channels),
        channel_dim,
        dropout=dropout,
        use_channel_identity_embedding=identity,
    )


def _input_and_mask() -> tuple[Tensor, Tensor]:
    """Return [B=2,T=3,C=3] values with partial and entire-channel missingness."""
    values = torch.tensor(
        [
            [[1.0, 0.0, 3.0], [2.0, 4.0, 6.0], [3.0, 5.0, 9.0]],
            [[10.0, 20.0, 30.0], [11.0, 21.0, 31.0], [12.0, 22.0, 32.0]],
        ]
    )
    mask = torch.tensor(
        [
            [[True, True, False], [True, False, False], [False, True, False]],
            [[False, False, False], [False, False, False], [False, False, False]],
        ]
    )
    return values, mask


def _assert_finite_nonzero_gradient(module: nn.Module) -> None:
    """Require at least one finite nonzero parameter gradient."""
    gradients = [
        parameter.grad
        for parameter in module.parameters()
        if parameter.grad is not None
    ]
    assert gradients
    assert all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
    assert any(bool(gradient.abs().sum() > 0) for gradient in gradients)


def test_constructor_preserves_semantics_order_and_eager_independent_stems() -> None:
    """Create one independent eager stem per ordered explicit channel."""
    specs = _specs()
    module = PhysioChannelEmbedding(specs, 4)

    assert module.channel_specs == specs
    assert module.channel_names == tuple(spec.name for spec in specs)
    assert module.num_channels == 3
    assert isinstance(module.channel_stems, nn.ModuleList)
    assert len(module.channel_stems) == 3
    assert len({id(stem) for stem in module.channel_stems}) == 3
    state_names = tuple(module.state_dict())
    for channel_index in range(3):
        assert any(
            name.startswith(f"channel_stems.{channel_index}.")
            for name in state_names
        )
    assert not any(isinstance(layer, nn.LazyLinear) for layer in module.modules())
    assert not any(isinstance(layer, nn.modules.batchnorm._BatchNorm) for layer in module.modules())
    assert specs[0].signal_kind is PhysioSignalKind.ECG_WAVEFORM
    assert specs[1].signal_kind is PhysioSignalKind.HEART_RATE
    assert specs[2].signal_kind is PhysioSignalKind.RR_INTERVAL


def test_single_channel_and_channel_dim_one_preserve_amplitude() -> None:
    """Avoid a scalar LayerNorm path that would erase amplitude for D=1."""
    module = _module(channels=1, channel_dim=1, identity=False).eval()
    projection = module.channel_stems[0][0]
    assert isinstance(projection, nn.Linear)
    with torch.no_grad():
        projection.weight.fill_(1.0)
        projection.bias.zero_()
    values = torch.tensor([[[1.0], [2.0]]])
    output = module(
        values,
        torch.ones_like(values, dtype=torch.bool),
        channel_names=("cardiac_waveform",),
    )

    assert output.channel_features.shape == (1, 1, 2, 1)
    assert not torch.equal(
        output.channel_features[0, 0, 0],
        output.channel_features[0, 0, 1],
    )


@pytest.mark.parametrize(
    ("argument", "value", "exception", "message"),
    [
        ("channel_specs", (), ValueError, "at least one"),
        ("channel_specs", (object(),), TypeError, "PhysioChannelSpec"),
        ("channel_specs", "not-specs", TypeError, "PhysioChannelSpec"),
        ("channel_dim", 0, ValueError, "channel_dim"),
        ("channel_dim", True, TypeError, "channel_dim"),
        ("dropout", -0.1, ValueError, "dropout"),
        ("dropout", 1.1, ValueError, "dropout"),
        ("dropout", float("nan"), ValueError, "dropout"),
        ("use_channel_identity_embedding", 1, TypeError, "boolean"),
    ],
)
def test_constructor_rejects_invalid_configuration(
    argument: str,
    value: object,
    exception: type[Exception],
    message: str,
) -> None:
    """Reject invalid specs, dimensions, dropout, and identity flags."""
    arguments: dict[str, Any] = {
        "channel_specs": _specs(),
        "channel_dim": 4,
    }
    arguments[argument] = value
    with pytest.raises(exception, match=message):
        PhysioChannelEmbedding(**arguments)


def test_constructor_rejects_duplicate_channel_names_without_sorting() -> None:
    """Require unique names and preserve caller order rather than sorting."""
    first = _specs(1)[0]
    duplicate = PhysioChannelSpec(
        first.name,
        PhysioSignalKind.EDA,
        4.0,
        "uS",
    )
    with pytest.raises(ValueError, match="unique"):
        PhysioChannelEmbedding((first, duplicate), 4)

    reversed_specs = tuple(reversed(_specs()))
    module = PhysioChannelEmbedding(reversed_specs, 4)
    assert module.channel_names == tuple(spec.name for spec in reversed_specs)


def test_forward_shapes_masks_names_and_frozen_output() -> None:
    """Preserve explicit B,C,T ordering and report all validity levels."""
    module = _module().eval()
    values, mask = _input_and_mask()
    output = module(values, mask, channel_names=module.channel_names)

    assert isinstance(output, PhysioChannelEmbeddingOutput)
    assert output.channel_features.shape == (2, 3, 3, 4)
    assert output.channel_time_mask.shape == (2, 3, 3)
    assert output.channel_available_mask.shape == (2, 3)
    assert output.sample_valid.shape == (2,)
    assert output.channel_time_mask.dtype == torch.bool
    assert output.channel_available_mask.dtype == torch.bool
    assert output.sample_valid.dtype == torch.bool
    assert torch.equal(output.channel_time_mask, mask.permute(0, 2, 1))
    assert torch.equal(
        output.channel_available_mask,
        torch.tensor([[True, True, False], [False, False, False]]),
    )
    assert torch.equal(output.sample_valid, torch.tensor([True, False]))
    assert output.channel_names == module.channel_names
    assert torch.equal(
        output.channel_features[~output.channel_time_mask],
        torch.zeros_like(output.channel_features[~output.channel_time_mask]),
    )
    assert bool(torch.isfinite(output.channel_features).all())
    with pytest.raises(FrozenInstanceError):
        output.channel_names = ("changed",)


def test_effective_mask_combines_fine_time_and_channel_masks_explicitly() -> None:
    """Compute fine-valid AND time-valid AND channel-valid without broadcasting errors."""
    module = _module().eval()
    values = torch.zeros((2, 3, 3))
    fine_mask = torch.ones_like(values, dtype=torch.bool)
    time_mask = torch.tensor([[True, False, True], [False, False, True]])
    channel_mask = torch.tensor([[True, False, True], [False, True, True]])

    output = module(
        values,
        fine_mask,
        channel_names=module.channel_names,
        physio_time_mask=time_mask,
        physio_channel_mask=channel_mask,
    )
    expected = torch.tensor(
        [
            [
                [True, False, True],
                [False, False, False],
                [True, False, True],
            ],
            [
                [False, False, False],
                [False, False, True],
                [False, False, True],
            ],
        ]
    )
    assert torch.equal(output.channel_time_mask, expected)
    assert bool(output.channel_time_mask[0, 0, 0])
    assert not bool(output.channel_time_mask[0, 1, 0])
    assert bool(output.channel_time_mask[1, 2, 2])


@pytest.mark.parametrize(
    ("values", "mask", "exception", "message"),
    [
        (torch.ones((2, 3)), torch.ones((2, 3), dtype=torch.bool), ValueError, "shape"),
        (
            torch.ones((2, 3, 3), dtype=torch.int64),
            torch.ones((2, 3, 3), dtype=torch.bool),
            TypeError,
            "floating",
        ),
        (
            torch.ones((2, 3, 2)),
            torch.ones((2, 3, 2), dtype=torch.bool),
            ValueError,
            "channel size",
        ),
        (
            torch.ones((2, 3, 3)),
            torch.ones((2, 3, 3)),
            TypeError,
            "torch.bool",
        ),
        (
            torch.ones((2, 3, 3)),
            torch.ones((1, 3, 3), dtype=torch.bool),
            ValueError,
            "exactly match",
        ),
        (
            torch.ones((0, 3, 3)),
            torch.ones((0, 3, 3), dtype=torch.bool),
            ValueError,
            "batch size",
        ),
        (
            torch.ones((2, 0, 3)),
            torch.ones((2, 0, 3), dtype=torch.bool),
            ValueError,
            "time size",
        ),
    ],
)
def test_forward_rejects_invalid_primary_input_contract(
    values: Tensor,
    mask: Tensor,
    exception: type[Exception],
    message: str,
) -> None:
    """Reject invalid rank, dtype, C/B/T dimensions, and fine masks."""
    module = _module()
    with pytest.raises(exception, match=message):
        module(values, mask, channel_names=module.channel_names)


@pytest.mark.parametrize(
    ("names", "exception", "message"),
    [
        ("cardiac_waveform", TypeError, "non-string"),
        (("cardiac_waveform",), ValueError, "length"),
        (
            ("cardiac_waveform", "beat_interval", "beat_rate"),
            ValueError,
            "order",
        ),
        (
            ("cardiac_waveform", "beat_rate", "beat_rate"),
            ValueError,
            "duplicates",
        ),
        (
            ("cardiac_waveform", "beat_rate", ""),
            ValueError,
            "non-empty",
        ),
        (
            ("cardiac_waveform", "beat_rate", 3),
            TypeError,
            "string",
        ),
    ],
)
def test_forward_rejects_invalid_channel_name_contract(
    names: object,
    exception: type[Exception],
    message: str,
) -> None:
    """Reject missing, exchanged, duplicate, empty, and non-string names."""
    module = _module()
    values = torch.ones((1, 2, 3))
    with pytest.raises(exception, match=message):
        module(
            values,
            torch.ones_like(values, dtype=torch.bool),
            channel_names=names,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("mask_name", "mask", "exception"),
    [
        ("physio_time_mask", torch.ones((2, 3)), TypeError),
        ("physio_time_mask", torch.ones((1, 3), dtype=torch.bool), ValueError),
        ("physio_time_mask", torch.ones((2, 3, 1), dtype=torch.bool), ValueError),
        ("physio_channel_mask", torch.ones((2, 3)), TypeError),
        ("physio_channel_mask", torch.ones((1, 3), dtype=torch.bool), ValueError),
        ("physio_channel_mask", torch.ones((2, 3, 1), dtype=torch.bool), ValueError),
    ],
)
def test_forward_rejects_invalid_coarse_masks(
    mask_name: str,
    mask: Tensor,
    exception: type[Exception],
) -> None:
    """Reject float masks and every batch/time/channel shape mismatch."""
    module = _module()
    values = torch.ones((2, 3, 3))
    arguments = {mask_name: mask}
    with pytest.raises(exception, match=mask_name):
        module(
            values,
            torch.ones_like(values, dtype=torch.bool),
            channel_names=module.channel_names,
            **arguments,
        )


def test_finiteness_uses_final_effective_mask_and_preserves_all_inputs() -> None:
    """Allow NaN/Inf excluded by coarse masks while rejecting an effective NaN."""
    module = _module().eval()
    values = torch.ones((1, 2, 3))
    fine_mask = torch.ones_like(values, dtype=torch.bool)
    time_mask = torch.tensor([[True, False]])
    channel_mask = torch.tensor([[True, False, True]])
    values[0, 1, 0] = float("nan")
    values[0, 0, 1] = float("inf")
    original_values = values.clone()
    original_fine = fine_mask.clone()
    original_time = time_mask.clone()
    original_channel = channel_mask.clone()

    output = module(
        values,
        fine_mask,
        channel_names=module.channel_names,
        physio_time_mask=time_mask,
        physio_channel_mask=channel_mask,
    )

    assert bool(torch.isfinite(output.channel_features).all())
    torch.testing.assert_close(values, original_values, equal_nan=True)
    assert torch.equal(fine_mask, original_fine)
    assert torch.equal(time_mask, original_time)
    assert torch.equal(channel_mask, original_channel)

    invalid = values.clone()
    invalid[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="effective-valid"):
        module(
            invalid,
            fine_mask,
            channel_names=module.channel_names,
            physio_time_mask=time_mask,
            physio_channel_mask=channel_mask,
        )


def test_each_stem_receives_only_its_own_safe_scalar_channel() -> None:
    """Capture independent [B,T,1] stem inputs in construction order."""
    module = _module().eval()
    values = torch.tensor(
        [[[1.0, 10.0, 100.0], [2.0, float("nan"), 200.0]]]
    )
    mask = torch.tensor([[[True, True, True], [True, False, True]]])
    captured: list[list[Tensor]] = [[], [], []]
    handles = [
        stem.register_forward_pre_hook(
            lambda _module, inputs, index=index: captured[index].append(inputs[0].clone())
        )
        for index, stem in enumerate(module.channel_stems)
    ]
    try:
        module(values, mask, channel_names=module.channel_names)
    finally:
        for handle in handles:
            handle.remove()

    for channel_index in range(3):
        assert captured[channel_index][0].shape == (1, 2, 1)
    assert torch.equal(captured[0][0].squeeze(-1), torch.tensor([[1.0, 2.0]]))
    assert torch.equal(captured[1][0].squeeze(-1), torch.tensor([[10.0, 0.0]]))
    assert torch.equal(captured[2][0].squeeze(-1), torch.tensor([[100.0, 200.0]]))


def test_changing_one_channel_does_not_change_other_channel_outputs() -> None:
    """Prove that no common Linear mixes the C input dimension."""
    module = _module().eval()
    values = torch.arange(18, dtype=torch.float32).reshape(2, 3, 3)
    mask = torch.ones_like(values, dtype=torch.bool)
    changed = values.clone()
    changed[:, :, 1] += 1000.0

    baseline = module(values, mask, channel_names=module.channel_names)
    actual = module(changed, mask, channel_names=module.channel_names)

    torch.testing.assert_close(
        actual.channel_features[:, 0],
        baseline.channel_features[:, 0],
    )
    torch.testing.assert_close(
        actual.channel_features[:, 2],
        baseline.channel_features[:, 2],
    )


def test_identity_embedding_broadcasts_per_channel_and_is_masked() -> None:
    """Use one independently controlled identity row per channel and no leakage."""
    module = _module(channel_dim=2, identity=True).eval()
    assert module.channel_identity_embedding is not None
    assert module.channel_identity_embedding.shape == (3, 2)
    identities = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    with torch.no_grad():
        for stem in module.channel_stems:
            for parameter in stem.parameters():
                parameter.zero_()
        module.channel_identity_embedding.copy_(identities)
    values = torch.zeros((1, 2, 3))
    mask = torch.tensor([[[True, True, False], [True, False, False]]])

    output = module(values, mask, channel_names=module.channel_names)

    assert torch.equal(output.channel_features[0, 0, 0], identities[0])
    assert torch.equal(output.channel_features[0, 0, 1], identities[0])
    assert torch.equal(output.channel_features[0, 1, 0], identities[1])
    assert torch.equal(output.channel_features[0, 1, 1], torch.zeros(2))
    assert torch.equal(output.channel_features[0, 2], torch.zeros((2, 2)))


def test_gradient_reaches_valid_stems_inputs_and_identity_rows_only() -> None:
    """Route nonzero gradients through valid channels while blocking missing data."""
    module = _module(channel_dim=3, identity=True).train()
    values = torch.tensor(
        [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]],
        requires_grad=True,
    )
    mask = torch.tensor([[[True, True, False], [True, False, False]]])
    output = module(values, mask, channel_names=module.channel_names)
    coefficients = torch.arange(
        output.channel_features.numel(),
        dtype=values.dtype,
    ).reshape_as(output.channel_features)
    (output.channel_features * coefficients).sum().backward()

    for channel_index in (0, 1):
        _assert_finite_nonzero_gradient(module.channel_stems[channel_index])
        projection = module.channel_stems[channel_index][0]
        assert isinstance(projection, nn.Linear)
        assert projection.weight.grad is not None
        assert bool(torch.isfinite(projection.weight.grad).all())
        assert bool(projection.weight.grad.abs().sum() > 0)
    missing_gradients = [
        parameter.grad for parameter in module.channel_stems[2].parameters()
    ]
    assert all(gradient is not None for gradient in missing_gradients)
    assert all(
        torch.equal(gradient, torch.zeros_like(gradient))
        for gradient in missing_gradients
        if gradient is not None
    )
    assert values.grad is not None
    assert bool(torch.isfinite(values.grad).all())
    assert bool(values.grad[mask].abs().sum() > 0)
    assert torch.equal(values.grad[~mask], torch.zeros_like(values.grad[~mask]))
    assert module.channel_identity_embedding is not None
    assert module.channel_identity_embedding.grad is not None
    assert bool(module.channel_identity_embedding.grad[:2].abs().sum() > 0)
    assert torch.equal(
        module.channel_identity_embedding.grad[2],
        torch.zeros(3),
    )


def test_fully_missing_sample_and_batch_forward_backward_are_safe() -> None:
    """Return finite zeros and permit backward for complete missingness."""
    module = _module().train()
    values = torch.full(
        (2, 3, 3),
        float("nan"),
        requires_grad=True,
    )
    mask = torch.zeros_like(values, dtype=torch.bool)

    output = module(values, mask, channel_names=module.channel_names)

    assert torch.equal(output.channel_features, torch.zeros((2, 3, 3, 4)))
    assert not bool(output.channel_time_mask.any())
    assert not bool(output.channel_available_mask.any())
    assert not bool(output.sample_valid.any())
    output.channel_features.sum().backward()
    assert values.grad is not None
    assert torch.equal(values.grad, torch.zeros_like(values.grad))
    for parameter in module.parameters():
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad).all())
        assert torch.equal(parameter.grad, torch.zeros_like(parameter.grad))


def test_identity_disabled_has_no_parameter_and_same_output_api() -> None:
    """Omit identity state entirely while preserving output fields."""
    module = _module(identity=False).eval()
    values, mask = _input_and_mask()
    output = module(values, mask, channel_names=module.channel_names)

    assert module.channel_identity_embedding is None
    assert "channel_identity_embedding" not in module.state_dict()
    assert isinstance(output, PhysioChannelEmbeddingOutput)
    assert output.channel_features.shape == (2, 3, 3, 4)


def test_train_dropout_and_eval_determinism() -> None:
    """Enable stochastic stem dropout only in train mode."""
    module = _module(dropout=0.5)
    values = torch.arange(18, dtype=torch.float32).reshape(2, 3, 3)
    mask = torch.ones_like(values, dtype=torch.bool)
    module.train()
    train_outputs = [
        module(values, mask, channel_names=module.channel_names)
        for _ in range(4)
    ]
    assert any(
        not torch.equal(
            train_outputs[0].channel_features,
            candidate.channel_features,
        )
        for candidate in train_outputs[1:]
    )
    assert all(
        torch.equal(candidate.channel_time_mask, mask.permute(0, 2, 1))
        for candidate in train_outputs
    )

    module.eval()
    first = module(values, mask, channel_names=module.channel_names)
    second = module(values, mask, channel_names=module.channel_names)
    torch.testing.assert_close(first.channel_features, second.channel_features)
    assert torch.equal(first.channel_time_mask, second.channel_time_mask)


@pytest.mark.parametrize("identity", [False, True])
def test_state_dict_round_trip_for_both_identity_configurations(identity: bool) -> None:
    """Reproduce eval output with the same explicit construction configuration."""
    source = _module(dropout=0.2, identity=identity).eval()
    target = _module(dropout=0.2, identity=identity).eval()
    target.load_state_dict(source.state_dict())
    values, mask = _input_and_mask()

    expected = source(values, mask, channel_names=source.channel_names)
    actual = target(values, mask, channel_names=target.channel_names)

    torch.testing.assert_close(actual.channel_features, expected.channel_features)
    assert torch.equal(actual.channel_time_mask, expected.channel_time_mask)
    assert actual.channel_names == expected.channel_names


def test_identity_configuration_mismatch_is_explicit_in_state_loading() -> None:
    """Report missing or unexpected identity state for a mismatched constructor."""
    enabled = _module(identity=True)
    disabled = _module(identity=False)
    with pytest.raises(RuntimeError, match="Missing key"):
        enabled.load_state_dict(disabled.state_dict())
    with pytest.raises(RuntimeError, match="Unexpected key"):
        disabled.load_state_dict(enabled.state_dict())


def test_state_loading_rejects_different_channel_semantics_or_order() -> None:
    """Prevent index-compatible weights from silently binding to wrong channels."""
    source = _module()
    reversed_specs = tuple(reversed(_specs()))
    reordered = PhysioChannelEmbedding(reversed_specs, 4)

    with pytest.raises(RuntimeError, match="channel configuration"):
        reordered.load_state_dict(source.state_dict())
    assert reordered.channel_names == tuple(spec.name for spec in reversed_specs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_core_forward_and_gradient_support_float_dtypes(dtype: torch.dtype) -> None:
    """Preserve float32/float64 when module and input use the same dtype."""
    module = _module(identity=True).to(dtype=dtype)
    values = torch.arange(18, dtype=dtype).reshape(2, 3, 3).requires_grad_()
    mask = torch.ones_like(values, dtype=torch.bool)
    output = module(values, mask, channel_names=module.channel_names)
    loss = (output.channel_features.square()).sum()
    loss.backward()

    assert output.channel_features.dtype == dtype
    assert values.grad is not None
    assert bool(torch.isfinite(values.grad).all())
    _assert_finite_nonzero_gradient(module)


def test_module_input_dtype_mismatch_is_rejected_clearly() -> None:
    """Require callers to move module and input to one explicit dtype."""
    module = _module()
    values = torch.ones((1, 2, 3), dtype=torch.float64)
    with pytest.raises(ValueError, match="share dtype"):
        module(
            values,
            torch.ones_like(values, dtype=torch.bool),
            channel_names=module.channel_names,
        )


def test_stage_scope_contains_no_later_physio_or_dataset_logic() -> None:
    """Keep stage 9A free of fusion, temporal models, reliability, and datasets."""
    source = inspect.getsource(embedding_module).lower()
    for forbidden in (
        "multiscalephysioconv",
        "physiochannelfusion",
        "physioresidualconvblock",
        "physiotemporalencoder",
        "physioreliabilityestimator",
        "physiologicalemotionbranch",
        "conv1d",
        "gru",
        "lstm",
        "batchnorm",
        "dataset",
        "collate",
        "k-emocon",
        "clean_speech",
        "reconstruct_waveform",
        "denoise_output",
        "noise_subtraction",
        "speech_enhancement",
    ):
        assert forbidden not in source
