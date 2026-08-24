"""CPU tests for missing-channel-aware physiology channel fusion."""

import inspect
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

import emotion_model.physiology.channel_fusion as fusion_module
from emotion_model.physiology import (
    PhysioChannelFusion,
    PhysioChannelFusionOutput,
    PhysioChannelSpec,
    PhysioSignalKind,
)


def _specs(count: int = 3) -> tuple[PhysioChannelSpec, ...]:
    """Return explicit ordered ECG-waveform, HR, and RR semantics."""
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
    fusion_dim: int = 6,
    attention_hidden_dim: int | None = 3,
    refinement_hidden_dim: int | None = 5,
    dropout: float = 0.0,
    residual_scale_init: float = 0.1,
) -> PhysioChannelFusion:
    """Construct a compact deterministic fusion module."""
    torch.manual_seed(921)
    return PhysioChannelFusion(
        _specs(channels),
        channel_dim,
        fusion_dim,
        attention_hidden_dim=attention_hidden_dim,
        refinement_hidden_dim=refinement_hidden_dim,
        dropout=dropout,
        residual_scale_init=residual_scale_init,
    )


def _features_and_mask() -> tuple[Tensor, Tensor]:
    """Return [B=2,C=3,T=4,D=4] values covering all missingness cases."""
    features = torch.arange(96, dtype=torch.float32).reshape(2, 3, 4, 4) / 10
    mask = torch.tensor(
        [
            [
                [True, True, False, True],
                [True, False, False, True],
                [False, True, False, True],
            ],
            [
                [False, False, False, False],
                [False, False, False, False],
                [False, False, False, False],
            ],
        ]
    )
    return features, mask


def _names() -> tuple[str, ...]:
    """Return default names in configured order."""
    return tuple(spec.name for spec in _specs())


def _assert_finite_nonzero(tensor: Tensor | None) -> None:
    """Require an existing finite gradient with nonzero signal."""
    assert tensor is not None
    assert bool(torch.isfinite(tensor).all())
    assert bool(tensor.abs().sum() > 0)


def _assert_zero_or_none(tensor: Tensor | None) -> None:
    """Require no gradient or an exactly zero finite gradient."""
    if tensor is None:
        return
    assert bool(torch.isfinite(tensor).all())
    assert torch.equal(tensor, torch.zeros_like(tensor))


def test_constructor_registers_independent_projectors_and_shared_networks() -> None:
    """Create eager ordered channel projectors, scorer, and refinement."""
    module = PhysioChannelFusion(_specs(), 4, 6)

    assert module.channel_specs == _specs()
    assert module.channel_names == (
        "cardiac_waveform",
        "beat_rate",
        "beat_interval",
    )
    assert module.channel_dim == 4
    assert module.fusion_dim == 6
    assert module.attention_hidden_dim == 3
    assert module.refinement_hidden_dim == 6
    assert isinstance(module.channel_projectors, nn.ModuleList)
    assert len(module.channel_projectors) == 3
    assert len({id(projector) for projector in module.channel_projectors}) == 3
    assert module.residual_scale.shape == ()
    assert float(module.residual_scale.detach()) == pytest.approx(0.1)
    state_names = tuple(module.state_dict())
    for channel_index in range(3):
        assert any(
            name.startswith(f"channel_projectors.{channel_index}.")
            for name in state_names
        )
    assert any(name.startswith("attention_scorer.") for name in state_names)
    assert any(name.startswith("refinement.") for name in state_names)
    assert not any(isinstance(layer, nn.LazyLinear) for layer in module.modules())
    assert not any(
        isinstance(layer, nn.modules.batchnorm._BatchNorm)
        for layer in module.modules()
    )


def test_single_channel_and_scalar_dimension_preserve_information() -> None:
    """Avoid LayerNorm(1) in scalar projection and scorer paths."""
    module = _module(
        channels=1,
        channel_dim=1,
        fusion_dim=1,
        attention_hidden_dim=1,
        refinement_hidden_dim=1,
    )
    assert isinstance(module.channel_projectors[0][0], nn.Identity)
    assert isinstance(module.attention_scorer[0], nn.Identity)
    output = module(
        torch.tensor([[[[1.0], [2.0], [3.0]]]]),
        torch.ones((1, 1, 3), dtype=torch.bool),
        channel_names=module.channel_names,
    )
    assert output.physio_sequence.shape == (1, 3, 1)
    assert torch.equal(
        output.channel_attention_weights,
        torch.ones((1, 3, 1)),
    )


@pytest.mark.parametrize(
    ("argument", "value", "exception", "message"),
    [
        ("channel_specs", (), ValueError, "at least one"),
        ("channel_specs", "bad", TypeError, "non-string"),
        ("channel_specs", (object(),), TypeError, "PhysioChannelSpec"),
        ("channel_dim", 0, ValueError, "channel_dim"),
        ("channel_dim", True, TypeError, "channel_dim"),
        ("fusion_dim", 0, ValueError, "fusion_dim"),
        ("fusion_dim", 1.5, TypeError, "fusion_dim"),
        ("attention_hidden_dim", 0, ValueError, "attention_hidden_dim"),
        ("attention_hidden_dim", False, TypeError, "attention_hidden_dim"),
        ("refinement_hidden_dim", 0, ValueError, "refinement_hidden_dim"),
        ("refinement_hidden_dim", 2.5, TypeError, "refinement_hidden_dim"),
        ("dropout", -0.1, ValueError, "dropout"),
        ("dropout", 1.1, ValueError, "dropout"),
        ("dropout", float("nan"), ValueError, "dropout"),
        ("dropout", True, TypeError, "dropout"),
        ("residual_scale_init", -0.1, ValueError, "residual_scale_init"),
        ("residual_scale_init", float("inf"), ValueError, "residual_scale_init"),
        ("residual_scale_init", True, TypeError, "residual_scale_init"),
    ],
)
def test_constructor_rejects_invalid_configuration(
    argument: str,
    value: object,
    exception: type[Exception],
    message: str,
) -> None:
    """Reject invalid channel, dimension, dropout, and residual configuration."""
    arguments: dict[str, Any] = {
        "channel_specs": _specs(),
        "channel_dim": 4,
        "fusion_dim": 6,
    }
    arguments[argument] = value
    with pytest.raises(exception, match=message):
        PhysioChannelFusion(**arguments)


def test_constructor_rejects_duplicate_names_without_sorting() -> None:
    """Reject ambiguous channel identity while preserving caller order."""
    duplicate = (
        PhysioChannelSpec("same", PhysioSignalKind.BVP, 64.0, "a.u."),
        PhysioChannelSpec("same", PhysioSignalKind.EDA, 4.0, "uS"),
    )
    with pytest.raises(ValueError, match="unique"):
        PhysioChannelFusion(duplicate, 4, 6)


def test_forward_output_contract_masks_coverage_and_frozen_dataclass() -> None:
    """Return correctly shaped finite outputs derived from explicit masks."""
    module = _module().eval()
    features, mask = _features_and_mask()
    output = module(features, mask, channel_names=module.channel_names)

    assert isinstance(output, PhysioChannelFusionOutput)
    assert output.physio_sequence.shape == (2, 4, 6)
    assert output.channel_attention_weights.shape == (2, 4, 3)
    assert output.channel_coverage.shape == (2, 4, 1)
    assert output.physio_time_mask.dtype == torch.bool
    assert output.channel_available_mask.dtype == torch.bool
    assert output.sample_valid.dtype == torch.bool
    assert torch.equal(
        output.physio_time_mask,
        torch.tensor([[True, True, False, True], [False, False, False, False]]),
    )
    assert torch.equal(
        output.channel_available_mask,
        torch.tensor([[True, True, True], [False, False, False]]),
    )
    assert torch.equal(output.sample_valid, torch.tensor([True, False]))
    expected_coverage = torch.tensor(
        [[[2 / 3], [2 / 3], [0.0], [1.0]], [[0.0], [0.0], [0.0], [0.0]]]
    )
    assert torch.allclose(output.channel_coverage, expected_coverage)
    assert bool((output.channel_coverage >= 0).all())
    assert bool((output.channel_coverage <= 1).all())
    assert bool((output.channel_attention_weights >= 0).all())
    assert output.channel_names == module.channel_names
    assert bool(torch.isfinite(output.physio_sequence).all())
    with pytest.raises(FrozenInstanceError):
        output.sample_valid = torch.ones(2, dtype=torch.bool)  # type: ignore[misc]


@pytest.mark.parametrize(
    ("features", "mask", "exception", "message"),
    [
        (
            torch.ones((2, 3, 4)),
            torch.ones((2, 3, 4), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones((2, 3, 4, 4), dtype=torch.int64),
            torch.ones((2, 3, 4), dtype=torch.bool),
            TypeError,
            "floating",
        ),
        (
            torch.ones((2, 2, 4, 4)),
            torch.ones((2, 2, 4), dtype=torch.bool),
            ValueError,
            "channel size",
        ),
        (
            torch.ones((2, 3, 4, 5)),
            torch.ones((2, 3, 4), dtype=torch.bool),
            ValueError,
            "hidden size",
        ),
        (
            torch.ones((2, 3, 4, 4)),
            torch.ones((2, 3, 4)),
            TypeError,
            "torch.bool",
        ),
        (
            torch.ones((2, 3, 4, 4)),
            torch.ones((2, 3, 1), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones((0, 3, 4, 4)),
            torch.ones((0, 3, 4), dtype=torch.bool),
            ValueError,
            "batch size",
        ),
        (
            torch.ones((2, 3, 0, 4)),
            torch.ones((2, 3, 0), dtype=torch.bool),
            ValueError,
            "time size",
        ),
    ],
)
def test_forward_rejects_invalid_tensor_contracts(
    features: Tensor,
    mask: Tensor,
    exception: type[Exception],
    message: str,
) -> None:
    """Reject incorrect feature/mask shapes and dtypes without broadcasting."""
    with pytest.raises(exception, match=message):
        _module()(features, mask, channel_names=_names())


@pytest.mark.parametrize(
    ("names", "exception", "message"),
    [
        ("cardiac_waveform", TypeError, "non-string"),
        (("cardiac_waveform",), ValueError, "length"),
        (
            ("beat_rate", "cardiac_waveform", "beat_interval"),
            ValueError,
            "order",
        ),
        (("cardiac_waveform", "", "beat_interval"), ValueError, "non-empty"),
        (
            ("cardiac_waveform", "beat_rate", "beat_rate"),
            ValueError,
            "duplicates",
        ),
        (("cardiac_waveform", "beat_rate", 3), TypeError, "string"),
    ],
)
def test_forward_rejects_invalid_channel_names(
    names: Any,
    exception: type[Exception],
    message: str,
) -> None:
    """Require exact explicit channel names and ordering."""
    with pytest.raises(exception, match=message):
        _module()(
            torch.ones((1, 3, 2, 4)),
            torch.ones((1, 3, 2), dtype=torch.bool),
            channel_names=names,
        )


def test_forward_rejects_dtype_and_device_incompatibility() -> None:
    """Require features, mask, and parameters to share dtype and device."""
    module = _module()
    mask = torch.ones((1, 3, 2), dtype=torch.bool)
    with pytest.raises(ValueError, match="share dtype"):
        module(
            torch.ones((1, 3, 2, 4), dtype=torch.float64),
            mask,
            channel_names=module.channel_names,
        )
    with pytest.raises(ValueError, match="share a device"):
        module(
            torch.ones((1, 3, 2, 4)),
            torch.ones((1, 3, 2), dtype=torch.bool, device="meta"),
            channel_names=module.channel_names,
        )


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_valid_nonfinite_features_are_rejected(bad_value: float) -> None:
    """Reject every non-finite value declared valid by the project mask."""
    module = _module()
    features = torch.ones((1, 3, 2, 4))
    mask = torch.ones((1, 3, 2), dtype=torch.bool)
    features[0, 1, 1, 2] = bad_value
    with pytest.raises(ValueError, match="valid positions"):
        module(features, mask, channel_names=module.channel_names)


def test_padding_nan_inf_are_safe_and_inputs_are_not_modified() -> None:
    """Sanitize invalid placeholders before all projection and attention layers."""
    module = _module().eval()
    features, mask = _features_and_mask()
    features[~mask] = float("nan")
    features[1, 2, 3] = float("inf")
    features_before = features.clone()
    mask_before = mask.clone()
    output = module(features, mask, channel_names=module.channel_names)

    assert torch.allclose(features, features_before, equal_nan=True)
    assert torch.equal(mask, mask_before)
    assert bool(torch.isfinite(output.physio_sequence).all())
    assert bool(torch.isfinite(output.channel_attention_weights).all())
    assert torch.equal(
        output.physio_sequence[~output.physio_time_mask],
        torch.zeros_like(output.physio_sequence[~output.physio_time_mask]),
    )


def test_projectors_receive_only_corresponding_channel_in_btd_order() -> None:
    """Capture every independent projector input as its own [B,T,D] channel."""
    module = _module(channels=2).eval()
    features = torch.randn(2, 2, 5, 4)
    mask = torch.tensor(
        [
            [[True, True, False, True, True], [True, False, True, True, True]],
            [[True, True, True, True, True], [False, True, True, False, True]],
        ]
    )
    captured: list[Tensor] = []

    def capture(_module: nn.Module, arguments: tuple[Tensor, ...]) -> None:
        captured.append(arguments[0].detach().clone())

    handles = [
        projector.register_forward_pre_hook(capture)
        for projector in module.channel_projectors
    ]
    try:
        module(features, mask, channel_names=module.channel_names)
    finally:
        for handle in handles:
            handle.remove()
    safe = torch.where(mask.unsqueeze(-1), features, torch.zeros_like(features))
    assert len(captured) == 2
    assert captured[0].shape == (2, 5, 4)
    assert captured[1].shape == (2, 5, 4)
    assert torch.equal(captured[0], safe[:, 0])
    assert torch.equal(captured[1], safe[:, 1])


def test_projected_stack_order_and_missing_positions_are_preserved() -> None:
    """Pass [B,C,T,F] to the shared scorer with projection bias masked away."""
    module = _module(channels=2).eval()
    features = torch.randn(1, 2, 4, 4)
    mask = torch.tensor([[[True, False, True, True], [False, True, True, False]]])
    captured: list[Tensor] = []

    def capture(_module: nn.Module, arguments: tuple[Tensor, ...]) -> None:
        captured.append(arguments[0].detach().clone())

    handle = module.attention_scorer.register_forward_pre_hook(capture)
    try:
        module(features, mask, channel_names=module.channel_names)
    finally:
        handle.remove()
    assert captured[0].shape == (1, 2, 4, 6)
    assert torch.equal(
        captured[0][~mask],
        torch.zeros_like(captured[0][~mask]),
    )


def test_captured_bctf_projection_uses_independent_btcf_weighted_sum() -> None:
    """Verify the production permutation with a loop over captured channel features."""
    module = _module(
        channels=3,
        residual_scale_init=0.0,
    ).eval()
    features = torch.randn(2, 3, 4, 4)
    mask = torch.tensor(
        [
            [
                [True, True, False, True],
                [True, False, True, True],
                [False, True, True, True],
            ],
            [
                [True, False, True, False],
                [False, True, True, False],
                [True, True, False, False],
            ],
        ]
    )
    captured: list[Tensor] = []

    def capture(_module: nn.Module, arguments: tuple[Tensor, ...]) -> None:
        captured.append(arguments[0].detach().clone())

    handle = module.attention_scorer.register_forward_pre_hook(capture)
    try:
        output = module(features, mask, channel_names=module.channel_names)
    finally:
        handle.remove()

    assert captured[0].shape == (2, 3, 4, 6)
    expected = torch.zeros((2, 4, 6))
    for batch_index in range(2):
        for time_index in range(4):
            for channel_index in range(3):
                expected[batch_index, time_index] += (
                    output.channel_attention_weights[
                        batch_index,
                        time_index,
                        channel_index,
                    ]
                    * captured[0][
                        batch_index,
                        channel_index,
                        time_index,
                    ]
                )
    assert torch.allclose(output.physio_sequence, expected)


def test_changing_one_channel_does_not_change_other_projector_output() -> None:
    """Keep projection independent before attention performs explicit fusion."""
    module = _module(channels=2).eval()
    baseline = torch.randn(1, 2, 4, 4)
    changed = baseline.clone()
    changed[:, 0, :, 0] += 20.0
    mask = torch.ones((1, 2, 4), dtype=torch.bool)

    def capture_outputs(values: Tensor) -> list[Tensor]:
        captured: list[Tensor] = []
        handles = [
            projector.register_forward_hook(
                lambda _module, _arguments, output: captured.append(
                    output.detach().clone()
                )
            )
            for projector in module.channel_projectors
        ]
        try:
            module(values, mask, channel_names=module.channel_names)
        finally:
            for handle in handles:
                handle.remove()
        return captured

    first = capture_outputs(baseline)
    second = capture_outputs(changed)
    assert not torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])


def test_attention_calls_public_safe_softmax_only_along_channel_dimension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify [B,T,C] mask permutation and channel-only normalization."""
    original = fusion_module.safe_masked_softmax
    calls: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []

    def recording_softmax(logits: Tensor, mask: Tensor, dim: int = -1) -> Tensor:
        calls.append((tuple(logits.shape), tuple(mask.shape), dim))
        return original(logits, mask, dim=dim)

    monkeypatch.setattr(fusion_module, "safe_masked_softmax", recording_softmax)
    module = _module().eval()
    features, mask = _features_and_mask()
    output = module(features, mask, channel_names=module.channel_names)

    assert calls == [((2, 4, 3), (2, 4, 3), 2)]
    assert torch.equal(
        output.channel_attention_weights[~mask.permute(0, 2, 1)],
        torch.zeros_like(
            output.channel_attention_weights[~mask.permute(0, 2, 1)]
        ),
    )


def test_attention_missing_rules_and_coverage_use_mask_counts() -> None:
    """Normalize valid channels, handle singleton/all-missing, and count coverage."""
    module = _module().eval()
    features, mask = _features_and_mask()
    output = module(features, mask, channel_names=module.channel_names)
    attention_mask = mask.permute(0, 2, 1)
    weights = output.channel_attention_weights

    assert torch.equal(weights[~attention_mask], torch.zeros_like(weights[~attention_mask]))
    sums = weights.sum(dim=2)
    assert torch.allclose(
        sums[output.physio_time_mask],
        torch.ones_like(sums[output.physio_time_mask]),
    )
    assert torch.equal(weights[0, 2], torch.zeros(3))
    assert torch.equal(weights[1], torch.zeros_like(weights[1]))
    singleton_features = torch.randn(1, 3, 2, 4)
    singleton_mask = torch.tensor(
        [[[False, True], [True, False], [False, False]]]
    )
    singleton = module(
        singleton_features,
        singleton_mask,
        channel_names=module.channel_names,
    )
    assert torch.equal(
        singleton.channel_attention_weights,
        torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]]),
    )
    assert torch.equal(
        singleton.channel_coverage,
        torch.full((1, 2, 1), 1 / 3),
    )


def test_manual_attention_fused_base_and_refinement_formula() -> None:
    """Independently reproduce projection, logits, weighted sum, and refinement."""
    module = _module(
        channels=2,
        channel_dim=1,
        fusion_dim=1,
        attention_hidden_dim=1,
        refinement_hidden_dim=1,
        residual_scale_init=0.3,
    ).eval()
    with torch.no_grad():
        first_projection = module.channel_projectors[0][1]
        second_projection = module.channel_projectors[1][1]
        assert isinstance(first_projection, nn.Linear)
        assert isinstance(second_projection, nn.Linear)
        first_projection.weight.fill_(1.2)
        first_projection.bias.fill_(0.1)
        second_projection.weight.fill_(-0.7)
        second_projection.bias.fill_(0.3)
        scorer_first = module.attention_scorer[1]
        scorer_last = module.attention_scorer[4]
        assert isinstance(scorer_first, nn.Linear)
        assert isinstance(scorer_last, nn.Linear)
        scorer_first.weight.fill_(0.8)
        scorer_first.bias.fill_(-0.2)
        scorer_last.weight.fill_(1.4)
        scorer_last.bias.fill_(0.05)
        refinement_first = module.refinement[1]
        refinement_last = module.refinement[4]
        assert isinstance(refinement_first, nn.Linear)
        assert isinstance(refinement_last, nn.Linear)
        refinement_first.weight.copy_(torch.tensor([[0.6, -0.4]]))
        refinement_first.bias.fill_(0.15)
        refinement_last.weight.fill_(1.1)
        refinement_last.bias.fill_(-0.05)

    features = torch.tensor(
        [[[[1.0], [2.0], [99.0]], [[3.0], [88.0], [77.0]]]]
    )
    mask = torch.tensor([[[True, True, False], [True, False, False]]])
    output = module(features, mask, channel_names=module.channel_names)

    safe = torch.where(mask.unsqueeze(-1), features, torch.zeros_like(features))
    projection_layers = (
        module.channel_projectors[0][1],
        module.channel_projectors[1][1],
    )
    projected_by_channel = []
    for channel_index, projection in enumerate(projection_layers):
        assert isinstance(projection, nn.Linear)
        projected = F.gelu(F.linear(safe[:, channel_index], projection.weight, projection.bias))
        projected_by_channel.append(
            torch.where(
                mask[:, channel_index].unsqueeze(-1),
                projected,
                torch.zeros_like(projected),
            )
        )
    projected = torch.stack(projected_by_channel, dim=2)
    logits = []
    for channel_index in range(2):
        hidden = torch.tanh(
            F.linear(
                projected[:, :, channel_index],
                scorer_first.weight,
                scorer_first.bias,
            )
        )
        logits.append(F.linear(hidden, scorer_last.weight, scorer_last.bias).squeeze(-1))
    logits_bt = torch.stack(logits, dim=2)
    expected_weights = torch.zeros_like(logits_bt)
    expected_weights[:, 0] = torch.softmax(logits_bt[:, 0], dim=1)
    expected_weights[:, 1, 0] = 1.0
    expected_fused = torch.zeros((1, 3, 1))
    for channel_index in range(2):
        expected_fused += (
            expected_weights[:, :, channel_index].unsqueeze(-1)
            * projected[:, :, channel_index]
        )
    coverage = torch.tensor([[[1.0], [0.5], [0.0]]])
    refinement_input = torch.cat((expected_fused, coverage), dim=-1)
    normalization = module.refinement[0]
    assert isinstance(normalization, nn.LayerNorm)
    normalized = F.layer_norm(
        refinement_input,
        normalization.normalized_shape,
        normalization.weight,
        normalization.bias,
        normalization.eps,
    )
    refinement_hidden = F.gelu(
        F.linear(normalized, refinement_first.weight, refinement_first.bias)
    )
    refinement = F.linear(
        refinement_hidden,
        refinement_last.weight,
        refinement_last.bias,
    )
    expected_sequence = expected_fused + 0.3 * refinement
    expected_sequence[:, 2] = 0.0

    assert torch.allclose(output.channel_attention_weights, expected_weights)
    assert torch.allclose(output.channel_coverage, coverage)
    assert torch.allclose(output.physio_sequence, expected_sequence)


def test_coverage_independently_changes_refinement_for_same_fused_base() -> None:
    """Prove observable coverage enters refinement rather than attention weights."""
    module = _module(
        channels=2,
        channel_dim=1,
        fusion_dim=1,
        attention_hidden_dim=1,
        refinement_hidden_dim=1,
        residual_scale_init=1.0,
    ).eval()
    with torch.no_grad():
        for projector in module.channel_projectors:
            projection = projector[1]
            assert isinstance(projection, nn.Linear)
            projection.weight.fill_(1.0)
            projection.bias.zero_()
        scorer_first = module.attention_scorer[1]
        scorer_last = module.attention_scorer[4]
        assert isinstance(scorer_first, nn.Linear)
        assert isinstance(scorer_last, nn.Linear)
        scorer_first.weight.zero_()
        scorer_first.bias.zero_()
        scorer_last.weight.zero_()
        scorer_last.bias.zero_()
        refinement_first = module.refinement[1]
        refinement_last = module.refinement[4]
        assert isinstance(refinement_first, nn.Linear)
        assert isinstance(refinement_last, nn.Linear)
        refinement_first.weight.copy_(torch.tensor([[0.0, 1.0]]))
        refinement_first.bias.zero_()
        refinement_last.weight.fill_(1.0)
        refinement_last.bias.zero_()

    features = torch.ones((1, 2, 2, 1))
    mask = torch.tensor([[[True, True], [False, True]]])
    output = module(features, mask, channel_names=module.channel_names)

    assert torch.allclose(output.channel_coverage, torch.tensor([[[0.5], [1.0]]]))
    assert not torch.equal(
        output.physio_sequence[:, 0],
        output.physio_sequence[:, 1],
    )


def test_pointwise_fusion_change_does_not_leak_to_other_times() -> None:
    """Keep projection, attention, and refinement independent across time."""
    module = _module(channels=2).eval()
    baseline = torch.randn(1, 2, 5, 4)
    changed = baseline.clone()
    changed[:, 0, 2, 0] += 20.0
    mask = torch.ones((1, 2, 5), dtype=torch.bool)
    first = module(baseline, mask, channel_names=module.channel_names)
    second = module(changed, mask, channel_names=module.channel_names)

    assert not torch.equal(first.physio_sequence[:, 2], second.physio_sequence[:, 2])
    assert torch.equal(first.physio_sequence[:, :2], second.physio_sequence[:, :2])
    assert torch.equal(first.physio_sequence[:, 3:], second.physio_sequence[:, 3:])
    assert torch.equal(
        first.channel_attention_weights[:, :2],
        second.channel_attention_weights[:, :2],
    )
    assert torch.equal(
        first.channel_attention_weights[:, 3:],
        second.channel_attention_weights[:, 3:],
    )


def test_missing_time_channel_and_sample_outputs_stay_strictly_zero() -> None:
    """Prevent projection, scorer, and refinement biases from leaking."""
    module = _module().eval()
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if name.endswith("bias"):
                parameter.fill_(9.0)
    features, mask = _features_and_mask()
    features[~mask] = float("nan")
    output = module(features, mask, channel_names=module.channel_names)
    attention_mask = mask.permute(0, 2, 1)

    assert torch.equal(
        output.channel_attention_weights[~attention_mask],
        torch.zeros_like(output.channel_attention_weights[~attention_mask]),
    )
    assert torch.equal(output.channel_attention_weights[0, 2], torch.zeros(3))
    assert torch.equal(output.channel_coverage[0, 2], torch.zeros(1))
    assert torch.equal(output.physio_sequence[0, 2], torch.zeros(6))
    assert torch.equal(
        output.physio_sequence[1],
        torch.zeros_like(output.physio_sequence[1]),
    )
    assert torch.equal(
        output.channel_attention_weights[1],
        torch.zeros_like(output.channel_attention_weights[1]),
    )
    assert torch.equal(
        output.channel_coverage[1],
        torch.zeros_like(output.channel_coverage[1]),
    )
    assert not bool(output.sample_valid[1])
    assert bool(torch.isfinite(output.physio_sequence).all())


def test_attention_weights_keep_autograd_and_all_active_paths_receive_gradients() -> None:
    """Require finite nonzero gradients through projection, scorer, and refinement."""
    module = _module(
        channels=3,
        channel_dim=4,
        fusion_dim=5,
        attention_hidden_dim=4,
        refinement_hidden_dim=6,
        residual_scale_init=0.3,
    ).train()
    features = torch.randn(2, 3, 6, 4, requires_grad=True)
    mask = torch.ones((2, 3, 6), dtype=torch.bool)
    output = module(features, mask, channel_names=module.channel_names)
    assert output.channel_attention_weights.requires_grad
    output.channel_attention_weights.retain_grad()
    sequence_weights = torch.linspace(0.2, 1.7, steps=60).reshape(2, 6, 5)
    loss = (output.physio_sequence.square() * sequence_weights).sum()
    loss.backward()

    for projector in module.channel_projectors:
        projection = projector[1]
        assert isinstance(projection, nn.Linear)
        _assert_finite_nonzero(projection.weight.grad)
    scorer_first = module.attention_scorer[1]
    scorer_last = module.attention_scorer[4]
    assert isinstance(scorer_first, nn.Linear)
    assert isinstance(scorer_last, nn.Linear)
    _assert_finite_nonzero(scorer_first.weight.grad)
    _assert_finite_nonzero(scorer_last.weight.grad)
    refinement_first = module.refinement[1]
    refinement_last = module.refinement[4]
    assert isinstance(refinement_first, nn.Linear)
    assert isinstance(refinement_last, nn.Linear)
    _assert_finite_nonzero(refinement_first.weight.grad)
    _assert_finite_nonzero(refinement_last.weight.grad)
    _assert_finite_nonzero(module.residual_scale.grad)
    _assert_finite_nonzero(output.channel_attention_weights.grad)
    assert features.grad is not None
    assert bool(torch.isfinite(features.grad).all())
    assert bool(features.grad.abs().sum() > 0)


def test_invalid_inputs_and_fully_missing_channel_have_zero_gradients() -> None:
    """Block gradients to invalid positions and a channel absent from the batch."""
    module = _module(channels=2).train()
    features = torch.randn(1, 2, 6, 4, requires_grad=True)
    mask = torch.tensor(
        [
            [
                [True, False, True, True, False, True],
                [False, False, False, False, False, False],
            ]
        ]
    )
    output = module(features, mask, channel_names=module.channel_names)
    output.physio_sequence.square().sum().backward()

    assert features.grad is not None
    assert bool(features.grad[mask].abs().sum() > 0)
    assert torch.equal(
        features.grad[~mask],
        torch.zeros_like(features.grad[~mask]),
    )
    for parameter in module.channel_projectors[1].parameters():
        _assert_zero_or_none(parameter.grad)
    active_projection = module.channel_projectors[0][1]
    assert isinstance(active_projection, nn.Linear)
    _assert_finite_nonzero(active_projection.weight.grad)


def test_fully_missing_batch_forward_backward_is_finite() -> None:
    """Return exact zeros and finite zero gradients for an entirely absent sample set."""
    module = _module(channels=2).train()
    features = torch.full(
        (2, 2, 5, 4),
        float("nan"),
        requires_grad=True,
    )
    mask = torch.zeros((2, 2, 5), dtype=torch.bool)
    output = module(features, mask, channel_names=module.channel_names)
    output.physio_sequence.sum().backward()

    assert torch.equal(output.physio_sequence, torch.zeros_like(output.physio_sequence))
    assert torch.equal(
        output.channel_attention_weights,
        torch.zeros_like(output.channel_attention_weights),
    )
    assert torch.equal(output.channel_coverage, torch.zeros_like(output.channel_coverage))
    assert not bool(output.physio_time_mask.any())
    assert not bool(output.channel_available_mask.any())
    assert not bool(output.sample_valid.any())
    assert features.grad is not None
    assert bool(torch.isfinite(features.grad).all())
    assert torch.equal(features.grad, torch.zeros_like(features.grad))
    for parameter in module.parameters():
        _assert_zero_or_none(parameter.grad)


def test_train_dropout_changes_sequence_but_not_masks_or_coverage() -> None:
    """Apply dropout only to learned paths while observable validity stays fixed."""
    module = _module(channels=2, dropout=0.6)
    features = torch.randn(2, 2, 8, 4)
    mask = torch.tensor(
        [
            [[True] * 8, [True, False, True, False, True, False, True, False]],
            [[True] * 8, [True] * 8],
        ]
    )
    module.train()
    train_outputs = [
        module(features, mask, channel_names=module.channel_names)
        for _ in range(4)
    ]
    assert any(
        not torch.equal(train_outputs[0].physio_sequence, candidate.physio_sequence)
        for candidate in train_outputs[1:]
    )
    assert all(
        torch.equal(candidate.physio_time_mask, train_outputs[0].physio_time_mask)
        for candidate in train_outputs
    )
    assert all(
        torch.equal(
            candidate.channel_available_mask,
            train_outputs[0].channel_available_mask,
        )
        for candidate in train_outputs
    )
    assert all(
        torch.equal(candidate.sample_valid, train_outputs[0].sample_valid)
        for candidate in train_outputs
    )
    assert all(
        torch.equal(candidate.channel_coverage, train_outputs[0].channel_coverage)
        for candidate in train_outputs
    )

    module.eval()
    first = module(features, mask, channel_names=module.channel_names)
    second = module(features, mask, channel_names=module.channel_names)
    assert torch.equal(first.physio_sequence, second.physio_sequence)
    assert torch.equal(first.channel_attention_weights, second.channel_attention_weights)
    assert torch.equal(first.channel_coverage, second.channel_coverage)


def test_state_dict_round_trip_preserves_eval_outputs() -> None:
    """Restore all learned state under an identical explicit construction."""
    source = _module(dropout=0.2).eval()
    target = _module(dropout=0.2).eval()
    target.load_state_dict(source.state_dict())
    features, mask = _features_and_mask()
    expected = source(features, mask, channel_names=source.channel_names)
    actual = target(features, mask, channel_names=target.channel_names)
    assert torch.equal(expected.physio_sequence, actual.physio_sequence)
    assert torch.equal(
        expected.channel_attention_weights,
        actual.channel_attention_weights,
    )
    assert torch.equal(expected.channel_coverage, actual.channel_coverage)
    assert target.channel_specs == _specs()


def test_strict_loading_rejects_architecture_order_and_semantic_mismatch() -> None:
    """Validate complete configuration without overwriting constructor semantics."""
    source = _module()
    architecture_mismatch = _module(attention_hidden_dim=4)
    with pytest.raises(RuntimeError, match="configuration|size mismatch"):
        architecture_mismatch.load_state_dict(source.state_dict())
    shape_compatible_dropout_mismatch = _module(dropout=0.2)
    with pytest.raises(RuntimeError, match="configuration"):
        shape_compatible_dropout_mismatch.load_state_dict(source.state_dict())

    reordered = PhysioChannelFusion(
        tuple(reversed(_specs())),
        4,
        6,
        attention_hidden_dim=3,
        refinement_hidden_dim=5,
        dropout=0.0,
    )
    original_names = reordered.channel_names
    with pytest.raises(RuntimeError, match="configuration"):
        reordered.load_state_dict(source.state_dict())
    assert reordered.channel_names == original_names



@pytest.mark.parametrize(
    ("name", "signal_kind", "rate", "unit", "description"),
    [
        (
            "renamed_waveform",
            PhysioSignalKind.ECG_WAVEFORM,
            128.0,
            "mV",
            None,
        ),
        (
            "cardiac_waveform",
            PhysioSignalKind.HEART_RATE,
            128.0,
            "mV",
            None,
        ),
        (
            "cardiac_waveform",
            PhysioSignalKind.ECG_WAVEFORM,
            129.0,
            "mV",
            None,
        ),
        (
            "cardiac_waveform",
            PhysioSignalKind.ECG_WAVEFORM,
            128.0,
            "V",
            None,
        ),
        (
            "cardiac_waveform",
            PhysioSignalKind.ECG_WAVEFORM,
            128.0,
            "mV",
            "different description",
        ),
    ],
)
def test_checkpoint_validates_every_channel_semantic_field(
    name: str,
    signal_kind: PhysioSignalKind,
    rate: float,
    unit: str,
    description: str | None,
) -> None:
    """Reject every complete-spec mismatch without replacing constructor state."""
    source = _module()
    changed_specs = (
        PhysioChannelSpec(name, signal_kind, rate, unit, description),
        *_specs()[1:],
    )
    target = PhysioChannelFusion(
        changed_specs,
        4,
        6,
        attention_hidden_dim=3,
        refinement_hidden_dim=5,
        dropout=0.0,
    )
    with pytest.raises(RuntimeError, match="configuration"):
        target.load_state_dict(source.state_dict())
    assert target.channel_specs == changed_specs


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_core_path_supports_float32_and_float64(dtype: torch.dtype) -> None:
    """Preserve a shared floating dtype through forward and backward."""
    module = _module(channels=2).to(dtype=dtype)
    features = torch.randn(2, 2, 6, 4, dtype=dtype, requires_grad=True)
    mask = torch.ones((2, 2, 6), dtype=torch.bool)
    output = module(features, mask, channel_names=module.channel_names)
    output.physio_sequence.square().sum().backward()
    assert output.physio_sequence.dtype == dtype
    assert output.channel_coverage.dtype == dtype
    assert output.channel_attention_weights.dtype == dtype
    assert features.grad is not None
    assert bool(torch.isfinite(features.grad).all())
    assert bool(features.grad.abs().sum() > 0)


def test_forward_creates_no_dynamic_modules_or_parameters() -> None:
    """Keep all architecture and state registration fixed at construction."""
    module = _module()
    state_before = tuple(module.state_dict())
    module(
        torch.randn(1, 3, 4, 4),
        torch.ones((1, 3, 4), dtype=torch.bool),
        channel_names=module.channel_names,
    )
    assert tuple(module.state_dict()) == state_before


def test_public_exports_and_stage_scope_exclude_later_modules() -> None:
    """Expose stable APIs while excluding temporal, reliability, and data layers."""
    import emotion_model.physiology as physiology

    assert physiology.PhysioChannelFusion is PhysioChannelFusion
    assert physiology.PhysioChannelFusionOutput is PhysioChannelFusionOutput
    source = inspect.getsource(fusion_module).lower()
    forbidden = (
        "physioresidualconvblock",
        "physiotemporalencoder",
        "physioreliabilityestimator",
        "physiologicalemotionbranch",
        "classifier",
        "dataset",
        "dataloader",
        "conv1d",
        "batchnorm",
        "k-emocon",
        "clean_speech",
        "reconstruct_waveform",
        "denoise_output",
        "noise_subtraction",
        "speech_enhancement",
    )
    assert not any(term in source for term in forbidden)
    assert not any(
        isinstance(layer, (nn.Conv1d, nn.GRU, nn.LSTM))
        for layer in _module().modules()
    )
