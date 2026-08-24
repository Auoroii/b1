"""CPU tests for independent multi-scale physiology temporal convolutions."""

import inspect
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

import emotion_model.physiology.multiscale_conv as multiscale_module
from emotion_model.physiology import (
    MultiScalePhysioConv,
    MultiScalePhysioConvOutput,
    PhysioChannelSpec,
    PhysioSignalKind,
)


def _specs(count: int = 3) -> tuple[PhysioChannelSpec, ...]:
    """Return ordered, explicit, dataset-independent channel semantics."""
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
    branch_dim: int | None = 2,
    scales: tuple[tuple[int, int], ...] = ((3, 1), (5, 1), (3, 3)),
    dropout: float = 0.0,
    residual_scale_init: float = 0.1,
    indicator: bool = True,
) -> MultiScalePhysioConv:
    """Construct a compact deterministic test module."""
    torch.manual_seed(911)
    return MultiScalePhysioConv(
        _specs(channels),
        channel_dim,
        branch_dim=branch_dim,
        scales=scales,
        dropout=dropout,
        residual_scale_init=residual_scale_init,
        append_validity_indicator=indicator,
    )


def _features_and_mask() -> tuple[Tensor, Tensor]:
    """Return [B=2,C=3,T=5,D=4] data with partial and full missingness."""
    features = torch.arange(120, dtype=torch.float32).reshape(2, 3, 5, 4) / 10
    mask = torch.tensor(
        [
            [
                [True, True, False, True, True],
                [True, False, True, True, False],
                [False, False, False, False, False],
            ],
            [
                [False, False, False, False, False],
                [False, False, False, False, False],
                [False, False, False, False, False],
            ],
        ]
    )
    return features, mask


def _assert_finite_nonzero(tensor: Tensor | None) -> None:
    """Require an existing finite gradient with at least one nonzero value."""
    assert tensor is not None
    assert bool(torch.isfinite(tensor).all())
    assert bool(tensor.abs().sum() > 0)


def _assert_zero_or_none(tensor: Tensor | None) -> None:
    """Require a missing gradient or an exactly zero finite gradient."""
    if tensor is None:
        return
    assert bool(torch.isfinite(tensor).all())
    assert torch.equal(tensor, torch.zeros_like(tensor))


def test_constructor_registers_independent_channels_scales_and_defaults() -> None:
    """Create eager independent channel and scale parameters in configured order."""
    module = MultiScalePhysioConv(_specs(), 4)

    assert module.channel_specs == _specs()
    assert module.channel_names == (
        "cardiac_waveform",
        "beat_rate",
        "beat_interval",
    )
    assert module.branch_dim == 2
    assert module.scales == ((3, 1), (5, 1), (3, 3))
    assert isinstance(module.channel_blocks, nn.ModuleList)
    assert len(module.channel_blocks) == 3
    assert len({id(block) for block in module.channel_blocks}) == 3
    assert module.residual_scale.shape == ()
    assert float(module.residual_scale.detach()) == pytest.approx(0.1)
    state_names = tuple(module.state_dict())
    for channel_index, block in enumerate(module.channel_blocks):
        assert len(block.scale_branches) == 3
        assert len({id(branch) for branch in block.scale_branches}) == 3
        assert any(
            name.startswith(f"channel_blocks.{channel_index}.")
            for name in state_names
        )
        for scale_index, ((kernel, dilation), branch) in enumerate(
            zip(module.scales, block.scale_branches, strict=True)
        ):
            convolution = branch.convolution
            assert convolution.kernel_size == (kernel,)
            assert convolution.dilation == (dilation,)
            assert convolution.stride == (1,)
            assert convolution.padding == (dilation * (kernel - 1) // 2,)
            assert convolution.in_channels == 5
            assert convolution.out_channels == 2
            assert any(
                name.startswith(
                    f"channel_blocks.{channel_index}."
                    f"scale_branches.{scale_index}."
                )
                for name in state_names
            )
    assert not any(isinstance(layer, nn.LazyLinear) for layer in module.modules())
    assert not any(
        isinstance(layer, nn.modules.batchnorm._BatchNorm)
        for layer in module.modules()
    )


def test_single_channel_branch_dim_one_avoids_scalar_layer_norm() -> None:
    """Preserve a nontrivial scalar branch and fusion instead of normalizing to zero."""
    module = _module(
        channels=1,
        channel_dim=1,
        branch_dim=1,
        scales=((3, 1),),
        indicator=False,
    )
    block = module.channel_blocks[0]
    assert isinstance(block.scale_branches[0].normalization, nn.Identity)
    assert isinstance(block.fusion[0], nn.Identity)

    values = torch.tensor([[[[1.0], [2.0], [3.0]]]])
    mask = torch.ones((1, 1, 3), dtype=torch.bool)
    output = module(values, mask, channel_names=module.channel_names)
    assert output.channel_features.shape == values.shape
    assert bool(torch.isfinite(output.channel_features).all())


@pytest.mark.parametrize(
    ("argument", "value", "exception", "message"),
    [
        ("channel_specs", (), ValueError, "at least one"),
        ("channel_specs", "bad", TypeError, "non-string"),
        ("channel_specs", (object(),), TypeError, "PhysioChannelSpec"),
        ("channel_dim", 0, ValueError, "channel_dim"),
        ("channel_dim", True, TypeError, "channel_dim"),
        ("branch_dim", 0, ValueError, "branch_dim"),
        ("branch_dim", 1.5, TypeError, "branch_dim"),
        ("scales", (), ValueError, "at least one"),
        ("scales", "3,1", TypeError, "non-string"),
        ("scales", ((3,),), TypeError, "exactly two"),
        ("scales", ([3, 1],), TypeError, "tuple"),
        ("scales", ((3.0, 1),), TypeError, "integer"),
        ("scales", ((0, 1),), ValueError, "kernel_size"),
        ("scales", ((4, 1),), ValueError, "odd"),
        ("scales", ((3, 0),), ValueError, "dilation"),
        ("scales", ((3, 1), (3, 1)), ValueError, "duplicates"),
        ("dropout", -0.1, ValueError, "dropout"),
        ("dropout", 1.1, ValueError, "dropout"),
        ("dropout", float("nan"), ValueError, "dropout"),
        ("dropout", True, TypeError, "dropout"),
        ("residual_scale_init", -0.1, ValueError, "residual_scale_init"),
        ("residual_scale_init", float("inf"), ValueError, "residual_scale_init"),
        ("residual_scale_init", True, TypeError, "residual_scale_init"),
        ("append_validity_indicator", 1, TypeError, "boolean"),
    ],
)
def test_constructor_rejects_invalid_configuration(
    argument: str,
    value: object,
    exception: type[Exception],
    message: str,
) -> None:
    """Reject invalid dimensions, scales, probabilities, and configuration flags."""
    arguments: dict[str, Any] = {
        "channel_specs": _specs(),
        "channel_dim": 4,
    }
    arguments[argument] = value
    with pytest.raises(exception, match=message):
        MultiScalePhysioConv(**arguments)


def test_constructor_rejects_duplicate_channel_names_without_sorting() -> None:
    """Reject ambiguous names while preserving caller order."""
    duplicate = (
        PhysioChannelSpec("same", PhysioSignalKind.BVP, 64.0, "a.u."),
        PhysioChannelSpec("same", PhysioSignalKind.EDA, 4.0, "uS"),
    )
    with pytest.raises(ValueError, match="unique"):
        MultiScalePhysioConv(duplicate, 4)


def test_forward_output_contract_mask_derivations_and_frozen_dataclass() -> None:
    """Return same-length ordered features and mask-derived validity fields."""
    module = _module().eval()
    features, mask = _features_and_mask()
    output = module(features, mask, channel_names=module.channel_names)

    assert isinstance(output, MultiScalePhysioConvOutput)
    assert output.channel_features.shape == (2, 3, 5, 4)
    assert output.channel_features.dtype == features.dtype
    assert output.channel_features.device == features.device
    assert output.channel_time_mask.dtype == torch.bool
    assert torch.equal(output.channel_time_mask, mask)
    assert output.channel_time_mask.data_ptr() != mask.data_ptr()
    assert torch.equal(
        output.channel_available_mask,
        torch.tensor([[True, True, False], [False, False, False]]),
    )
    assert torch.equal(output.sample_valid, torch.tensor([True, False]))
    assert output.channel_names == module.channel_names
    assert bool(torch.isfinite(output.channel_features).all())
    assert torch.equal(
        output.channel_features[~mask],
        torch.zeros_like(output.channel_features[~mask]),
    )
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
            torch.ones((2, 3, 5, 4), dtype=torch.int64),
            torch.ones((2, 3, 5), dtype=torch.bool),
            TypeError,
            "floating",
        ),
        (
            torch.ones((2, 2, 5, 4)),
            torch.ones((2, 2, 5), dtype=torch.bool),
            ValueError,
            "channel size",
        ),
        (
            torch.ones((2, 3, 5, 3)),
            torch.ones((2, 3, 5), dtype=torch.bool),
            ValueError,
            "hidden size",
        ),
        (
            torch.ones((2, 3, 5, 4)),
            torch.ones((2, 3, 5)),
            TypeError,
            "torch.bool",
        ),
        (
            torch.ones((2, 3, 5, 4)),
            torch.ones((2, 3, 1), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones((0, 3, 5, 4)),
            torch.ones((0, 3, 5), dtype=torch.bool),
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
    """Reject invalid feature and mask rank, shape, and dtype without broadcasting."""
    with pytest.raises(exception, match=message):
        _module()(features, mask, channel_names=_spec_names())


def _spec_names() -> tuple[str, ...]:
    """Return the default ordered names."""
    return tuple(spec.name for spec in _specs())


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
def test_forward_rejects_invalid_channel_name_contract(
    names: Any,
    exception: type[Exception],
    message: str,
) -> None:
    """Require explicit names to match configured semantics and order."""
    features = torch.ones((1, 3, 2, 4))
    mask = torch.ones((1, 3, 2), dtype=torch.bool)
    with pytest.raises(exception, match=message):
        _module()(features, mask, channel_names=names)


def test_forward_rejects_dtype_and_device_incompatibility() -> None:
    """Require input, mask, and every module parameter to share dtype/device."""
    module = _module()
    float64_features = torch.ones((1, 3, 2, 4), dtype=torch.float64)
    mask = torch.ones((1, 3, 2), dtype=torch.bool)
    with pytest.raises(ValueError, match="share dtype"):
        module(float64_features, mask, channel_names=module.channel_names)

    meta_mask = torch.ones((1, 3, 2), dtype=torch.bool, device="meta")
    with pytest.raises(ValueError, match="share a device"):
        module(
            torch.ones((1, 3, 2, 4)),
            meta_mask,
            channel_names=module.channel_names,
        )


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_valid_nonfinite_features_are_rejected(bad_value: float) -> None:
    """Reject NaN/Inf wherever the project mask says the feature is valid."""
    module = _module()
    features = torch.ones((1, 3, 2, 4))
    mask = torch.ones((1, 3, 2), dtype=torch.bool)
    features[0, 1, 1, 2] = bad_value
    with pytest.raises(ValueError, match="valid positions"):
        module(features, mask, channel_names=module.channel_names)


def test_padding_nan_inf_are_sanitized_and_inputs_remain_unchanged() -> None:
    """Ignore arbitrary invalid placeholders without mutating features or mask."""
    module = _module().eval()
    features, mask = _features_and_mask()
    features[~mask] = float("nan")
    features[1, 2, 4] = float("inf")
    features_before = features.clone()
    mask_before = mask.clone()
    output = module(features, mask, channel_names=module.channel_names)

    assert torch.allclose(features, features_before, equal_nan=True)
    assert torch.equal(mask, mask_before)
    assert bool(torch.isfinite(output.channel_features).all())
    assert torch.equal(
        output.channel_features[~mask],
        torch.zeros_like(output.channel_features[~mask]),
    )


@pytest.mark.parametrize("indicator", [False, True])
def test_conv_input_layout_and_validity_indicator(indicator: bool) -> None:
    """Capture Conv1D input and prove [B,D(+1),T] ordering and mask encoding."""
    module = _module(
        channels=2,
        channel_dim=2,
        branch_dim=2,
        scales=((3, 1),),
        indicator=indicator,
    ).eval()
    features = torch.tensor(
        [
            [
                [[1.0, 10.0], [2.0, 20.0], [99.0, 99.0]],
                [[3.0, 30.0], [4.0, 40.0], [5.0, 50.0]],
            ]
        ]
    )
    mask = torch.tensor([[[True, True, False], [True, False, True]]])
    captured: list[Tensor] = []

    def capture(_module: nn.Module, arguments: tuple[Tensor, ...]) -> None:
        captured.append(arguments[0].detach().clone())

    handles = [
        block.scale_branches[0].convolution.register_forward_pre_hook(capture)
        for block in module.channel_blocks
    ]
    try:
        output = module(features, mask, channel_names=module.channel_names)
    finally:
        for handle in handles:
            handle.remove()

    assert len(captured) == 2
    expected_safe = torch.where(
        mask.unsqueeze(-1),
        features,
        torch.zeros_like(features),
    )
    for channel_index in range(2):
        expected_features = expected_safe[:, channel_index].transpose(1, 2)
        expected_channels = 3 if indicator else 2
        assert captured[channel_index].shape == (1, expected_channels, 3)
        assert torch.equal(captured[channel_index][:, :2], expected_features)
        if indicator:
            assert torch.equal(
                captured[channel_index][:, 2],
                mask[:, channel_index].to(dtype=features.dtype),
            )
    assert output.channel_time_mask.dtype == torch.bool
    assert torch.equal(output.channel_time_mask, mask)


def test_single_scale_matches_independent_conv_and_residual_formula() -> None:
    """Verify branch, feature concat/fusion, and safe-input residual independently."""
    module = _module(
        channels=1,
        channel_dim=1,
        branch_dim=1,
        scales=((3, 1),),
        residual_scale_init=0.4,
        indicator=False,
    ).eval()
    block = module.channel_blocks[0]
    convolution = block.scale_branches[0].convolution
    fusion = block.fusion[1]
    assert isinstance(fusion, nn.Linear)
    with torch.no_grad():
        convolution.weight.copy_(torch.tensor([[[1.0, -0.5, 2.0]]]))
        convolution.bias.fill_(0.25)
        fusion.weight.fill_(1.5)
        fusion.bias.fill_(-0.2)

    features = torch.tensor([[[[1.0], [2.0], [3.0], [4.0]]]])
    mask = torch.tensor([[[True, True, False, True]]])
    output = module(features, mask, channel_names=module.channel_names)

    safe = torch.where(mask.unsqueeze(-1), features, torch.zeros_like(features))
    conv_input = safe[:, 0].transpose(1, 2)
    branch_reference = F.conv1d(
        conv_input,
        convolution.weight,
        convolution.bias,
        stride=1,
        padding=1,
        dilation=1,
    )
    branch_reference = F.gelu(branch_reference.transpose(1, 2))
    branch_reference = torch.where(
        mask[:, 0].unsqueeze(-1),
        branch_reference,
        torch.zeros_like(branch_reference),
    )
    fused_reference = F.gelu(F.linear(branch_reference, fusion.weight, fusion.bias))
    fused_reference = torch.where(
        mask[:, 0].unsqueeze(-1),
        fused_reference,
        torch.zeros_like(fused_reference),
    )
    expected = safe[:, 0] + 0.4 * fused_reference
    expected = torch.where(
        mask[:, 0].unsqueeze(-1),
        expected,
        torch.zeros_like(expected),
    )
    assert torch.allclose(output.channel_features[:, 0], expected)


def test_scale_outputs_concatenate_only_along_feature_dimension() -> None:
    """Feed the fusion Linear [B,T,S*branch_dim] without changing B or T."""
    module = _module(
        channels=1,
        channel_dim=3,
        branch_dim=2,
        scales=((3, 1), (5, 1)),
        indicator=False,
    ).eval()
    captured: list[Tensor] = []
    fusion_linear = module.channel_blocks[0].fusion[1]
    assert isinstance(fusion_linear, nn.Linear)

    def capture(_module: nn.Module, arguments: tuple[Tensor, ...]) -> None:
        captured.append(arguments[0].detach().clone())

    handle = fusion_linear.register_forward_pre_hook(capture)
    try:
        module(
            torch.randn(2, 1, 7, 3),
            torch.ones((2, 1, 7), dtype=torch.bool),
            channel_names=module.channel_names,
        )
    finally:
        handle.remove()
    assert captured[0].shape == (2, 7, 4)


def test_changing_one_channel_affects_only_its_own_block_output() -> None:
    """Keep channels independent even when one channel's receptive field changes."""
    module = _module(channels=2, scales=((3, 1),), indicator=True).eval()
    baseline = torch.randn(1, 2, 7, 4)
    changed = baseline.clone()
    changed[0, 0, 3] += 10.0
    mask = torch.ones((1, 2, 7), dtype=torch.bool)
    first = module(baseline, mask, channel_names=module.channel_names)
    second = module(changed, mask, channel_names=module.channel_names)

    assert not torch.equal(
        first.channel_features[:, 0],
        second.channel_features[:, 0],
    )
    assert torch.equal(
        first.channel_features[:, 1],
        second.channel_features[:, 1],
    )


def test_temporal_receptive_field_changes_neighbors_without_mask_expansion() -> None:
    """Let a center value influence neighboring outputs while preserving center masks."""
    module = _module(
        channels=1,
        channel_dim=1,
        branch_dim=1,
        scales=((3, 1),),
        residual_scale_init=1.0,
        indicator=False,
    ).eval()
    block = module.channel_blocks[0]
    convolution = block.scale_branches[0].convolution
    fusion = block.fusion[1]
    assert isinstance(fusion, nn.Linear)
    with torch.no_grad():
        convolution.weight.fill_(1.0)
        convolution.bias.zero_()
        fusion.weight.fill_(1.0)
        fusion.bias.zero_()
    baseline = torch.zeros((1, 1, 5, 1))
    changed = baseline.clone()
    changed[0, 0, 2, 0] = 2.0
    mask = torch.tensor([[[True, True, True, False, True]]])

    first = module(baseline, mask, channel_names=module.channel_names)
    second = module(changed, mask, channel_names=module.channel_names)
    difference = (
        second.channel_features[0, 0, :, 0]
        - first.channel_features[0, 0, :, 0]
    )
    assert bool(difference[1].abs() > 0)
    assert bool(difference[2].abs() > 0)
    assert difference[3] == 0
    assert torch.equal(second.channel_time_mask, mask)


def test_valid_zero_and_missing_zero_have_distinct_indicator() -> None:
    """Expose validity to convolution while keeping public masks boolean and unchanged."""
    module = _module(
        channels=1,
        channel_dim=1,
        branch_dim=1,
        scales=((3, 1),),
        indicator=True,
    ).eval()
    captured: list[Tensor] = []
    convolution = module.channel_blocks[0].scale_branches[0].convolution

    def capture(_module: nn.Module, arguments: tuple[Tensor, ...]) -> None:
        captured.append(arguments[0].detach().clone())

    handle = convolution.register_forward_pre_hook(capture)
    try:
        output = module(
            torch.zeros((1, 1, 2, 1)),
            torch.tensor([[[True, False]]]),
            channel_names=module.channel_names,
        )
    finally:
        handle.remove()
    assert torch.equal(captured[0][0, 0], torch.tensor([0.0, 0.0]))
    assert torch.equal(captured[0][0, 1], torch.tensor([1.0, 0.0]))
    assert torch.equal(output.channel_time_mask, torch.tensor([[[True, False]]]))
    assert output.channel_time_mask.dtype == torch.bool


def test_partial_full_channel_and_full_sample_missingness_are_safe() -> None:
    """Prevent convolution, normalization, fusion, and residual bias leakage."""
    module = _module().eval()
    with torch.no_grad():
        for parameter_name, parameter in module.named_parameters():
            if parameter_name.endswith("bias"):
                parameter.fill_(7.0)
    features, mask = _features_and_mask()
    features[~mask] = float("nan")
    output = module(features, mask, channel_names=module.channel_names)

    assert torch.equal(
        output.channel_features[0, 2],
        torch.zeros_like(output.channel_features[0, 2]),
    )
    assert torch.equal(
        output.channel_features[1],
        torch.zeros_like(output.channel_features[1]),
    )
    assert torch.equal(
        output.channel_available_mask,
        torch.tensor([[True, True, False], [False, False, False]]),
    )
    assert torch.equal(output.sample_valid, torch.tensor([True, False]))
    assert bool(torch.isfinite(output.channel_features).all())


def test_mask_is_center_preserving_for_valid_zeros_and_missing_neighbors() -> None:
    """Neither expand nor erode the caller's center-time validity."""
    module = _module(channels=1).train()
    features = torch.zeros((1, 1, 6, 4))
    mask = torch.tensor([[[True, False, True, False, False, True]]])
    output = module(features, mask, channel_names=module.channel_names)

    assert torch.equal(output.channel_time_mask, mask)
    assert torch.equal(output.channel_available_mask, torch.tensor([[True]]))
    assert torch.equal(output.sample_valid, torch.tensor([True]))
    assert torch.equal(
        output.channel_features[~mask],
        torch.zeros_like(output.channel_features[~mask]),
    )


def test_gradients_reach_every_valid_channel_scale_fusion_and_input() -> None:
    """Require finite nonzero gradients on every active convolutional path."""
    module = _module(
        channels=2,
        channel_dim=4,
        branch_dim=3,
        scales=((3, 1), (5, 1), (3, 3)),
        residual_scale_init=0.3,
    ).train()
    features = torch.randn(2, 2, 8, 4, requires_grad=True)
    mask = torch.ones((2, 2, 8), dtype=torch.bool)
    weights = torch.linspace(0.3, 2.0, steps=128).reshape(2, 2, 8, 4)
    output = module(features, mask, channel_names=module.channel_names)
    loss = (output.channel_features.square() * weights).sum()
    loss.backward()

    for block in module.channel_blocks:
        for branch in block.scale_branches:
            _assert_finite_nonzero(branch.convolution.weight.grad)
        fusion_linear = block.fusion[1]
        assert isinstance(fusion_linear, nn.Linear)
        _assert_finite_nonzero(fusion_linear.weight.grad)
    _assert_finite_nonzero(module.residual_scale.grad)
    assert features.grad is not None
    assert bool(torch.isfinite(features.grad).all())
    assert bool(features.grad.abs().sum() > 0)


def test_missing_input_positions_and_entire_missing_channel_have_zero_gradients() -> None:
    """Block task gradients to invalid values and a fully missing channel block."""
    module = _module(
        channels=2,
        channel_dim=3,
        branch_dim=2,
        scales=((3, 1), (5, 1)),
        residual_scale_init=0.4,
    ).train()
    features = torch.randn(1, 2, 6, 3, requires_grad=True)
    mask = torch.tensor(
        [
            [
                [True, False, True, True, False, True],
                [False, False, False, False, False, False],
            ]
        ]
    )
    output = module(features, mask, channel_names=module.channel_names)
    output.channel_features.square().sum().backward()

    assert features.grad is not None
    assert bool(features.grad[mask].abs().sum() > 0)
    assert torch.equal(
        features.grad[~mask],
        torch.zeros_like(features.grad[~mask]),
    )
    for parameter in module.channel_blocks[1].parameters():
        _assert_zero_or_none(parameter.grad)
    for branch in module.channel_blocks[0].scale_branches:
        _assert_finite_nonzero(branch.convolution.weight.grad)


def test_fully_missing_batch_backward_is_finite_and_zero() -> None:
    """Keep all parameters and inputs finite when no channel-time point is valid."""
    module = _module(channels=2).train()
    features = torch.full(
        (2, 2, 5, 4),
        float("nan"),
        requires_grad=True,
    )
    mask = torch.zeros((2, 2, 5), dtype=torch.bool)
    output = module(features, mask, channel_names=module.channel_names)
    output.channel_features.sum().backward()

    assert torch.equal(
        output.channel_features,
        torch.zeros_like(output.channel_features),
    )
    assert not bool(output.sample_valid.any())
    assert features.grad is not None
    assert bool(torch.isfinite(features.grad).all())
    assert torch.equal(features.grad, torch.zeros_like(features.grad))
    for parameter in module.parameters():
        _assert_zero_or_none(parameter.grad)


def test_train_dropout_changes_features_but_never_masks_and_eval_is_stable() -> None:
    """Apply stochastic dropout only to learned paths, never validity metadata."""
    module = _module(channels=2, dropout=0.6)
    features = torch.randn(2, 2, 9, 4)
    mask = torch.tensor(
        [
            [[True] * 9, [True, False, True, False, True, False, True, False, True]],
            [[True] * 9, [True] * 9],
        ]
    )
    module.train()
    train_outputs = [
        module(features, mask, channel_names=module.channel_names)
        for _ in range(4)
    ]
    assert any(
        not torch.equal(
            train_outputs[0].channel_features,
            candidate.channel_features,
        )
        for candidate in train_outputs[1:]
    )
    assert all(torch.equal(candidate.channel_time_mask, mask) for candidate in train_outputs)

    module.eval()
    first = module(features, mask, channel_names=module.channel_names)
    second = module(features, mask, channel_names=module.channel_names)
    assert torch.equal(first.channel_features, second.channel_features)
    assert torch.equal(first.channel_time_mask, second.channel_time_mask)


@pytest.mark.parametrize("indicator", [False, True])
def test_state_dict_round_trip_preserves_eval_output(indicator: bool) -> None:
    """Round-trip all registered branches for each validity configuration."""
    source = _module(dropout=0.2, indicator=indicator).eval()
    target = _module(dropout=0.2, indicator=indicator).eval()
    target.load_state_dict(source.state_dict())
    features, mask = _features_and_mask()
    expected = source(features, mask, channel_names=source.channel_names)
    actual = target(features, mask, channel_names=target.channel_names)

    assert torch.equal(expected.channel_features, actual.channel_features)
    assert torch.equal(expected.channel_time_mask, actual.channel_time_mask)
    assert target.channel_specs == _specs()


def test_strict_loading_rejects_indicator_and_channel_semantic_mismatch() -> None:
    """Reject shape-compatible states tied to different architecture or semantics."""
    with_indicator = _module(indicator=True)
    without_indicator = _module(indicator=False)
    with pytest.raises(RuntimeError, match="configuration|size mismatch"):
        without_indicator.load_state_dict(with_indicator.state_dict())

    reordered = MultiScalePhysioConv(
        tuple(reversed(_specs())),
        4,
        branch_dim=2,
        dropout=0.0,
    )
    original_names = reordered.channel_names
    with pytest.raises(RuntimeError, match="configuration"):
        reordered.load_state_dict(with_indicator.state_dict())
    assert reordered.channel_names == original_names

    changed_semantics = (
        PhysioChannelSpec(
            "cardiac_waveform",
            PhysioSignalKind.HEART_RATE,
            128.0,
            "mV",
        ),
        *_specs()[1:],
    )
    semantic_mismatch = MultiScalePhysioConv(
        changed_semantics,
        4,
        branch_dim=2,
        dropout=0.0,
    )
    with pytest.raises(RuntimeError, match="configuration"):
        semantic_mismatch.load_state_dict(with_indicator.state_dict())
    assert semantic_mismatch.channel_specs == changed_semantics


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_core_path_supports_float32_and_float64(dtype: torch.dtype) -> None:
    """Preserve an explicitly shared floating dtype through forward/backward."""
    module = _module(channels=2).to(dtype=dtype)
    features = torch.randn(2, 2, 6, 4, dtype=dtype, requires_grad=True)
    mask = torch.ones((2, 2, 6), dtype=torch.bool)
    output = module(features, mask, channel_names=module.channel_names)
    output.channel_features.square().sum().backward()

    assert output.channel_features.dtype == dtype
    assert features.grad is not None
    assert bool(torch.isfinite(features.grad).all())
    assert bool(features.grad.abs().sum() > 0)


def test_forward_creates_no_dynamic_modules_or_parameters() -> None:
    """Keep architecture and state registration fixed at construction."""
    module = _module()
    state_before = tuple(module.state_dict())
    module(
        torch.randn(1, 3, 4, 4),
        torch.ones((1, 3, 4), dtype=torch.bool),
        channel_names=module.channel_names,
    )
    assert tuple(module.state_dict()) == state_before


def test_public_exports_and_stage_scope_exclude_later_physio_logic() -> None:
    """Expose only stable APIs and keep stage 9B free of later functionality."""
    import emotion_model.physiology as physiology

    assert physiology.MultiScalePhysioConv is MultiScalePhysioConv
    assert physiology.MultiScalePhysioConvOutput is MultiScalePhysioConvOutput
    source = inspect.getsource(multiscale_module).lower()
    forbidden = (
        "physiochannelfusion",
        "channelattention",
        "physioresidualconvblock",
        "physiotemporalencoder",
        "physioreliabilityestimator",
        "physiologicalemotionbranch",
        "dataset",
        "dataloader",
        "batchnorm",
        "k-emocon",
        "clean_speech",
        "reconstruct_waveform",
        "denoise_output",
        "noise_subtraction",
        "speech_enhancement",
    )
    assert not any(term in source for term in forbidden)
    assert not any(isinstance(layer, (nn.GRU, nn.LSTM)) for layer in _module().modules())
