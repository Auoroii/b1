"""CPU tests for mask-safe physiology residual temporal convolutions."""

import inspect
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

import emotion_model.physiology.residual_conv as residual_module
from emotion_model.physiology import (
    PhysioResidualConvBlock,
    PhysioResidualConvOutput,
)


def _module(
    *,
    input_dim: int = 4,
    hidden_dim: int | None = 3,
    kernel_size: int = 3,
    dilations: tuple[int, ...] = (1, 2, 4),
    dropout: float = 0.0,
    residual_scale_init: float = 0.1,
    indicator: bool = True,
) -> PhysioResidualConvBlock:
    """Construct a compact deterministic residual convolution stack."""
    torch.manual_seed(931)
    return PhysioResidualConvBlock(
        input_dim,
        hidden_dim=hidden_dim,
        kernel_size=kernel_size,
        dilations=dilations,
        dropout=dropout,
        residual_scale_init=residual_scale_init,
        append_validity_indicator=indicator,
    )


def _sequence_and_mask() -> tuple[Tensor, Tensor]:
    """Return [B=2,T=7,F=4] values with gaps and one fully missing sample."""
    sequence = torch.arange(56, dtype=torch.float32).reshape(2, 7, 4) / 10
    mask = torch.tensor(
        [
            [True, True, False, False, True, False, True],
            [False, False, False, False, False, False, False],
        ]
    )
    return sequence, mask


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


def test_constructor_registers_serial_dilation_layers_and_scales() -> None:
    """Create eager independent layers in exact dilation order."""
    module = PhysioResidualConvBlock(4)

    assert module.input_dim == 4
    assert module.hidden_dim == 4
    assert module.kernel_size == 3
    assert module.dilations == (1, 2, 4)
    assert module.residual_scale_init == pytest.approx(0.1)
    assert isinstance(module.layers, nn.ModuleList)
    assert len(module.layers) == 3
    assert len({id(layer) for layer in module.layers}) == 3
    assert module.residual_scales.shape == (3,)
    assert torch.allclose(module.residual_scales.detach(), torch.full((3,), 0.1))
    for layer, dilation in zip(module.layers, module.dilations, strict=True):
        convolution = layer.convolution
        assert convolution.in_channels == 5
        assert convolution.out_channels == 4
        assert convolution.kernel_size == (3,)
        assert convolution.dilation == (dilation,)
        assert convolution.stride == (1,)
        assert convolution.padding == (dilation,)
    assert not any(isinstance(layer, nn.LazyLinear) for layer in module.modules())
    assert not any(
        isinstance(layer, nn.modules.batchnorm._BatchNorm)
        for layer in module.modules()
    )


def test_scalar_input_and_hidden_dimensions_avoid_layer_norm_one() -> None:
    """Preserve scalar information in both pre-norm and hidden-norm positions."""
    module = _module(
        input_dim=1,
        hidden_dim=1,
        dilations=(1,),
        indicator=False,
    )
    layer = module.layers[0]
    assert isinstance(layer.pre_normalization, nn.Identity)
    assert isinstance(layer.hidden_normalization, nn.Identity)
    output = module(
        torch.tensor([[[1.0], [2.0], [3.0]]]),
        torch.ones((1, 3), dtype=torch.bool),
    )
    assert output.physio_sequence.shape == (1, 3, 1)
    assert bool(torch.isfinite(output.physio_sequence).all())


@pytest.mark.parametrize(
    ("argument", "value", "exception", "message"),
    [
        ("input_dim", 0, ValueError, "input_dim"),
        ("input_dim", True, TypeError, "input_dim"),
        ("hidden_dim", 0, ValueError, "hidden_dim"),
        ("hidden_dim", 1.5, TypeError, "hidden_dim"),
        ("kernel_size", 0, ValueError, "kernel_size"),
        ("kernel_size", 4, ValueError, "odd"),
        ("kernel_size", True, TypeError, "kernel_size"),
        ("dilations", (), ValueError, "at least one"),
        ("dilations", "1,2", TypeError, "non-string"),
        ("dilations", (1.5,), TypeError, "integer"),
        ("dilations", (0,), ValueError, "dilations"),
        ("dilations", (1, 1), ValueError, "duplicates"),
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
    """Reject invalid dimensions, kernels, dilations, and numeric settings."""
    arguments: dict[str, Any] = {"input_dim": 4}
    arguments[argument] = value
    with pytest.raises(exception, match=message):
        PhysioResidualConvBlock(**arguments)


def test_forward_output_contract_mask_and_frozen_dataclass() -> None:
    """Return same-shape finite output with unchanged validity semantics."""
    module = _module().eval()
    sequence, mask = _sequence_and_mask()
    output = module(sequence, mask)

    assert isinstance(output, PhysioResidualConvOutput)
    assert output.physio_sequence.shape == (2, 7, 4)
    assert output.physio_sequence.dtype == sequence.dtype
    assert output.physio_sequence.device == sequence.device
    assert output.physio_time_mask.dtype == torch.bool
    assert torch.equal(output.physio_time_mask, mask)
    assert output.physio_time_mask.data_ptr() != mask.data_ptr()
    assert torch.equal(output.sample_valid, torch.tensor([True, False]))
    assert torch.equal(
        output.physio_sequence[~mask],
        torch.zeros_like(output.physio_sequence[~mask]),
    )
    assert bool(torch.isfinite(output.physio_sequence).all())
    with pytest.raises(FrozenInstanceError):
        output.sample_valid = torch.ones(2, dtype=torch.bool)  # type: ignore[misc]


@pytest.mark.parametrize(
    ("sequence", "mask", "exception", "message"),
    [
        (
            torch.ones((2, 4)),
            torch.ones((2, 4), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones((2, 4, 4), dtype=torch.int64),
            torch.ones((2, 4), dtype=torch.bool),
            TypeError,
            "floating",
        ),
        (
            torch.ones((2, 4, 3)),
            torch.ones((2, 4), dtype=torch.bool),
            ValueError,
            "hidden size",
        ),
        (
            torch.ones((2, 4, 4)),
            torch.ones((2, 4)),
            TypeError,
            "torch.bool",
        ),
        (
            torch.ones((2, 4, 4)),
            torch.ones((2, 1), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones((0, 4, 4)),
            torch.ones((0, 4), dtype=torch.bool),
            ValueError,
            "batch size",
        ),
        (
            torch.ones((2, 0, 4)),
            torch.ones((2, 0), dtype=torch.bool),
            ValueError,
            "time size",
        ),
    ],
)
def test_forward_rejects_invalid_tensor_contracts(
    sequence: Tensor,
    mask: Tensor,
    exception: type[Exception],
    message: str,
) -> None:
    """Reject wrong rank, shape, dtype, and empty axes without broadcasting."""
    with pytest.raises(exception, match=message):
        _module()(sequence, mask)


def test_forward_rejects_dtype_and_device_incompatibility() -> None:
    """Require sequence, mask, and all parameters to share dtype/device."""
    module = _module()
    with pytest.raises(ValueError, match="share dtype"):
        module(
            torch.ones((1, 3, 4), dtype=torch.float64),
            torch.ones((1, 3), dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="share a device"):
        module(
            torch.ones((1, 3, 4)),
            torch.ones((1, 3), dtype=torch.bool, device="meta"),
        )


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_valid_nonfinite_sequence_is_rejected(bad_value: float) -> None:
    """Reject NaN/Inf at every position declared valid."""
    module = _module()
    sequence = torch.ones((1, 4, 4))
    mask = torch.ones((1, 4), dtype=torch.bool)
    sequence[0, 2, 1] = bad_value
    with pytest.raises(ValueError, match="valid positions"):
        module(sequence, mask)


def test_padding_nan_inf_are_safe_and_inputs_are_not_modified() -> None:
    """Replace invalid placeholders before normalization and convolution."""
    module = _module().eval()
    sequence, mask = _sequence_and_mask()
    sequence[~mask] = float("nan")
    sequence[1, 6] = float("inf")
    sequence_before = sequence.clone()
    mask_before = mask.clone()
    output = module(sequence, mask)

    assert torch.allclose(sequence, sequence_before, equal_nan=True)
    assert torch.equal(mask, mask_before)
    assert bool(torch.isfinite(output.physio_sequence).all())
    assert torch.equal(
        output.physio_sequence[~mask],
        torch.zeros_like(output.physio_sequence[~mask]),
    )


@pytest.mark.parametrize("indicator", [False, True])
def test_conv_input_layout_and_original_validity_indicator(indicator: bool) -> None:
    """Capture every [B,F(+1),T] input and the unchanged original indicator."""
    module = _module(
        input_dim=2,
        hidden_dim=2,
        dilations=(1, 2),
        indicator=indicator,
    ).eval()
    sequence = torch.tensor(
        [[[1.0, 10.0], [0.0, 0.0], [3.0, 30.0], [4.0, 40.0]]]
    )
    mask = torch.tensor([[True, False, True, True]])
    captured: list[Tensor] = []

    def capture(_module: nn.Module, arguments: tuple[Tensor, ...]) -> None:
        captured.append(arguments[0].detach().clone())

    handles = [
        layer.convolution.register_forward_pre_hook(capture)
        for layer in module.layers
    ]
    try:
        output = module(sequence, mask)
    finally:
        for handle in handles:
            handle.remove()

    assert len(captured) == 2
    for convolution_input in captured:
        assert convolution_input.shape == (1, 3 if indicator else 2, 4)
        feature_channels = convolution_input[:, :2].transpose(1, 2)
        assert torch.equal(
            feature_channels[~mask],
            torch.zeros_like(feature_channels[~mask]),
        )
        if indicator:
            assert torch.equal(
                convolution_input[:, -1],
                mask.to(dtype=sequence.dtype),
            )
    assert output.physio_time_mask.dtype == torch.bool
    assert torch.equal(output.physio_time_mask, mask)


def test_valid_zero_and_missing_zero_have_distinct_indicators() -> None:
    """Distinguish observed zero from missing zero fill at the Conv boundary."""
    module = _module(
        input_dim=1,
        hidden_dim=1,
        dilations=(1,),
        indicator=True,
    ).eval()
    captured: list[Tensor] = []

    def capture(_module: nn.Module, arguments: tuple[Tensor, ...]) -> None:
        captured.append(arguments[0].detach().clone())

    handle = module.layers[0].convolution.register_forward_pre_hook(capture)
    try:
        output = module(
            torch.zeros((1, 2, 1)),
            torch.tensor([[True, False]]),
        )
    finally:
        handle.remove()

    assert torch.equal(captured[0][0, 0], torch.tensor([0.0, 0.0]))
    assert torch.equal(captured[0][0, 1], torch.tensor([1.0, 0.0]))
    assert torch.equal(output.physio_time_mask, torch.tensor([[True, False]]))


def test_layers_execute_serially_in_dilation_order() -> None:
    """Feed each masked residual result into the next configured layer."""
    module = _module(
        input_dim=2,
        hidden_dim=2,
        dilations=(1, 3),
        residual_scale_init=0.4,
        indicator=False,
    ).eval()
    sequence = torch.randn(1, 5, 2)
    mask = torch.tensor([[True, True, False, True, True]])
    layer_inputs: list[Tensor] = []
    first_updates: list[Tensor] = []

    def capture_input(_module: nn.Module, arguments: tuple[Tensor, ...]) -> None:
        layer_inputs.append(arguments[0].detach().clone())

    def capture_update(
        _module: nn.Module,
        _arguments: tuple[Tensor, ...],
        output: Tensor,
    ) -> None:
        first_updates.append(output.detach().clone())

    handles = [
        layer.register_forward_pre_hook(capture_input)
        for layer in module.layers
    ]
    handles.append(module.layers[0].register_forward_hook(capture_update))
    try:
        module(sequence, mask)
    finally:
        for handle in handles:
            handle.remove()

    safe = torch.where(mask.unsqueeze(-1), sequence, torch.zeros_like(sequence))
    expected_second = torch.where(
        mask.unsqueeze(-1),
        safe + 0.4 * first_updates[0],
        torch.zeros_like(safe),
    )
    assert torch.equal(layer_inputs[0], safe)
    assert torch.allclose(layer_inputs[1], expected_second)
    assert module.layers[0].convolution.dilation == (1,)
    assert module.layers[1].convolution.dilation == (3,)


def test_single_layer_matches_independent_conv_projection_and_residual_formula() -> None:
    """Reproduce the complete controlled layer with F.conv1d."""
    module = _module(
        input_dim=1,
        hidden_dim=1,
        kernel_size=3,
        dilations=(1,),
        residual_scale_init=0.4,
        indicator=True,
    ).eval()
    layer = module.layers[0]
    with torch.no_grad():
        layer.convolution.weight.copy_(
            torch.tensor([[[1.0, -0.5, 2.0], [0.2, -0.1, 0.3]]])
        )
        layer.convolution.bias.fill_(0.25)
        layer.projection.weight.fill_(1.5)
        layer.projection.bias.fill_(-0.2)
    sequence = torch.tensor([[[1.0], [2.0], [99.0], [4.0]]])
    mask = torch.tensor([[True, True, False, True]])
    output = module(sequence, mask)

    safe = torch.where(mask.unsqueeze(-1), sequence, torch.zeros_like(sequence))
    convolution_input = torch.cat(
        (
            safe.transpose(1, 2),
            mask.to(dtype=safe.dtype).unsqueeze(1),
        ),
        dim=1,
    )
    conv_reference = F.conv1d(
        convolution_input,
        layer.convolution.weight,
        layer.convolution.bias,
        stride=1,
        padding=1,
        dilation=1,
    )
    hidden_reference = F.gelu(conv_reference.transpose(1, 2))
    update_reference = F.linear(
        hidden_reference,
        layer.projection.weight,
        layer.projection.bias,
    )
    update_reference = torch.where(
        mask.unsqueeze(-1),
        update_reference,
        torch.zeros_like(update_reference),
    )
    expected = torch.where(
        mask.unsqueeze(-1),
        safe + 0.4 * update_reference,
        torch.zeros_like(safe),
    )
    assert torch.allclose(output.physio_sequence, expected)


def test_single_layer_matches_full_normalized_formula() -> None:
    """Independently verify normalization, indicator, and residual ordering."""
    module = _module(
        input_dim=2,
        hidden_dim=2,
        kernel_size=3,
        dilations=(1,),
        residual_scale_init=0.3,
        indicator=True,
    ).eval()
    layer = module.layers[0]
    assert isinstance(layer.pre_normalization, nn.LayerNorm)
    assert isinstance(layer.hidden_normalization, nn.LayerNorm)
    with torch.no_grad():
        layer.pre_normalization.weight.copy_(torch.tensor([1.2, 0.7]))
        layer.pre_normalization.bias.copy_(torch.tensor([0.15, -0.25]))
        layer.convolution.weight.copy_(
            torch.tensor(
                [
                    [
                        [0.2, 0.5, -0.1],
                        [0.3, -0.4, 0.2],
                        [0.1, 0.2, 0.3],
                    ],
                    [
                        [-0.2, 0.1, 0.4],
                        [0.5, 0.2, -0.3],
                        [-0.1, 0.4, 0.2],
                    ],
                ]
            )
        )
        layer.convolution.bias.copy_(torch.tensor([0.05, -0.15]))
        layer.hidden_normalization.weight.copy_(torch.tensor([0.8, 1.1]))
        layer.hidden_normalization.bias.copy_(torch.tensor([-0.1, 0.2]))
        layer.projection.weight.copy_(
            torch.tensor([[0.6, -0.2], [0.3, 0.7]])
        )
        layer.projection.bias.copy_(torch.tensor([0.04, -0.06]))

    sequence = torch.tensor(
        [[[1.0, 3.0], [float("nan"), float("inf")], [2.0, -1.0], [0.5, 1.5]]]
    )
    mask = torch.tensor([[True, False, True, True]])
    output = module(sequence, mask)

    expanded_mask = mask.unsqueeze(-1)
    safe = torch.where(expanded_mask, sequence, torch.zeros_like(sequence))
    normalized = F.layer_norm(
        safe,
        (2,),
        layer.pre_normalization.weight,
        layer.pre_normalization.bias,
        layer.pre_normalization.eps,
    )
    normalized = torch.where(
        expanded_mask,
        normalized,
        torch.zeros_like(normalized),
    )
    convolution_input = torch.cat(
        (
            normalized.transpose(1, 2),
            mask.to(dtype=normalized.dtype).unsqueeze(1),
        ),
        dim=1,
    )
    convolved = F.conv1d(
        convolution_input,
        layer.convolution.weight,
        layer.convolution.bias,
        stride=1,
        padding=1,
        dilation=1,
    ).transpose(1, 2)
    activated = F.gelu(convolved)
    hidden = F.layer_norm(
        activated,
        (2,),
        layer.hidden_normalization.weight,
        layer.hidden_normalization.bias,
        layer.hidden_normalization.eps,
    )
    update = F.linear(
        hidden,
        layer.projection.weight,
        layer.projection.bias,
    )
    update = torch.where(expanded_mask, update, torch.zeros_like(update))
    expected = safe + module.residual_scales[0] * update
    expected = torch.where(expanded_mask, expected, torch.zeros_like(expected))

    assert torch.allclose(output.physio_sequence, expected)


def test_dilated_layer_uses_discrete_sampling_positions() -> None:
    """For dilation two, a center change reaches offsets 0 and ±2, not ±1."""
    module = _controlled_receptive_field_module((2,))
    baseline = torch.zeros((1, 9, 1))
    changed = baseline.clone()
    changed[0, 4, 0] = 1.0
    mask = torch.ones((1, 9), dtype=torch.bool)
    first = module(baseline, mask).physio_sequence
    second = module(changed, mask).physio_sequence
    difference = (second - first)[0, :, 0]

    assert bool(difference[2].abs() > 0)
    assert bool(difference[4].abs() > 0)
    assert bool(difference[6].abs() > 0)
    assert difference[3] == 0
    assert difference[5] == 0


def _controlled_receptive_field_module(
    dilations: tuple[int, ...],
) -> PhysioResidualConvBlock:
    """Return a scalar positive-weight stack for exact support tests."""
    module = _module(
        input_dim=1,
        hidden_dim=1,
        kernel_size=3,
        dilations=dilations,
        residual_scale_init=1.0,
        indicator=False,
    ).eval()
    with torch.no_grad():
        for layer in module.layers:
            layer.convolution.weight.fill_(1.0)
            layer.convolution.bias.zero_()
            layer.projection.weight.fill_(1.0)
            layer.projection.bias.zero_()
    return module


def test_serial_stack_receptive_field_is_fifteen_not_nine() -> None:
    """Confine default-stack influence to radius seven and reach its boundary."""
    module = _controlled_receptive_field_module((1, 2, 4))
    baseline = torch.zeros((1, 21, 1))
    changed = baseline.clone()
    changed[0, 10, 0] = 1.0
    mask = torch.ones((1, 21), dtype=torch.bool)
    first = module(baseline, mask).physio_sequence
    second = module(changed, mask).physio_sequence
    difference = (second - first)[0, :, 0]

    assert bool(difference[3].abs() > 0)
    assert bool(difference[17].abs() > 0)
    assert torch.equal(difference[:3], torch.zeros_like(difference[:3]))
    assert torch.equal(difference[18:], torch.zeros_like(difference[18:]))


def test_shorter_than_receptive_field_keeps_shape_and_finite_output() -> None:
    """Use same padding safely when T is shorter than the stack receptive field."""
    module = _controlled_receptive_field_module((1, 2, 4))
    output = module(
        torch.randn(2, 3, 1),
        torch.tensor([[True, True, True], [True, False, True]]),
    )
    assert output.physio_sequence.shape == (2, 3, 1)
    assert bool(torch.isfinite(output.physio_sequence).all())


def test_partial_and_contiguous_missing_regions_preserve_center_mask() -> None:
    """Keep gaps zero without expanding or eroding surrounding valid centers."""
    module = _module().eval()
    sequence = torch.zeros((1, 8, 4))
    mask = torch.tensor([[True, True, False, False, False, True, False, True]])
    output = module(sequence, mask)

    assert torch.equal(output.physio_time_mask, mask)
    assert torch.equal(output.sample_valid, torch.tensor([True]))
    assert torch.equal(
        output.physio_sequence[~mask],
        torch.zeros_like(output.physio_sequence[~mask]),
    )


def test_biases_do_not_leak_into_missing_times_or_samples() -> None:
    """Mask Conv, normalization, and projection biases after every layer."""
    module = _module().eval()
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if name.endswith("bias"):
                parameter.fill_(8.0)
    sequence, mask = _sequence_and_mask()
    sequence[~mask] = float("nan")
    output = module(sequence, mask)

    assert torch.equal(
        output.physio_sequence[~mask],
        torch.zeros_like(output.physio_sequence[~mask]),
    )
    assert torch.equal(
        output.physio_sequence[1],
        torch.zeros_like(output.physio_sequence[1]),
    )
    assert not bool(output.sample_valid[1])
    assert bool(torch.isfinite(output.physio_sequence).all())


def test_every_layer_and_residual_scale_receives_nonzero_gradients() -> None:
    """Require finite nonzero gradient through each serial residual path."""
    module = _module(
        input_dim=4,
        hidden_dim=3,
        dilations=(1, 2, 4),
        residual_scale_init=0.3,
    ).train()
    sequence = torch.randn(2, 9, 4, requires_grad=True)
    mask = torch.ones((2, 9), dtype=torch.bool)
    output = module(sequence, mask)
    weights = torch.linspace(0.2, 1.8, steps=72).reshape(2, 9, 4)
    (output.physio_sequence.square() * weights).sum().backward()

    for layer in module.layers:
        _assert_finite_nonzero(layer.convolution.weight.grad)
        _assert_finite_nonzero(layer.projection.weight.grad)
    assert module.residual_scales.grad is not None
    assert bool(torch.isfinite(module.residual_scales.grad).all())
    assert bool((module.residual_scales.grad.abs() > 0).all())
    assert sequence.grad is not None
    assert bool(torch.isfinite(sequence.grad).all())
    assert bool(sequence.grad.abs().sum() > 0)


def test_invalid_input_positions_have_exact_zero_gradient() -> None:
    """Block task gradients to every input value whose center mask is False."""
    module = _module().train()
    sequence = torch.randn(1, 7, 4, requires_grad=True)
    mask = torch.tensor([[True, False, True, False, False, True, True]])
    output = module(sequence, mask)
    output.physio_sequence.square().sum().backward()

    assert sequence.grad is not None
    assert bool(sequence.grad[mask].abs().sum() > 0)
    assert torch.equal(
        sequence.grad[~mask],
        torch.zeros_like(sequence.grad[~mask]),
    )


def test_fully_missing_batch_forward_backward_is_finite_and_zero() -> None:
    """Return exact zeros and finite zero parameter gradients for all missing."""
    module = _module().train()
    sequence = torch.full(
        (2, 6, 4),
        float("nan"),
        requires_grad=True,
    )
    mask = torch.zeros((2, 6), dtype=torch.bool)
    output = module(sequence, mask)
    output.physio_sequence.sum().backward()

    assert torch.equal(
        output.physio_sequence,
        torch.zeros_like(output.physio_sequence),
    )
    assert not bool(output.physio_time_mask.any())
    assert not bool(output.sample_valid.any())
    assert sequence.grad is not None
    assert bool(torch.isfinite(sequence.grad).all())
    assert torch.equal(sequence.grad, torch.zeros_like(sequence.grad))
    for parameter in module.parameters():
        _assert_zero_or_none(parameter.grad)


def test_train_dropout_changes_sequence_but_not_validity_metadata() -> None:
    """Apply dropout only to learned residual paths and remain deterministic in eval."""
    module = _module(dropout=0.6)
    sequence = torch.randn(2, 10, 4)
    mask = torch.tensor(
        [
            [True, True, False, True, True, False, True, True, True, True],
            [True] * 10,
        ]
    )
    module.train()
    train_outputs = [module(sequence, mask) for _ in range(4)]
    assert any(
        not torch.equal(train_outputs[0].physio_sequence, item.physio_sequence)
        for item in train_outputs[1:]
    )
    assert all(
        torch.equal(item.physio_time_mask, train_outputs[0].physio_time_mask)
        for item in train_outputs
    )
    assert all(
        torch.equal(item.sample_valid, train_outputs[0].sample_valid)
        for item in train_outputs
    )

    module.eval()
    first = module(sequence, mask)
    second = module(sequence, mask)
    assert torch.equal(first.physio_sequence, second.physio_sequence)
    assert torch.equal(first.physio_time_mask, second.physio_time_mask)


@pytest.mark.parametrize("indicator", [False, True])
def test_state_dict_round_trip_preserves_eval_output(indicator: bool) -> None:
    """Restore all serial layers under an identical explicit configuration."""
    source = _module(dropout=0.2, indicator=indicator).eval()
    target = _module(dropout=0.2, indicator=indicator).eval()
    target.load_state_dict(source.state_dict())
    sequence, mask = _sequence_and_mask()
    expected = source(sequence, mask)
    actual = target(sequence, mask)
    assert torch.equal(expected.physio_sequence, actual.physio_sequence)
    assert torch.equal(expected.physio_time_mask, actual.physio_time_mask)
    assert target.dilations == (1, 2, 4)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"input_dim": 5}, "configuration|size mismatch"),
        ({"hidden_dim": 4}, "configuration|size mismatch"),
        ({"dilations": (4, 2, 1)}, "configuration"),
        ({"kernel_size": 5}, "configuration|size mismatch"),
        ({"dropout": 0.2}, "configuration"),
        ({"residual_scale_init": 0.2}, "configuration"),
        ({"indicator": False}, "configuration|size mismatch"),
    ],
)
def test_strict_loading_rejects_architecture_configuration(
    overrides: dict[str, Any],
    message: str,
) -> None:
    """Reject order and shape-compatible configuration mismatches."""
    source = _module()
    target = _module(**overrides)
    original_configuration = target.get_extra_state()
    with pytest.raises(RuntimeError, match=message):
        target.load_state_dict(source.state_dict())
    assert target.get_extra_state() == original_configuration


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_core_path_supports_float32_and_float64(dtype: torch.dtype) -> None:
    """Preserve an explicitly shared floating dtype through backward."""
    module = _module().to(dtype=dtype)
    sequence = torch.randn(2, 7, 4, dtype=dtype, requires_grad=True)
    mask = torch.ones((2, 7), dtype=torch.bool)
    output = module(sequence, mask)
    output.physio_sequence.square().sum().backward()

    assert output.physio_sequence.dtype == dtype
    assert sequence.grad is not None
    assert bool(torch.isfinite(sequence.grad).all())
    assert bool(sequence.grad.abs().sum() > 0)


def test_forward_creates_no_dynamic_modules_or_parameters() -> None:
    """Keep all architecture and state registration fixed at construction."""
    module = _module()
    state_before = tuple(module.state_dict())
    module(
        torch.randn(1, 5, 4),
        torch.ones((1, 5), dtype=torch.bool),
    )
    assert tuple(module.state_dict()) == state_before


def test_public_exports_and_stage_scope_exclude_later_modules() -> None:
    """Expose stable APIs without temporal encoders, reliability, or data layers."""
    import emotion_model.physiology as physiology

    assert physiology.PhysioResidualConvBlock is PhysioResidualConvBlock
    assert physiology.PhysioResidualConvOutput is PhysioResidualConvOutput
    source = inspect.getsource(residual_module).lower()
    forbidden = (
        "physiotemporalencoder",
        "physioreliabilityestimator",
        "physiologicalemotionbranch",
        "classifier",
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
    assert not any(
        isinstance(layer, (nn.GRU, nn.LSTM))
        for layer in _module().modules()
    )
