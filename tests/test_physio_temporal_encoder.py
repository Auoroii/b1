"""CPU tests for contiguous-valid-segment physiology temporal encoding."""

import inspect
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import PackedSequence

import emotion_model.physiology.temporal_encoder as temporal_module
from emotion_model.physiology import (
    PhysioRecurrentType,
    PhysioTemporalEncoder,
    PhysioTemporalEncoderOutput,
)


def _module(
    *,
    input_dim: int = 3,
    temporal_dim: int = 4,
    recurrent_type: PhysioRecurrentType | str = PhysioRecurrentType.GRU,
    num_layers: int = 1,
    bidirectional: bool = True,
    dropout: float = 0.0,
) -> PhysioTemporalEncoder:
    """Construct a compact deterministic temporal encoder."""
    torch.manual_seed(951)
    return PhysioTemporalEncoder(
        input_dim,
        temporal_dim,
        recurrent_type=recurrent_type,
        num_layers=num_layers,
        bidirectional=bidirectional,
        dropout=dropout,
    )


def _sequence_and_mask() -> tuple[Tensor, Tensor]:
    """Return a small batch containing gaps and one fully missing sample."""
    sequence = torch.arange(42, dtype=torch.float32).reshape(2, 7, 3) / 10
    mask = torch.tensor(
        [
            [True, True, False, True, True, True, False],
            [False, False, False, False, False, False, False],
        ]
    )
    return sequence, mask


def _assert_finite_nonzero(gradient: Tensor | None) -> None:
    """Require an existing finite gradient with at least one nonzero value."""
    assert gradient is not None
    assert bool(torch.isfinite(gradient).all())
    assert bool(gradient.abs().sum() > 0)


def _assert_zero_or_none(gradient: Tensor | None) -> None:
    """Require no gradient or an exactly zero finite gradient."""
    if gradient is None:
        return
    assert bool(torch.isfinite(gradient).all())
    assert torch.equal(gradient, torch.zeros_like(gradient))


@pytest.mark.parametrize(
    ("recurrent_type", "bidirectional", "temporal_dim", "expected_class"),
    [
        (PhysioRecurrentType.GRU, True, 4, nn.GRU),
        ("gru", False, 3, nn.GRU),
        (PhysioRecurrentType.LSTM, True, 4, nn.LSTM),
        ("lstm", False, 3, nn.LSTM),
    ],
)
def test_constructs_supported_recurrent_configurations(
    recurrent_type: PhysioRecurrentType | str,
    bidirectional: bool,
    temporal_dim: int,
    expected_class: type[nn.Module],
) -> None:
    """Construct GRU/LSTM in both directional modes with exact dimensions."""
    module = _module(
        recurrent_type=recurrent_type,
        bidirectional=bidirectional,
        temporal_dim=temporal_dim,
    )

    assert isinstance(module.recurrent, expected_class)
    assert module.recurrent_type is PhysioRecurrentType(str(recurrent_type))
    assert module.recurrent.input_size == temporal_dim
    expected_directions = 2 if bidirectional else 1
    assert module.recurrent.hidden_size == temporal_dim // expected_directions
    assert module.recurrent.bidirectional is bidirectional
    assert module.recurrent.batch_first
    assert not any(isinstance(child, nn.LazyLinear) for child in module.modules())
    assert not any(
        isinstance(child, nn.modules.batchnorm._BatchNorm)
        for child in module.modules()
    )
    assert not any(isinstance(child, nn.Conv1d) for child in module.modules())


def test_scalar_dimensions_use_identity_normalization() -> None:
    """Avoid erasing scalar information with LayerNorm(1)."""
    module = _module(
        input_dim=1,
        temporal_dim=1,
        bidirectional=False,
    )
    assert isinstance(module.input_normalization, nn.Identity)
    assert isinstance(module.output_normalization, nn.Identity)
    output = module(
        torch.tensor([[[1.0], [0.0], [2.0]]]),
        torch.tensor([[True, False, True]]),
    )
    assert output.physio_sequence.shape == (1, 3, 1)
    assert bool(torch.isfinite(output.physio_sequence).all())


@pytest.mark.parametrize(
    ("argument", "value", "exception", "message"),
    [
        ("input_dim", 0, ValueError, "input_dim"),
        ("input_dim", True, TypeError, "input_dim"),
        ("input_dim", 1.5, TypeError, "input_dim"),
        ("temporal_dim", 0, ValueError, "temporal_dim"),
        ("temporal_dim", True, TypeError, "temporal_dim"),
        ("recurrent_type", "rnn", ValueError, "Unsupported"),
        ("recurrent_type", 1, TypeError, "recurrent_type"),
        ("num_layers", 0, ValueError, "num_layers"),
        ("num_layers", True, TypeError, "num_layers"),
        ("bidirectional", 1, TypeError, "bidirectional"),
        ("dropout", -0.1, ValueError, "dropout"),
        ("dropout", 1.0, ValueError, "dropout"),
        ("dropout", float("nan"), ValueError, "dropout"),
        ("dropout", True, TypeError, "dropout"),
    ],
)
def test_constructor_rejects_invalid_configuration(
    argument: str,
    value: object,
    exception: type[Exception],
    message: str,
) -> None:
    """Reject unsupported recurrent settings without implicit coercion."""
    arguments: dict[str, Any] = {
        "input_dim": 3,
        "temporal_dim": 4,
    }
    arguments[argument] = value
    with pytest.raises(exception, match=message):
        PhysioTemporalEncoder(**arguments)


def test_bidirectional_mode_rejects_odd_temporal_dimension() -> None:
    """Require equal integer dimensions for both recurrent directions."""
    with pytest.raises(ValueError, match="even"):
        _module(temporal_dim=3, bidirectional=True)


def test_forward_output_contract_mask_and_frozen_dataclass() -> None:
    """Preserve time length, validity, dtype, device, and finite zeros."""
    module = _module().eval()
    sequence, mask = _sequence_and_mask()
    output = module(sequence, mask)

    assert isinstance(output, PhysioTemporalEncoderOutput)
    assert output.physio_sequence.shape == (2, 7, 4)
    assert output.physio_sequence.dtype == sequence.dtype
    assert output.physio_sequence.device == sequence.device
    assert output.physio_time_mask.shape == (2, 7)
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
            torch.ones(2, 3),
            torch.ones((2, 3), dtype=torch.bool),
            ValueError,
            r"\[B, T, F\]",
        ),
        (
            torch.ones((2, 3, 3), dtype=torch.int64),
            torch.ones((2, 3), dtype=torch.bool),
            TypeError,
            "floating",
        ),
        (
            torch.ones(2, 3, 3),
            torch.ones((2, 3), dtype=torch.float32),
            TypeError,
            "torch.bool",
        ),
        (
            torch.ones(2, 3, 3),
            torch.ones((2, 1), dtype=torch.bool),
            ValueError,
            "exact shape",
        ),
        (
            torch.ones(2, 3, 2),
            torch.ones((2, 3), dtype=torch.bool),
            ValueError,
            "input_dim",
        ),
        (
            torch.empty(0, 3, 3),
            torch.empty((0, 3), dtype=torch.bool),
            ValueError,
            "batch size",
        ),
        (
            torch.empty(2, 0, 3),
            torch.empty((2, 0), dtype=torch.bool),
            ValueError,
            "time size",
        ),
    ],
)
def test_forward_rejects_invalid_shapes_and_dtypes(
    sequence: Tensor,
    mask: Tensor,
    exception: type[Exception],
    message: str,
) -> None:
    """Reject malformed inputs instead of broadcasting or coercing."""
    with pytest.raises(exception, match=message):
        _module()(sequence, mask)


def test_forward_rejects_non_tensor_inputs() -> None:
    """Reject non-tensor sequence and mask values clearly."""
    module = _module()
    with pytest.raises(TypeError, match="physio_sequence"):
        module([[[1.0, 2.0, 3.0]]], torch.ones((1, 1), dtype=torch.bool))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="physio_time_mask"):
        module(torch.ones(1, 1, 3), [[True]])  # type: ignore[arg-type]


def test_forward_rejects_parameter_dtype_mismatch() -> None:
    """Require explicit model/input dtype alignment."""
    module = _module().double()
    with pytest.raises(ValueError, match="share dtype"):
        module(
            torch.ones(1, 2, 3, dtype=torch.float32),
            torch.ones((1, 2), dtype=torch.bool),
        )


def test_forward_rejects_mask_device_mismatch() -> None:
    """Reject mask devices that differ before any network operation."""
    module = _module()
    sequence = torch.ones(1, 2, 3)
    mask = torch.ones((1, 2), dtype=torch.bool, device="meta")
    with pytest.raises(ValueError, match="share a device"):
        module(sequence, mask)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_valid_nonfinite_values_are_rejected(bad_value: float) -> None:
    """Reject every non-finite value at a valid position."""
    sequence = torch.ones(1, 3, 3)
    sequence[0, 1, 2] = bad_value
    with pytest.raises(ValueError, match="finite"):
        _module()(sequence, torch.ones((1, 3), dtype=torch.bool))


def test_padding_nan_inf_are_safe_and_inputs_are_not_modified() -> None:
    """Sanitize invalid placeholders before normalization, dropout, and RNN."""
    module = _module().eval()
    sequence, mask = _sequence_and_mask()
    sequence[~mask] = float("nan")
    sequence[1, 3] = float("inf")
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


def test_padding_values_do_not_change_valid_outputs() -> None:
    """Make valid recurrent segments independent of every invalid placeholder."""
    module = _module().eval()
    sequence, mask = _sequence_and_mask()
    baseline = module(sequence, mask)
    changed = sequence.clone()
    changed[~mask] = 1.0e30
    changed[1, 0] = float("nan")
    changed[1, 1] = float("inf")
    actual = module(changed, mask)

    assert torch.equal(
        baseline.physio_sequence[mask],
        actual.physio_sequence[mask],
    )
    assert torch.equal(
        actual.physio_sequence[~mask],
        torch.zeros_like(actual.physio_sequence[~mask]),
    )


def test_valid_zero_values_remain_valid() -> None:
    """Derive validity only from the bool mask, never from numeric zero."""
    module = _module().eval()
    sequence = torch.zeros((1, 4, 3))
    mask = torch.tensor([[True, False, True, True]])
    output = module(sequence, mask)

    assert torch.equal(output.physio_time_mask, mask)
    assert torch.equal(output.sample_valid, torch.tensor([True]))
    assert torch.equal(
        output.physio_sequence[:, 1],
        torch.zeros_like(output.physio_sequence[:, 1]),
    )


@pytest.mark.parametrize(
    ("mask_values", "expected"),
    [
        ([True, True, True], [(0, 0, 3)]),
        ([True, True, False, False], [(0, 0, 2)]),
        ([False, True, True], [(0, 1, 3)]),
        ([True, False, True, True], [(0, 0, 1), (0, 2, 4)]),
        (
            [True, True, False, True, False, True],
            [(0, 0, 2), (0, 3, 4), (0, 5, 6)],
        ),
        ([False, True, False, True], [(0, 1, 2), (0, 3, 4)]),
        ([True], [(0, 0, 1)]),
        ([False, False], []),
    ],
)
def test_segment_collection_boundaries(
    mask_values: list[bool],
    expected: list[tuple[int, int, int]],
) -> None:
    """Collect exact ordered, non-overlapping maximal valid runs."""
    mask = torch.tensor([mask_values], dtype=torch.bool)
    segments = temporal_module._collect_contiguous_valid_segments(mask)
    actual = [
        (segment.batch_index, segment.start, segment.end)
        for segment in segments
    ]
    assert actual == expected

    reconstructed = torch.zeros_like(mask)
    for segment in segments:
        reconstructed[
            segment.batch_index,
            segment.start : segment.end,
        ] = True
        assert segment.length >= 1
    assert torch.equal(reconstructed, mask)


def test_segment_collection_preserves_batch_and_time_order() -> None:
    """Order all runs by batch first and start time second."""
    mask = torch.tensor(
        [
            [False, True, False, True, True],
            [True, True, False, False, True],
        ]
    )
    segments = temporal_module._collect_contiguous_valid_segments(mask)
    actual = [
        (segment.batch_index, segment.start, segment.end)
        for segment in segments
    ]
    assert actual == [(0, 1, 2), (0, 3, 5), (1, 0, 2), (1, 4, 5)]


def test_private_segment_helper_is_not_publicly_exported() -> None:
    """Keep segmentation metadata out of the stable physiology API."""
    import emotion_model.physiology as physiology

    assert not hasattr(physiology, "_collect_contiguous_valid_segments")
    assert "_collect_contiguous_valid_segments" not in temporal_module.__all__
    assert "_SegmentMetadata" not in temporal_module.__all__


@pytest.mark.parametrize(
    ("recurrent_type", "bidirectional"),
    [
        (PhysioRecurrentType.GRU, False),
        (PhysioRecurrentType.GRU, True),
        (PhysioRecurrentType.LSTM, False),
        (PhysioRecurrentType.LSTM, True),
    ],
)
def test_segments_are_isolated_across_internal_gap(
    recurrent_type: PhysioRecurrentType,
    bidirectional: bool,
) -> None:
    """Changes on either side of a gap never cross recurrent state."""
    module = _module(
        recurrent_type=recurrent_type,
        bidirectional=bidirectional,
    ).eval()
    mask = torch.tensor([[True, True, False, True, True]])
    baseline = torch.randn(1, 5, 3)
    changed_after = baseline.clone()
    changed_after[:, 3:, 0] += 50.0
    changed_before = baseline.clone()
    changed_before[:, :2, 1] -= 50.0

    original = module(baseline, mask).physio_sequence
    after = module(changed_after, mask).physio_sequence
    before = module(changed_before, mask).physio_sequence

    assert torch.equal(original[:, :2], after[:, :2])
    assert not torch.allclose(original[:, 3:], after[:, 3:])
    assert torch.equal(original[:, 3:], before[:, 3:])
    assert not torch.allclose(original[:, :2], before[:, :2])
    assert torch.equal(original[:, 2], torch.zeros_like(original[:, 2]))


@pytest.mark.parametrize(
    "recurrent_type",
    [PhysioRecurrentType.GRU, PhysioRecurrentType.LSTM],
)
def test_separated_valid_points_are_independent_length_one_segments(
    recurrent_type: PhysioRecurrentType,
) -> None:
    """Do not compress ``[True, False, True]`` into a length-two sequence."""
    module = _module(
        recurrent_type=recurrent_type,
        bidirectional=True,
    ).eval()
    sequence = torch.tensor(
        [[[1.0, -2.0, 0.5], [99.0, 99.0, 99.0], [-1.0, 0.25, 2.0]]]
    )
    split = module(
        sequence,
        torch.tensor([[True, False, True]]),
    ).physio_sequence
    isolated_first = module(
        sequence[:, :1],
        torch.tensor([[True]]),
    ).physio_sequence
    isolated_second = module(
        sequence[:, 2:],
        torch.tensor([[True]]),
    ).physio_sequence

    assert torch.allclose(split[:, 0], isolated_first[:, 0])
    assert torch.allclose(split[:, 2], isolated_second[:, 0])
    assert torch.equal(split[:, 1], torch.zeros_like(split[:, 1]))


def test_all_segments_use_one_packed_recurrent_call_with_actual_lengths() -> None:
    """Batch every non-empty run into one packed backend invocation."""
    module = _module().eval()
    sequence = torch.randn(2, 7, 3)
    mask = torch.tensor(
        [
            [True, True, False, True, True, True, False],
            [False, True, False, False, True, False, False],
        ]
    )
    calls: list[tuple[int, ...]] = []

    def capture(_module: nn.Module, arguments: tuple[object, ...]) -> None:
        packed = arguments[0]
        assert isinstance(packed, PackedSequence)
        calls.append(tuple(int(value) for value in packed.batch_sizes.tolist()))

    handle = module.recurrent.register_forward_pre_hook(capture)
    try:
        module(sequence, mask)
    finally:
        handle.remove()

    assert calls == [(4, 2, 1)]


def test_fully_missing_batch_skips_recurrent_call_and_keeps_graph() -> None:
    """Return differentiable zeros without manufacturing a recurrent segment."""
    module = _module()
    sequence = torch.full(
        (2, 5, 3),
        float("nan"),
        requires_grad=True,
    )
    mask = torch.zeros((2, 5), dtype=torch.bool)
    call_count = 0

    def count_call(_module: nn.Module, _arguments: tuple[object, ...]) -> None:
        nonlocal call_count
        call_count += 1

    handle = module.recurrent.register_forward_pre_hook(count_call)
    try:
        output = module(sequence, mask)
        output.physio_sequence.sum().backward()
    finally:
        handle.remove()

    assert call_count == 0
    assert output.physio_sequence.requires_grad
    assert torch.equal(
        output.physio_sequence,
        torch.zeros_like(output.physio_sequence),
    )
    assert torch.equal(output.sample_valid, torch.tensor([False, False]))
    assert sequence.grad is not None
    assert torch.equal(sequence.grad, torch.zeros_like(sequence.grad))
    for parameter in module.parameters():
        _assert_zero_or_none(parameter.grad)


@pytest.mark.parametrize(
    "recurrent_type",
    [PhysioRecurrentType.GRU, PhysioRecurrentType.LSTM],
)
def test_short_segment_is_unchanged_by_long_packed_neighbor(
    recurrent_type: PhysioRecurrentType,
) -> None:
    """Packed tail padding cannot affect bidirectional valid outputs."""
    module = _module(recurrent_type=recurrent_type).eval()
    short = torch.tensor([[[1.0, -1.0, 0.5], [2.0, 0.25, -0.5]]])
    long = torch.randn(1, 5, 3)
    batched = torch.cat(
        (
            torch.nn.functional.pad(short, (0, 0, 0, 3)),
            long,
        ),
        dim=0,
    )
    batched_mask = torch.tensor(
        [
            [True, True, False, False, False],
            [True, True, True, True, True],
        ]
    )

    alone = module(short, torch.ones((1, 2), dtype=torch.bool))
    together = module(batched, batched_mask)

    assert torch.allclose(
        together.physio_sequence[0, :2],
        alone.physio_sequence[0],
    )
    assert torch.equal(
        together.physio_sequence[0, 2:],
        torch.zeros_like(together.physio_sequence[0, 2:]),
    )


@pytest.mark.parametrize(
    "recurrent_type",
    [PhysioRecurrentType.GRU, PhysioRecurrentType.LSTM],
)
def test_single_segment_matches_direct_recurrent_reference(
    recurrent_type: PhysioRecurrentType,
) -> None:
    """Match the same projection, direct backend, and output norm at dropout zero."""
    module = _module(
        recurrent_type=recurrent_type,
        bidirectional=True,
        dropout=0.0,
    ).eval()
    sequence = torch.randn(2, 4, 3)
    mask = torch.ones((2, 4), dtype=torch.bool)

    safe = torch.where(mask.unsqueeze(-1), sequence, torch.zeros_like(sequence))
    projected = module.input_dropout(
        module.activation(
            module.input_projection(module.input_normalization(safe))
        )
    )
    direct, _ = module.recurrent(projected)
    expected = module.output_dropout(module.output_normalization(direct))
    actual = module(sequence, mask).physio_sequence

    assert torch.allclose(actual, expected)


@pytest.mark.parametrize(
    "recurrent_type",
    [PhysioRecurrentType.GRU, PhysioRecurrentType.LSTM],
)
def test_two_segments_match_independent_recurrent_reference(
    recurrent_type: PhysioRecurrentType,
) -> None:
    """Match separate zero-state recurrent calls without production segmentation."""
    module = _module(
        recurrent_type=recurrent_type,
        bidirectional=True,
        dropout=0.0,
    ).eval()
    sequence = torch.randn(1, 6, 3)
    mask = torch.tensor([[True, True, False, True, True, True]])
    safe = torch.where(mask.unsqueeze(-1), sequence, torch.zeros_like(sequence))
    projected = module.activation(
        module.input_projection(module.input_normalization(safe))
    )
    first, _ = module.recurrent(projected[:, 0:2])
    second, _ = module.recurrent(projected[:, 3:6])
    recurrent_reference = torch.zeros((1, 6, 4))
    recurrent_reference[:, 0:2] = first
    recurrent_reference[:, 3:6] = second
    expected = module.output_normalization(recurrent_reference)
    expected = torch.where(
        mask.unsqueeze(-1),
        expected,
        torch.zeros_like(expected),
    )

    actual = module(sequence, mask).physio_sequence
    assert torch.allclose(actual, expected)
    assert torch.equal(actual[:, 2], torch.zeros_like(actual[:, 2]))


def test_output_normalization_precedes_output_dropout() -> None:
    """Observe the documented output norm then dropout order."""
    module = _module(dropout=0.4).train()
    sequence = torch.randn(1, 4, 3)
    mask = torch.ones((1, 4), dtype=torch.bool)
    norm_output: list[Tensor] = []
    dropout_input: list[Tensor] = []

    def capture_norm(
        _module: nn.Module,
        _arguments: tuple[Tensor, ...],
        output: Tensor,
    ) -> None:
        norm_output.append(output.detach().clone())

    def capture_dropout(_module: nn.Module, arguments: tuple[Tensor, ...]) -> None:
        dropout_input.append(arguments[0].detach().clone())

    norm_handle = module.output_normalization.register_forward_hook(capture_norm)
    dropout_handle = module.output_dropout.register_forward_pre_hook(
        capture_dropout
    )
    try:
        module(sequence, mask)
    finally:
        norm_handle.remove()
        dropout_handle.remove()

    assert len(norm_output) == 1
    assert len(dropout_input) == 1
    assert torch.equal(dropout_input[0], norm_output[0])


def test_unidirectional_future_does_not_change_earlier_output() -> None:
    """Establish causal behavior inside one valid unidirectional segment."""
    module = _module(bidirectional=False, temporal_dim=4).eval()
    mask = torch.ones((1, 5), dtype=torch.bool)
    baseline = torch.randn(1, 5, 3)
    changed = baseline.clone()
    changed[:, 3:, 0] += 20.0

    first = module(baseline, mask).physio_sequence
    second = module(changed, mask).physio_sequence

    assert torch.equal(first[:, :3], second[:, :3])


def test_bidirectional_future_can_change_earlier_output() -> None:
    """Confirm backward state uses future context only inside its segment."""
    module = _module(bidirectional=True).eval()
    mask = torch.ones((1, 5), dtype=torch.bool)
    baseline = torch.randn(1, 5, 3)
    changed = baseline.clone()
    changed[:, 3:, 0] += 20.0

    first = module(baseline, mask).physio_sequence
    second = module(changed, mask).physio_sequence

    assert not torch.allclose(first[:, :3], second[:, :3])


@pytest.mark.parametrize(
    "recurrent_type",
    [PhysioRecurrentType.GRU, PhysioRecurrentType.LSTM],
)
def test_gradients_reach_projection_recurrence_norm_and_valid_input(
    recurrent_type: PhysioRecurrentType,
) -> None:
    """Preserve finite nonzero gradients through packing and writeback."""
    module = _module(
        recurrent_type=recurrent_type,
        bidirectional=True,
        dropout=0.0,
    )
    sequence = torch.randn(2, 6, 3, requires_grad=True)
    mask = torch.tensor(
        [
            [True, True, True, False, True, True],
            [False, True, True, True, False, False],
        ]
    )
    output = module(sequence, mask)
    coefficients = torch.linspace(
        0.5,
        2.5,
        output.physio_sequence.numel(),
    ).reshape_as(output.physio_sequence)
    (output.physio_sequence * coefficients).sum().backward()

    _assert_finite_nonzero(module.input_projection.weight.grad)
    _assert_finite_nonzero(module.recurrent.weight_ih_l0.grad)
    _assert_finite_nonzero(module.recurrent.weight_hh_l0.grad)
    assert isinstance(module.output_normalization, nn.LayerNorm)
    _assert_finite_nonzero(module.output_normalization.weight.grad)
    assert sequence.grad is not None
    assert bool(torch.isfinite(sequence.grad).all())
    assert bool(sequence.grad[mask].abs().sum() > 0)
    assert bool(sequence.grad[0, 0:3].abs().sum() > 0)
    assert bool(sequence.grad[0, 4:6].abs().sum() > 0)
    assert bool(sequence.grad[1, 1:4].abs().sum() > 0)
    assert torch.equal(
        sequence.grad[~mask],
        torch.zeros_like(sequence.grad[~mask]),
    )


def test_one_layer_disables_only_internal_recurrent_dropout() -> None:
    """Keep external dropout while respecting PyTorch one-layer semantics."""
    module = _module(num_layers=1, dropout=0.4)
    assert module.recurrent.dropout == pytest.approx(0.0)
    assert module.input_dropout.p == pytest.approx(0.4)
    assert module.output_dropout.p == pytest.approx(0.4)


@pytest.mark.parametrize(
    "recurrent_type",
    [PhysioRecurrentType.GRU, PhysioRecurrentType.LSTM],
)
def test_multiple_layers_configure_internal_recurrent_dropout(
    recurrent_type: PhysioRecurrentType,
) -> None:
    """Apply configured backend dropout only between recurrent layers."""
    module = _module(
        recurrent_type=recurrent_type,
        num_layers=2,
        dropout=0.35,
    )
    assert module.recurrent.dropout == pytest.approx(0.35)


def test_train_dropout_changes_values_but_not_validity() -> None:
    """Apply input/output dropout without changing masks or segment boundaries."""
    module = _module(dropout=0.6).train()
    sequence, mask = _sequence_and_mask()
    outputs = [module(sequence, mask) for _ in range(4)]

    assert any(
        not torch.equal(
            outputs[index].physio_sequence,
            outputs[index + 1].physio_sequence,
        )
        for index in range(3)
    )
    for output in outputs:
        assert torch.equal(output.physio_time_mask, mask)
        assert torch.equal(output.sample_valid, torch.tensor([True, False]))
        assert torch.equal(
            output.physio_sequence[~mask],
            torch.zeros_like(output.physio_sequence[~mask]),
        )


def test_eval_is_deterministic() -> None:
    """Disable all dropout randomness in evaluation mode."""
    module = _module(num_layers=2, dropout=0.5).eval()
    sequence, mask = _sequence_and_mask()
    first = module(sequence, mask)
    second = module(sequence, mask)
    assert torch.equal(first.physio_sequence, second.physio_sequence)
    assert torch.equal(first.physio_time_mask, second.physio_time_mask)
    assert torch.equal(first.sample_valid, second.sample_valid)


@pytest.mark.parametrize(
    ("recurrent_type", "bidirectional"),
    [
        (PhysioRecurrentType.GRU, True),
        (PhysioRecurrentType.LSTM, False),
    ],
)
def test_state_dict_round_trip_preserves_eval_output(
    recurrent_type: PhysioRecurrentType,
    bidirectional: bool,
) -> None:
    """Restore parameters only under an identical explicit configuration."""
    source = _module(
        recurrent_type=recurrent_type,
        bidirectional=bidirectional,
        temporal_dim=4,
        num_layers=2,
        dropout=0.2,
    ).eval()
    target = _module(
        recurrent_type=recurrent_type,
        bidirectional=bidirectional,
        temporal_dim=4,
        num_layers=2,
        dropout=0.2,
    ).eval()
    target.load_state_dict(source.state_dict())
    sequence, mask = _sequence_and_mask()
    expected = source(sequence, mask)
    actual = target(sequence, mask)

    assert torch.equal(expected.physio_sequence, actual.physio_sequence)
    assert torch.equal(expected.physio_time_mask, actual.physio_time_mask)
    assert source.get_extra_state() == target.get_extra_state()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"input_dim": 4}, "configuration|size mismatch"),
        ({"temporal_dim": 6}, "configuration|size mismatch"),
        ({"recurrent_type": PhysioRecurrentType.LSTM}, "configuration"),
        ({"num_layers": 2}, "configuration|size mismatch"),
        ({"bidirectional": False}, "configuration|size mismatch"),
        ({"dropout": 0.2}, "configuration"),
    ],
)
def test_strict_loading_rejects_configuration_mismatch(
    overrides: dict[str, Any],
    message: str,
) -> None:
    """Reject incompatible checkpoints without replacing target configuration."""
    source = _module()
    target = _module(**overrides)
    original_configuration = target.get_extra_state()
    with pytest.raises(RuntimeError, match=message):
        target.load_state_dict(source.state_dict())
    assert target.get_extra_state() == original_configuration


def test_strict_loading_rejects_segment_policy_mismatch() -> None:
    """Fingerprint the contiguous-valid-run semantics."""
    source = _module()
    target = _module()
    state = source.state_dict()
    incompatible_extra_state = dict(state["_extra_state"])
    incompatible_extra_state["segment_policy"] = "compressed_valid_points"
    state["_extra_state"] = incompatible_extra_state

    with pytest.raises(RuntimeError, match="segment policy"):
        target.load_state_dict(state)
    assert target.segment_policy == "contiguous_valid_runs"


def test_checkpoint_extra_state_contains_only_configuration() -> None:
    """Exclude values, masks, segment metadata, and paths from extra state."""
    module = _module()
    state = module.get_extra_state()
    assert state == {
        "version": 1,
        "input_dim": 3,
        "temporal_dim": 4,
        "recurrent_type": "gru",
        "num_layers": 1,
        "bidirectional": True,
        "dropout": 0.0,
        "segment_policy": "contiguous_valid_runs",
    }
    lowered = repr(state).lower()
    assert "mask" not in lowered
    assert "segment_metadata" not in lowered
    assert ":\\" not in lowered


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "recurrent_type",
    [PhysioRecurrentType.GRU, PhysioRecurrentType.LSTM],
)
def test_core_path_supports_float32_and_float64(
    dtype: torch.dtype,
    recurrent_type: PhysioRecurrentType,
) -> None:
    """Preserve explicitly aligned dtype through recurrent backward."""
    module = _module(
        recurrent_type=recurrent_type,
        bidirectional=True,
    ).to(dtype=dtype)
    sequence = torch.randn(2, 5, 3, dtype=dtype, requires_grad=True)
    mask = torch.tensor(
        [
            [True, True, False, True, True],
            [False, True, True, True, False],
        ]
    )
    output = module(sequence, mask)
    output.physio_sequence.square().sum().backward()

    assert output.physio_sequence.dtype == dtype
    assert sequence.grad is not None
    assert bool(torch.isfinite(sequence.grad).all())
    assert bool(sequence.grad[mask].abs().sum() > 0)
    assert torch.equal(
        sequence.grad[~mask],
        torch.zeros_like(sequence.grad[~mask]),
    )


def test_forward_creates_no_dynamic_modules_or_parameters() -> None:
    """Keep architecture and state registration fixed at construction."""
    module = _module()
    state_before = tuple(module.state_dict())
    module(
        torch.randn(1, 5, 3),
        torch.tensor([[True, False, True, True, False]]),
    )
    assert tuple(module.state_dict()) == state_before


def test_public_exports_and_stage_scope() -> None:
    """Expose only stable APIs and exclude every later physiology stage."""
    import emotion_model.physiology as physiology

    assert physiology.PhysioRecurrentType is PhysioRecurrentType
    assert physiology.PhysioTemporalEncoder is PhysioTemporalEncoder
    assert (
        physiology.PhysioTemporalEncoderOutput
        is PhysioTemporalEncoderOutput
    )
    assert hasattr(physiology, "PhysioReliabilityEstimator")
    assert hasattr(physiology, "PhysiologicalEmotionBranch")

    source = inspect.getsource(temporal_module)
    forbidden = (
        "BatchNorm",
        "Conv1d",
        "temporal_attention",
        "PhysioReliabilityEstimator",
        "PhysiologicalEmotionBranch",
        "Dataset",
        "DataLoader",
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
