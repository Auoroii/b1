"""CPU integration tests for the complete physiology representation branch."""

from __future__ import annotations

import ast
import copy
import inspect
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace

import pytest
import torch
from torch import Tensor, nn

from emotion_model.physiology import (
    MultiScalePhysioConv,
    PhysioChannelEmbedding,
    PhysioChannelEmbeddingOutput,
    PhysioChannelFusion,
    PhysioChannelFusionOutput,
    PhysioChannelSpec,
    PhysiologicalEmotionBranch,
    PhysiologicalEmotionBranchOutput,
    PhysioReliabilityEstimator,
    PhysioReliabilityOutput,
    PhysioResidualConvBlock,
    PhysioResidualConvOutput,
    PhysioSignalKind,
    PhysioTemporalEncoder,
    PhysioTemporalEncoderOutput,
)
from emotion_model.physiology.multiscale_conv import MultiScalePhysioConvOutput


def _specs() -> tuple[PhysioChannelSpec, ...]:
    """Return three explicit and semantically distinct channel contracts."""
    return (
        PhysioChannelSpec(
            "ecg_waveform",
            PhysioSignalKind.ECG_WAVEFORM,
            256.0,
            "mV",
        ),
        PhysioChannelSpec("bvp", PhysioSignalKind.BVP, 64.0, "a.u."),
        PhysioChannelSpec("eda", PhysioSignalKind.EDA, 4.0, "uS"),
    )


def _branch(
    *,
    quality_feature_dim: int | None = None,
    dropout: float = 0.0,
    dtype: torch.dtype = torch.float32,
) -> PhysiologicalEmotionBranch:
    """Construct a compact six-component branch."""
    torch.manual_seed(1001)
    specs = _specs()
    branch = PhysiologicalEmotionBranch(
        PhysioChannelEmbedding(
            specs,
            2,
            dropout=dropout,
            use_channel_identity_embedding=True,
        ),
        MultiScalePhysioConv(
            specs,
            2,
            branch_dim=2,
            scales=((3, 1), (3, 2)),
            dropout=dropout,
        ),
        PhysioChannelFusion(
            specs,
            2,
            3,
            attention_hidden_dim=3,
            refinement_hidden_dim=3,
            dropout=dropout,
        ),
        PhysioResidualConvBlock(
            3,
            hidden_dim=3,
            kernel_size=3,
            dilations=(1, 2),
            dropout=dropout,
        ),
        PhysioTemporalEncoder(
            3,
            4,
            num_layers=1,
            bidirectional=True,
            dropout=dropout,
        ),
        PhysioReliabilityEstimator(
            4,
            quality_feature_dim=quality_feature_dim,
            hidden_dim=4,
            dropout=dropout,
        ),
    )
    return branch.to(dtype=dtype)


def _inputs(
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor]:
    """Return one partial sample and one fully missing sample."""
    values = torch.arange(36, dtype=dtype).reshape(2, 6, 3) / 10
    mask = torch.tensor(
        [
            [
                [True, True, True],
                [True, False, True],
                [False, False, False],
                [True, True, False],
                [True, True, True],
                [False, True, True],
            ],
            [[False, False, False]] * 6,
        ],
        dtype=torch.bool,
    )
    return values, mask


def _valid_only_inputs(
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor]:
    """Return a nontrivial fully observed batch for gradient tests."""
    torch.manual_seed(1002)
    values = torch.randn(2, 6, 3, dtype=dtype)
    return values, torch.ones(2, 6, 3, dtype=torch.bool)


def _assert_finite_nonzero(gradient: Tensor | None) -> None:
    """Require an existing finite gradient with nonzero signal."""
    assert gradient is not None
    assert bool(torch.isfinite(gradient).all())
    assert bool(gradient.abs().sum() > 0)


def _assert_zero_or_none(gradient: Tensor | None) -> None:
    """Require no gradient or a finite exact-zero gradient."""
    if gradient is None:
        return
    assert bool(torch.isfinite(gradient).all())
    assert torch.equal(gradient, torch.zeros_like(gradient))


def _set_nonzero_reliability_head(branch: PhysiologicalEmotionBranch) -> None:
    """Open the full reliability context gradient path."""
    with torch.no_grad():
        branch.reliability_estimator.output_layer.weight.copy_(
            torch.linspace(-0.4, 0.5, 4).reshape(1, 4)
        )
        branch.reliability_estimator.output_layer.bias.fill_(0.15)


def test_constructor_registers_exact_six_components() -> None:
    """Register injected components directly without duplicates or lazy layers."""
    branch = _branch()

    assert isinstance(branch.channel_embedding, PhysioChannelEmbedding)
    assert isinstance(branch.multiscale_conv, MultiScalePhysioConv)
    assert isinstance(branch.channel_fusion, PhysioChannelFusion)
    assert isinstance(branch.residual_conv, PhysioResidualConvBlock)
    assert isinstance(branch.temporal_encoder, PhysioTemporalEncoder)
    assert isinstance(branch.reliability_estimator, PhysioReliabilityEstimator)
    assert list(dict(branch.named_children())) == [
        "channel_embedding",
        "multiscale_conv",
        "channel_fusion",
        "residual_conv",
        "temporal_encoder",
        "reliability_estimator",
    ]
    assert not any(isinstance(module, nn.LazyLinear) for module in branch.modules())
    assert not any(
        isinstance(module, nn.modules.batchnorm._BatchNorm)
        for module in branch.modules()
    )


@pytest.mark.parametrize(
    ("argument_name", "expected_type"),
    [
        ("channel_embedding", PhysioChannelEmbedding),
        ("multiscale_conv", MultiScalePhysioConv),
        ("channel_fusion", PhysioChannelFusion),
        ("residual_conv", PhysioResidualConvBlock),
        ("temporal_encoder", PhysioTemporalEncoder),
        ("reliability_estimator", PhysioReliabilityEstimator),
    ],
)
def test_constructor_rejects_wrong_component_type(
    argument_name: str,
    expected_type: type[nn.Module],
) -> None:
    """Reject every dependency with a component-specific error."""
    base = _branch()
    arguments: dict[str, object] = {
        "channel_embedding": base.channel_embedding,
        "multiscale_conv": base.multiscale_conv,
        "channel_fusion": base.channel_fusion,
        "residual_conv": base.residual_conv,
        "temporal_encoder": base.temporal_encoder,
        "reliability_estimator": base.reliability_estimator,
    }
    arguments[argument_name] = nn.Identity()

    with pytest.raises(
        TypeError,
        match=rf"{argument_name} must be {expected_type.__name__}",
    ):
        PhysiologicalEmotionBranch(**arguments)  # type: ignore[arg-type]


def _construct_with_replacement(
    base: PhysiologicalEmotionBranch,
    name: str,
    replacement: nn.Module,
) -> Callable[[], PhysiologicalEmotionBranch]:
    """Return a constructor closure replacing exactly one component."""
    arguments: dict[str, nn.Module] = {
        "channel_embedding": base.channel_embedding,
        "multiscale_conv": base.multiscale_conv,
        "channel_fusion": base.channel_fusion,
        "residual_conv": base.residual_conv,
        "temporal_encoder": base.temporal_encoder,
        "reliability_estimator": base.reliability_estimator,
    }
    arguments[name] = replacement
    return lambda: PhysiologicalEmotionBranch(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("name", "replacement_factory", "message"),
    [
        (
            "multiscale_conv",
            lambda: MultiScalePhysioConv(_specs(), 3, scales=((3, 1),)),
            "channel_dim",
        ),
        (
            "channel_fusion",
            lambda: PhysioChannelFusion(_specs(), 3, 3),
            "channel_dim",
        ),
        (
            "residual_conv",
            lambda: PhysioResidualConvBlock(4, dilations=(1,)),
            "fusion_dim",
        ),
        (
            "temporal_encoder",
            lambda: PhysioTemporalEncoder(4, 4),
            "input_dim",
        ),
        (
            "reliability_estimator",
            lambda: PhysioReliabilityEstimator(6),
            "temporal_dim",
        ),
    ],
)
def test_constructor_rejects_dimension_mismatch(
    name: str,
    replacement_factory: Callable[[], nn.Module],
    message: str,
) -> None:
    """Reject incompatible adjacent public dimensions before forward."""
    constructor = _construct_with_replacement(
        _branch(),
        name,
        replacement_factory(),
    )
    with pytest.raises(ValueError, match=message):
        constructor()


@pytest.mark.parametrize("component", ["multiscale_conv", "channel_fusion"])
def test_constructor_rejects_channel_order_mismatch(component: str) -> None:
    """Reject semantic channel order differences without sorting."""
    base = _branch()
    reversed_specs = tuple(reversed(_specs()))
    replacement: nn.Module
    if component == "multiscale_conv":
        replacement = MultiScalePhysioConv(
            reversed_specs,
            2,
            scales=((3, 1),),
        )
    else:
        replacement = PhysioChannelFusion(reversed_specs, 2, 3)
    constructor = _construct_with_replacement(base, component, replacement)
    with pytest.raises(ValueError, match="names/order"):
        constructor()


@pytest.mark.parametrize("component", ["multiscale_conv", "channel_fusion"])
def test_constructor_rejects_same_name_but_different_channel_semantics(
    component: str,
) -> None:
    """Reject same-name channels whose kind, rate, unit, or description differs."""
    base = _branch()
    specs = list(_specs())
    specs[0] = replace(specs[0], native_sample_rate_hz=128.0, unit="V")
    replacement: nn.Module
    if component == "multiscale_conv":
        replacement = MultiScalePhysioConv(
            specs,
            2,
            branch_dim=2,
            scales=((3, 1), (3, 2)),
            dropout=0.0,
        )
    else:
        replacement = PhysioChannelFusion(
            specs,
            2,
            3,
            attention_hidden_dim=3,
            refinement_hidden_dim=3,
            dropout=0.0,
        )
    constructor = _construct_with_replacement(base, component, replacement)
    with pytest.raises(ValueError, match="channel specs must match exactly"):
        constructor()


def test_forward_output_shapes_semantics_and_frozen_dataclass() -> None:
    """Expose complete time-preserving representation and diagnostics."""
    branch = _branch().eval()
    values, mask = _inputs()
    output = branch(values, mask, channel_names=[spec.name for spec in _specs()])

    assert isinstance(output, PhysiologicalEmotionBranchOutput)
    assert output.physio_sequence.shape == (2, 6, 4)
    assert output.physio_time_mask.shape == (2, 6)
    assert output.physio_time_mask.dtype == torch.bool
    assert output.channel_attention_weights.shape == (2, 6, 3)
    assert output.channel_coverage.shape == (2, 6, 1)
    assert output.channel_available_mask.shape == (2, 3)
    assert output.channel_available_mask.dtype == torch.bool
    assert output.channel_names == ("ecg_waveform", "bvp", "eda")
    assert output.physio_reliability.shape == (2, 1)
    assert output.reliability_correction.shape == (2, 1)
    assert output.quality_prior is None
    assert output.reliability_score_type == "learned_gate_score"
    assert torch.equal(output.sample_valid, torch.tensor([True, False]))
    assert bool(torch.isfinite(output.physio_sequence).all())
    assert bool(torch.isfinite(output.channel_attention_weights).all())
    assert bool(torch.isfinite(output.channel_coverage).all())
    assert bool(torch.isfinite(output.physio_reliability).all())
    with pytest.raises(FrozenInstanceError):
        output.reliability_score_type = "changed"  # type: ignore[misc]


def test_fixed_order_single_calls_and_direct_tensor_propagation() -> None:
    """Prove exact call order and object-identity propagation with hooks."""
    branch = _branch().eval()
    values, mask = _inputs()
    order: list[str] = []
    inputs: dict[str, tuple[tuple[object, ...], dict[str, object]]] = {}
    outputs: dict[str, object] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def pre_hook(
        name: str,
    ) -> Callable[[nn.Module, tuple[object, ...], dict[str, object]], None]:
        def capture(
            _module: nn.Module,
            args: tuple[object, ...],
            kwargs: dict[str, object],
        ) -> None:
            order.append(name)
            inputs[name] = (args, kwargs)

        return capture

    def post_hook(
        name: str,
    ) -> Callable[[nn.Module, tuple[object, ...], dict[str, object], object], None]:
        def capture(
            _module: nn.Module,
            _args: tuple[object, ...],
            _kwargs: dict[str, object],
            output: object,
        ) -> None:
            outputs[name] = output

        return capture

    for name in (
        "channel_embedding",
        "multiscale_conv",
        "channel_fusion",
        "residual_conv",
        "temporal_encoder",
        "reliability_estimator",
    ):
        component = getattr(branch, name)
        handles.append(
            component.register_forward_pre_hook(pre_hook(name), with_kwargs=True)
        )
        handles.append(
            component.register_forward_hook(post_hook(name), with_kwargs=True)
        )

    result = branch(
        values,
        mask,
        channel_names=[spec.name for spec in _specs()],
    )
    for handle in handles:
        handle.remove()

    assert order == [
        "channel_embedding",
        "multiscale_conv",
        "channel_fusion",
        "residual_conv",
        "temporal_encoder",
        "reliability_estimator",
    ]
    embedded = outputs["channel_embedding"]
    multiscale = outputs["multiscale_conv"]
    fused = outputs["channel_fusion"]
    residual = outputs["residual_conv"]
    temporal = outputs["temporal_encoder"]
    reliability = outputs["reliability_estimator"]
    assert isinstance(embedded, PhysioChannelEmbeddingOutput)
    assert isinstance(multiscale, MultiScalePhysioConvOutput)
    assert isinstance(fused, PhysioChannelFusionOutput)
    assert isinstance(residual, PhysioResidualConvOutput)
    assert isinstance(temporal, PhysioTemporalEncoderOutput)
    assert isinstance(reliability, PhysioReliabilityOutput)
    assert inputs["multiscale_conv"][0][0] is embedded.channel_features
    assert inputs["multiscale_conv"][0][1] is embedded.channel_time_mask
    assert (
        inputs["multiscale_conv"][1]["channel_names"]
        is embedded.channel_names
    )
    assert inputs["channel_fusion"][0][0] is multiscale.channel_features
    assert inputs["channel_fusion"][0][1] is multiscale.channel_time_mask
    assert (
        inputs["channel_fusion"][1]["channel_names"]
        is multiscale.channel_names
    )
    assert inputs["residual_conv"][0][0] is fused.physio_sequence
    assert inputs["residual_conv"][0][1] is fused.physio_time_mask
    assert inputs["temporal_encoder"][0][0] is residual.physio_sequence
    assert inputs["temporal_encoder"][0][1] is residual.physio_time_mask
    assert inputs["reliability_estimator"][0][0] is temporal.physio_sequence
    assert inputs["reliability_estimator"][0][1] is temporal.physio_time_mask
    assert inputs["reliability_estimator"][0][2] is fused.channel_coverage
    assert result.physio_sequence is temporal.physio_sequence
    assert result.physio_time_mask is temporal.physio_time_mask
    assert result.channel_attention_weights is fused.channel_attention_weights
    assert result.channel_coverage is fused.channel_coverage
    assert result.channel_available_mask is fused.channel_available_mask
    assert result.channel_names is fused.channel_names
    assert result.physio_reliability is reliability.physio_reliability
    assert result.reliability_correction is reliability.learned_correction
    assert result.quality_prior is reliability.quality_prior
    assert result.reliability_score_type is reliability.score_type
    assert result.sample_valid is reliability.sample_valid


def test_mask_coverage_and_attention_formulas() -> None:
    """Independently derive fusion validity, coverage, and attention sums."""
    branch = _branch().eval()
    values, mask = _inputs()
    output = branch(values, mask, channel_names=branch.channel_embedding.channel_names)

    expected_time_mask = mask.any(dim=2)
    expected_available = mask.any(dim=1)
    expected_coverage = mask.sum(dim=2, keepdim=True).to(values.dtype) / 3
    expected_weight_mask = mask
    assert torch.equal(output.physio_time_mask, expected_time_mask)
    assert torch.equal(output.channel_available_mask, expected_available)
    assert torch.equal(output.channel_coverage, expected_coverage)
    assert torch.equal(
        output.channel_attention_weights[~expected_weight_mask],
        torch.zeros_like(output.channel_attention_weights[~expected_weight_mask]),
    )
    assert torch.allclose(
        output.channel_attention_weights.sum(dim=2),
        expected_time_mask.to(values.dtype),
    )
    assert torch.equal(
        output.physio_sequence[~expected_time_mask],
        torch.zeros_like(output.physio_sequence[~expected_time_mask]),
    )


def test_coarse_masks_propagate_without_changing_input_masks() -> None:
    """Combine time/channel masks only inside the embedding contract."""
    branch = _branch().eval()
    values = torch.randn(2, 5, 3)
    valid = torch.ones(2, 5, 3, dtype=torch.bool)
    time_mask = torch.tensor(
        [[True, False, True, True, False], [True, True, True, True, True]]
    )
    channel_mask = torch.tensor([[True, False, True], [False, False, False]])
    valid_before = valid.clone()
    time_before = time_mask.clone()
    channel_before = channel_mask.clone()

    output = branch(
        values,
        valid,
        channel_names=branch.channel_embedding.channel_names,
        physio_time_mask=time_mask,
        physio_channel_mask=channel_mask,
    )
    effective = valid & time_mask.unsqueeze(2) & channel_mask.unsqueeze(1)

    assert torch.equal(output.physio_time_mask, effective.any(dim=2))
    assert torch.equal(output.channel_available_mask, effective.any(dim=1))
    assert torch.equal(valid, valid_before)
    assert torch.equal(time_mask, time_before)
    assert torch.equal(channel_mask, channel_before)


def test_padding_nan_inf_and_large_values_do_not_pollute_outputs() -> None:
    """Replace invalid placeholders without affecting any valid diagnostic."""
    branch = _branch().eval()
    values, mask = _inputs()
    baseline = branch(values, mask, channel_names=branch.channel_embedding.channel_names)
    changed = values.clone()
    invalid = ~mask
    changed[invalid] = 1e30
    invalid_indices = invalid.nonzero()
    changed[tuple(invalid_indices[0].tolist())] = float("nan")
    changed[tuple(invalid_indices[1].tolist())] = float("inf")
    actual = branch(changed, mask, channel_names=branch.channel_embedding.channel_names)

    assert torch.equal(actual.physio_time_mask, baseline.physio_time_mask)
    assert torch.equal(actual.channel_available_mask, baseline.channel_available_mask)
    assert torch.equal(actual.channel_coverage, baseline.channel_coverage)
    assert torch.allclose(actual.physio_sequence, baseline.physio_sequence)
    assert torch.allclose(
        actual.channel_attention_weights,
        baseline.channel_attention_weights,
    )
    assert torch.allclose(actual.physio_reliability, baseline.physio_reliability)


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf")])
def test_effective_valid_nonfinite_input_is_rejected(invalid_value: float) -> None:
    """Preserve the first component's strict valid-value contract."""
    branch = _branch().eval()
    values, mask = _valid_only_inputs()
    values[0, 1, 2] = invalid_value
    with pytest.raises(ValueError, match="effective-valid positions"):
        branch(values, mask, channel_names=branch.channel_embedding.channel_names)


def test_internal_gap_is_preserved_and_segments_do_not_cross() -> None:
    """Keep a fully unavailable time gap through every temporal stage."""
    branch = _branch().eval()
    values = torch.randn(1, 5, 3)
    mask = torch.ones(1, 5, 3, dtype=torch.bool)
    mask[:, 2] = False
    captured: dict[str, Tensor] = {}

    def temporal_pre_hook(
        _module: nn.Module,
        args: tuple[object, ...],
    ) -> None:
        assert isinstance(args[1], Tensor)
        captured["mask"] = args[1]

    handle = branch.temporal_encoder.register_forward_pre_hook(temporal_pre_hook)
    output = branch(values, mask, channel_names=branch.channel_embedding.channel_names)
    handle.remove()

    assert torch.equal(captured["mask"], torch.tensor([[True, True, False, True, True]]))
    assert torch.equal(output.physio_time_mask, captured["mask"])
    assert torch.equal(
        output.physio_sequence[:, 2],
        torch.zeros_like(output.physio_sequence[:, 2]),
    )


def test_whole_missing_channel_has_zero_attention_and_other_channels_work() -> None:
    """Keep one entirely missing channel unavailable without harming others."""
    branch = _branch().eval()
    values = torch.randn(2, 5, 3)
    mask = torch.ones(2, 5, 3, dtype=torch.bool)
    mask[:, :, 1] = False
    output = branch(values, mask, channel_names=branch.channel_embedding.channel_names)

    assert torch.equal(
        output.channel_available_mask,
        torch.tensor([[True, False, True], [True, False, True]]),
    )
    assert torch.equal(
        output.channel_attention_weights[:, :, 1],
        torch.zeros_like(output.channel_attention_weights[:, :, 1]),
    )
    assert torch.allclose(
        output.channel_attention_weights[:, :, [0, 2]].sum(dim=2),
        torch.ones(2, 5),
    )
    assert output.sample_valid.all()


def test_fully_missing_sample_is_finite_and_exact_zero() -> None:
    """Preserve native fully missing behavior through all six modules."""
    branch = _branch(quality_feature_dim=2).eval()
    values = torch.full((2, 5, 3), float("nan"))
    mask = torch.zeros(2, 5, 3, dtype=torch.bool)
    quality = torch.tensor([[0.2, 0.8], [0.6, 0.4]])
    prior = torch.tensor([[0.9], [0.1]])
    output = branch(
        values,
        mask,
        channel_names=branch.channel_embedding.channel_names,
        physio_quality_features=quality,
        physio_quality_prior=prior,
    )

    assert not output.sample_valid.any()
    assert not output.physio_time_mask.any()
    assert not output.channel_available_mask.any()
    assert torch.equal(
        output.physio_sequence,
        torch.zeros_like(output.physio_sequence),
    )
    assert torch.equal(
        output.channel_attention_weights,
        torch.zeros_like(output.channel_attention_weights),
    )
    assert torch.equal(output.channel_coverage, torch.zeros_like(output.channel_coverage))
    assert torch.equal(
        output.physio_reliability,
        torch.zeros_like(output.physio_reliability),
    )
    assert torch.equal(
        output.reliability_correction,
        torch.zeros_like(output.reliability_correction),
    )
    assert output.quality_prior is prior
    assert output.reliability_score_type == "quality_adjusted_reliability"


def test_combined_partial_channel_gap_and_fully_missing_batch() -> None:
    """Exercise all four missingness patterns together without batch coupling."""
    branch = _branch().eval()
    torch.manual_seed(1003)
    values = torch.randn(4, 6, 3)
    mask = torch.ones(4, 6, 3, dtype=torch.bool)
    mask[0, 1, 1] = False
    mask[0, 4, 0] = False
    mask[1, :, 1] = False
    mask[2, 2:4, :] = False
    mask[3, :, :] = False
    values_with_padding = values.clone()
    values_with_padding[~mask] = float("nan")
    names = branch.channel_embedding.channel_names

    combined = branch(values_with_padding, mask, channel_names=names)
    without_missing_sample = branch(
        values_with_padding[:3],
        mask[:3],
        channel_names=names,
    )

    assert torch.allclose(
        combined.physio_sequence[:3],
        without_missing_sample.physio_sequence,
    )
    assert torch.allclose(
        combined.channel_attention_weights[:3],
        without_missing_sample.channel_attention_weights,
    )
    assert torch.equal(
        combined.physio_time_mask[:3],
        without_missing_sample.physio_time_mask,
    )
    assert torch.equal(
        combined.channel_attention_weights[1, :, 1],
        torch.zeros(6),
    )
    assert torch.equal(
        combined.physio_time_mask[2],
        torch.tensor([True, True, False, False, True, True]),
    )
    assert torch.equal(
        combined.channel_coverage[2, 2:4],
        torch.zeros_like(combined.channel_coverage[2, 2:4]),
    )
    assert torch.equal(
        combined.channel_attention_weights[2, 2:4],
        torch.zeros_like(combined.channel_attention_weights[2, 2:4]),
    )
    assert torch.equal(
        combined.physio_sequence[2, 2:4],
        torch.zeros_like(combined.physio_sequence[2, 2:4]),
    )
    assert not combined.sample_valid[3]
    assert torch.equal(
        combined.physio_sequence[3],
        torch.zeros_like(combined.physio_sequence[3]),
    )
    assert torch.equal(
        combined.physio_reliability[3],
        torch.zeros_like(combined.physio_reliability[3]),
    )


def test_quality_features_route_only_to_reliability() -> None:
    """Prove observable quality features do not alter representations."""
    branch = _branch(quality_feature_dim=2).eval()
    _set_nonzero_reliability_head(branch)
    values, mask = _valid_only_inputs()
    quality_a = torch.tensor([[0.1, 0.9], [0.2, 0.8]])
    quality_b = torch.tensor([[0.9, 0.1], [0.8, 0.2]])
    quality_a_before = quality_a.clone()
    output_a = branch(
        values,
        mask,
        channel_names=branch.channel_embedding.channel_names,
        physio_quality_features=quality_a,
    )
    output_b = branch(
        values,
        mask,
        channel_names=branch.channel_embedding.channel_names,
        physio_quality_features=quality_b,
    )

    assert torch.equal(output_a.physio_sequence, output_b.physio_sequence)
    assert torch.equal(
        output_a.channel_attention_weights,
        output_b.channel_attention_weights,
    )
    assert torch.equal(output_a.channel_coverage, output_b.channel_coverage)
    assert torch.equal(output_a.physio_time_mask, output_b.physio_time_mask)
    assert not torch.allclose(
        output_a.physio_reliability,
        output_b.physio_reliability,
    )
    assert torch.equal(quality_a, quality_a_before)


def test_prior_routes_only_to_final_reliability_formula() -> None:
    """Keep correction and representations independent of the supplied prior."""
    branch = _branch().eval()
    _set_nonzero_reliability_head(branch)
    values, mask = _valid_only_inputs()
    prior_low = torch.full((2, 1), 0.2)
    prior_high = torch.full((2, 1), 0.8)
    output_low = branch(
        values,
        mask,
        channel_names=branch.channel_embedding.channel_names,
        physio_quality_prior=prior_low,
    )
    output_high = branch(
        values,
        mask,
        channel_names=branch.channel_embedding.channel_names,
        physio_quality_prior=prior_high,
    )

    assert output_low.quality_prior is prior_low
    assert output_high.quality_prior is prior_high
    assert torch.equal(output_low.physio_sequence, output_high.physio_sequence)
    assert torch.equal(
        output_low.channel_attention_weights,
        output_high.channel_attention_weights,
    )
    assert torch.equal(
        output_low.reliability_correction,
        output_high.reliability_correction,
    )
    assert torch.all(output_low.physio_reliability < output_high.physio_reliability)
    assert output_low.reliability_score_type == "quality_adjusted_reliability"


def test_no_quality_observation_or_prior_is_synthesized() -> None:
    """Use learned gate semantics when optional caller evidence is absent."""
    branch = _branch(quality_feature_dim=2).eval()
    values, mask = _valid_only_inputs()
    output = branch(values, mask, channel_names=branch.channel_embedding.channel_names)

    assert output.quality_prior is None
    assert output.reliability_score_type == "learned_gate_score"
    assert torch.equal(
        output.physio_reliability,
        torch.full_like(output.physio_reliability, 0.5),
    )


@pytest.mark.parametrize(
    ("quality", "prior", "message"),
    [
        (torch.ones(3, 2), None, "physio_quality_features batch size"),
        (None, torch.ones(3, 1), "physio_quality_prior batch size"),
    ],
)
def test_branch_rejects_optional_batch_broadcast(
    quality: Tensor | None,
    prior: Tensor | None,
    message: str,
) -> None:
    """Reject optional inputs with a different batch before child execution."""
    branch = _branch(quality_feature_dim=2)
    values, mask = _valid_only_inputs()
    with pytest.raises(ValueError, match=message):
        branch(
            values,
            mask,
            channel_names=branch.channel_embedding.channel_names,
            physio_quality_features=quality,
            physio_quality_prior=prior,
        )


@pytest.mark.parametrize(
    ("channel_names", "exception", "message"),
    [
        ("ecg_waveform", TypeError, "non-string Sequence"),
        (("eda", "bvp", "ecg_waveform"), ValueError, "order"),
        (("ecg_waveform", "bvp"), ValueError, "length"),
    ],
)
def test_channel_name_contract_is_strict(
    channel_names: object,
    exception: type[Exception],
    message: str,
) -> None:
    """Reject string, wrong-length, and reordered channel declarations."""
    branch = _branch()
    values, mask = _valid_only_inputs()
    with pytest.raises(exception, match=message):
        branch(
            values,
            mask,
            channel_names=channel_names,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("component_name", "expected_output_name"),
    [
        ("channel_embedding", "PhysioChannelEmbeddingOutput"),
        ("multiscale_conv", "MultiScalePhysioConvOutput"),
        ("channel_fusion", "PhysioChannelFusionOutput"),
        ("residual_conv", "PhysioResidualConvOutput"),
        ("temporal_encoder", "PhysioTemporalEncoderOutput"),
        ("reliability_estimator", "PhysioReliabilityOutput"),
    ],
)
def test_wrong_child_output_type_is_rejected_before_attribute_access(
    monkeypatch: pytest.MonkeyPatch,
    component_name: str,
    expected_output_name: str,
) -> None:
    """Name the failing child and expected type for every integration boundary."""
    branch = _branch().eval()
    component = getattr(branch, component_name)
    monkeypatch.setattr(component, "forward", lambda *args, **kwargs: object())
    values, mask = _valid_only_inputs()

    with pytest.raises(
        RuntimeError,
        match=rf"{type(component).__name__} returned object; expected "
        rf"{expected_output_name}",
    ):
        branch(values, mask, channel_names=branch.channel_embedding.channel_names)


@pytest.mark.parametrize(
    ("component_name", "field_name"),
    [
        ("channel_embedding", "sample_valid"),
        ("multiscale_conv", "channel_time_mask"),
        ("multiscale_conv", "sample_valid"),
        ("channel_fusion", "channel_coverage"),
        ("channel_fusion", "sample_valid"),
        ("residual_conv", "physio_time_mask"),
        ("residual_conv", "sample_valid"),
        ("temporal_encoder", "physio_time_mask"),
        ("temporal_encoder", "sample_valid"),
        ("reliability_estimator", "sample_valid"),
    ],
)
def test_contradictory_child_contract_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    component_name: str,
    field_name: str,
) -> None:
    """Reject rather than silently repair one contradiction from every child."""
    branch = _branch().eval()
    component = getattr(branch, component_name)
    original_forward = component.forward

    def broken(*args: object, **kwargs: object) -> object:
        output = original_forward(*args, **kwargs)
        current = getattr(output, field_name)
        if field_name == "channel_coverage":
            replacement = current + 0.125
        else:
            replacement = ~current
        return replace(output, **{field_name: replacement})

    monkeypatch.setattr(component, "forward", broken)
    values, mask = _valid_only_inputs()
    with pytest.raises(RuntimeError, match=type(component).__name__):
        branch(values, mask, channel_names=branch.channel_embedding.channel_names)


@pytest.mark.parametrize(
    ("component_name", "field_name"),
    [
        ("channel_embedding", "channel_features"),
        ("multiscale_conv", "channel_features"),
        ("channel_fusion", "physio_sequence"),
        ("residual_conv", "physio_sequence"),
        ("temporal_encoder", "physio_sequence"),
        ("reliability_estimator", "physio_reliability"),
    ],
)
def test_nonfinite_child_output_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    component_name: str,
    field_name: str,
) -> None:
    """Reject non-finite public output at every component boundary."""
    branch = _branch().eval()
    component = getattr(branch, component_name)
    original_forward = component.forward

    def broken(*args: object, **kwargs: object) -> object:
        output = original_forward(*args, **kwargs)
        current = getattr(output, field_name)
        replacement = current.clone()
        replacement.reshape(-1)[0] = float("nan")
        return replace(output, **{field_name: replacement})

    monkeypatch.setattr(component, "forward", broken)
    values, mask = _valid_only_inputs()
    with pytest.raises(RuntimeError, match=type(component).__name__):
        branch(values, mask, channel_names=branch.channel_embedding.channel_names)


def test_reliability_score_type_and_prior_identity_are_enforced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a child that relabels a prior-backed score or clones its prior."""
    branch = _branch().eval()
    original_forward = branch.reliability_estimator.forward

    def broken(*args: object, **kwargs: object) -> PhysioReliabilityOutput:
        output = original_forward(*args, **kwargs)
        assert output.quality_prior is not None
        return replace(
            output,
            quality_prior=output.quality_prior.clone(),
            score_type="learned_gate_score",
        )

    monkeypatch.setattr(branch.reliability_estimator, "forward", broken)
    values, mask = _valid_only_inputs()
    prior = torch.full((2, 1), 0.7)
    with pytest.raises(RuntimeError, match="score_type|quality prior"):
        branch(
            values,
            mask,
            channel_names=branch.channel_embedding.channel_names,
            physio_quality_prior=prior,
        )


def test_all_components_follow_train_and_eval_modes() -> None:
    """Use ordinary Module mode propagation without a branch override."""
    branch = _branch(dropout=0.2)
    components = (
        branch.channel_embedding,
        branch.multiscale_conv,
        branch.channel_fusion,
        branch.residual_conv,
        branch.temporal_encoder,
        branch.reliability_estimator,
    )

    returned = branch.train()
    assert returned is branch
    assert all(component.training for component in components)
    branch.eval()
    assert not any(component.training for component in components)
    assert "train" not in PhysiologicalEmotionBranch.__dict__


def test_forward_does_not_create_or_replace_registered_state() -> None:
    """Keep module and parameter registration fixed across forward calls."""
    branch = _branch().eval()
    values, mask = _valid_only_inputs()
    module_ids_before = {
        name: id(module) for name, module in branch.named_modules()
    }
    parameter_ids_before = {
        name: id(parameter) for name, parameter in branch.named_parameters()
    }
    state_keys_before = tuple(branch.state_dict())

    branch(values, mask, channel_names=branch.channel_embedding.channel_names)

    assert {
        name: id(module) for name, module in branch.named_modules()
    } == module_ids_before
    assert {
        name: id(parameter) for name, parameter in branch.named_parameters()
    } == parameter_ids_before
    assert tuple(branch.state_dict()) == state_keys_before


def test_eval_is_deterministic_and_train_dropout_changes_valid_output() -> None:
    """Keep eval deterministic while permitting train-time representation dropout."""
    branch = _branch(dropout=0.5)
    values, mask = _valid_only_inputs()
    names = branch.channel_embedding.channel_names
    branch.eval()
    eval_a = branch(values, mask, channel_names=names)
    eval_b = branch(values, mask, channel_names=names)
    assert torch.equal(eval_a.physio_sequence, eval_b.physio_sequence)
    assert torch.equal(
        eval_a.channel_attention_weights,
        eval_b.channel_attention_weights,
    )

    branch.train()
    train_a = branch(values, mask, channel_names=names)
    train_b = branch(values, mask, channel_names=names)
    assert not torch.equal(train_a.physio_sequence, train_b.physio_sequence)
    assert torch.equal(train_a.physio_time_mask, train_b.physio_time_mask)
    assert torch.equal(train_a.channel_coverage, train_b.channel_coverage)
    assert torch.equal(train_a.sample_valid, train_b.sample_valid)
    assert torch.equal(train_a.physio_time_mask, eval_a.physio_time_mask)
    assert torch.equal(train_a.channel_coverage, eval_a.channel_coverage)
    assert torch.equal(train_a.sample_valid, eval_a.sample_valid)
    assert train_a.reliability_score_type == eval_a.reliability_score_type


def test_initial_end_to_end_gradients_match_zero_head_math() -> None:
    """Reach representation modules and reliability head on the first step."""
    branch = _branch(quality_feature_dim=2).eval()
    values, mask = _valid_only_inputs()
    values = values.requires_grad_()
    quality = torch.randn(2, 2, requires_grad=True)
    output = branch(
        values,
        mask,
        channel_names=branch.channel_embedding.channel_names,
        physio_quality_features=quality,
    )
    loss = (
        output.physio_sequence.square().sum()
        + output.channel_attention_weights.square().sum()
        + output.physio_reliability.sum()
        + output.reliability_correction.sum()
    )
    loss.backward()

    _assert_finite_nonzero(values.grad)
    for stem in branch.channel_embedding.channel_stems:
        _assert_finite_nonzero(stem[0].weight.grad)
    assert branch.channel_embedding.channel_identity_embedding is not None
    _assert_finite_nonzero(branch.channel_embedding.channel_identity_embedding.grad)
    for block in branch.multiscale_conv.channel_blocks:
        for scale in block.scale_branches:
            _assert_finite_nonzero(scale.convolution.weight.grad)
        _assert_finite_nonzero(block.fusion[1].weight.grad)
    _assert_finite_nonzero(branch.multiscale_conv.residual_scale.grad)
    for projector in branch.channel_fusion.channel_projectors:
        _assert_finite_nonzero(projector[1].weight.grad)
    _assert_finite_nonzero(branch.channel_fusion.attention_scorer[1].weight.grad)
    _assert_finite_nonzero(branch.channel_fusion.attention_scorer[-1].weight.grad)
    _assert_finite_nonzero(branch.channel_fusion.refinement[1].weight.grad)
    _assert_finite_nonzero(branch.channel_fusion.refinement[-1].weight.grad)
    _assert_finite_nonzero(branch.channel_fusion.residual_scale.grad)
    for layer in branch.residual_conv.layers:
        _assert_finite_nonzero(layer.convolution.weight.grad)
        _assert_finite_nonzero(layer.projection.weight.grad)
    _assert_finite_nonzero(branch.residual_conv.residual_scales.grad)
    _assert_finite_nonzero(branch.temporal_encoder.input_projection.weight.grad)
    _assert_finite_nonzero(branch.temporal_encoder.recurrent.weight_ih_l0.grad)
    _assert_finite_nonzero(branch.temporal_encoder.recurrent.weight_hh_l0.grad)
    assert isinstance(branch.temporal_encoder.output_normalization, nn.LayerNorm)
    _assert_finite_nonzero(
        branch.temporal_encoder.output_normalization.weight.grad
    )
    _assert_finite_nonzero(branch.reliability_estimator.output_layer.weight.grad)
    assert branch.reliability_estimator.quality_projection is not None
    _assert_zero_or_none(
        branch.reliability_estimator.quality_projection[1].weight.grad
    )
    _assert_zero_or_none(quality.grad)


def test_nonzero_reliability_head_opens_full_quality_context_gradients() -> None:
    """Reach sequence, coverage, quality projection, and quality input."""
    branch = _branch(quality_feature_dim=2).eval()
    _set_nonzero_reliability_head(branch)
    values, mask = _valid_only_inputs()
    values = values.requires_grad_()
    quality = torch.randn(2, 2, requires_grad=True)
    output = branch(
        values,
        mask,
        channel_names=branch.channel_embedding.channel_names,
        physio_quality_features=quality,
    )
    output.physio_reliability.sum().backward()

    _assert_finite_nonzero(values.grad)
    _assert_finite_nonzero(
        branch.reliability_estimator.base_context_network[1].weight.grad
    )
    assert branch.reliability_estimator.quality_projection is not None
    _assert_finite_nonzero(
        branch.reliability_estimator.quality_projection[1].weight.grad
    )
    _assert_finite_nonzero(quality.grad)


def test_invalid_input_positions_have_zero_gradient() -> None:
    """Prevent missing raw values from receiving task gradient."""
    branch = _branch().eval()
    values, mask = _inputs()
    values = values.requires_grad_()
    output = branch(values, mask, channel_names=branch.channel_embedding.channel_names)
    (
        output.physio_sequence.sum()
        + output.channel_attention_weights.sum()
        + output.physio_reliability.sum()
    ).backward()

    assert values.grad is not None
    assert torch.equal(values.grad[~mask], torch.zeros_like(values.grad[~mask]))
    assert bool(torch.isfinite(values.grad[mask]).all())
    assert bool(values.grad[mask].abs().sum() > 0)


def test_entire_missing_channel_has_zero_dedicated_parameter_gradients() -> None:
    """Block gradients to one channel's embedding, conv, and fusion projector."""
    branch = _branch().eval()
    values = torch.randn(2, 6, 3, requires_grad=True)
    mask = torch.ones(2, 6, 3, dtype=torch.bool)
    mask[:, :, 1] = False
    output = branch(values, mask, channel_names=branch.channel_embedding.channel_names)
    (
        output.physio_sequence.square().sum()
        + output.channel_attention_weights.square().sum()
    ).backward()

    _assert_zero_or_none(branch.channel_embedding.channel_stems[1][0].weight.grad)
    assert branch.channel_embedding.channel_identity_embedding is not None
    identity_gradient = branch.channel_embedding.channel_identity_embedding.grad
    assert identity_gradient is not None
    assert torch.equal(identity_gradient[1], torch.zeros_like(identity_gradient[1]))
    for scale in branch.multiscale_conv.channel_blocks[1].scale_branches:
        _assert_zero_or_none(scale.convolution.weight.grad)
    _assert_zero_or_none(
        branch.multiscale_conv.channel_blocks[1].fusion[1].weight.grad
    )
    _assert_zero_or_none(
        branch.channel_fusion.channel_projectors[1][1].weight.grad
    )
    _assert_finite_nonzero(branch.channel_embedding.channel_stems[0][0].weight.grad)
    _assert_finite_nonzero(
        branch.multiscale_conv.channel_blocks[0].scale_branches[0].convolution.weight.grad
    )
    _assert_finite_nonzero(
        branch.channel_fusion.channel_projectors[0][1].weight.grad
    )


def test_fully_missing_backward_is_finite_and_zero() -> None:
    """Retain an autograd-safe zero graph for a fully missing batch."""
    branch = _branch(quality_feature_dim=2).eval()
    values = torch.randn(2, 4, 3, requires_grad=True)
    mask = torch.zeros(2, 4, 3, dtype=torch.bool)
    quality = torch.randn(2, 2, requires_grad=True)
    output = branch(
        values,
        mask,
        channel_names=branch.channel_embedding.channel_names,
        physio_quality_features=quality,
    )
    loss = (
        output.physio_sequence.sum()
        + output.channel_attention_weights.sum()
        + output.physio_reliability.sum()
        + output.reliability_correction.sum()
    )
    loss.backward()

    _assert_zero_or_none(values.grad)
    _assert_zero_or_none(quality.grad)
    for parameter in branch.parameters():
        _assert_zero_or_none(parameter.grad)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_core_path_preserves_floating_dtype(dtype: torch.dtype) -> None:
    """Run the assembled CPU path in both supported floating precisions."""
    branch = _branch(dtype=dtype).eval()
    values, mask = _valid_only_inputs(dtype=dtype)
    output = branch(values, mask, channel_names=branch.channel_embedding.channel_names)

    assert output.physio_sequence.dtype == dtype
    assert output.channel_attention_weights.dtype == dtype
    assert output.channel_coverage.dtype == dtype
    assert output.physio_reliability.dtype == dtype
    assert bool(torch.isfinite(output.physio_sequence).all())


def test_state_dict_contains_all_components_and_round_trips() -> None:
    """Save every component and reproduce exact eval outputs."""
    branch = _branch(quality_feature_dim=2).eval()
    values, mask = _valid_only_inputs()
    quality = torch.tensor([[0.2, 0.7], [0.8, 0.1]])
    prior = torch.tensor([[0.4], [0.9]])
    expected = branch(
        values,
        mask,
        channel_names=branch.channel_embedding.channel_names,
        physio_quality_features=quality,
        physio_quality_prior=prior,
    )
    state = copy.deepcopy(branch.state_dict())
    prefixes = {key.split(".", 1)[0] for key in state}
    assert prefixes == {
        "channel_embedding",
        "multiscale_conv",
        "channel_fusion",
        "residual_conv",
        "temporal_encoder",
        "reliability_estimator",
    }

    restored = _branch(quality_feature_dim=2).eval()
    restored.load_state_dict(state, strict=True)
    actual = restored(
        values,
        mask,
        channel_names=restored.channel_embedding.channel_names,
        physio_quality_features=quality,
        physio_quality_prior=prior,
    )
    assert torch.equal(actual.physio_sequence, expected.physio_sequence)
    assert torch.equal(
        actual.channel_attention_weights,
        expected.channel_attention_weights,
    )
    assert torch.equal(actual.channel_coverage, expected.channel_coverage)
    assert torch.equal(actual.physio_reliability, expected.physio_reliability)
    assert torch.equal(
        actual.reliability_correction,
        expected.reliability_correction,
    )


@pytest.mark.parametrize(
    ("extra_state_key", "field", "replacement"),
    [
        ("channel_embedding._extra_state", "channel_specs", (("wrong",),)),
        ("multiscale_conv._extra_state", "scales", ((5, 1),)),
        ("channel_fusion._extra_state", "fusion_dim", 99),
        ("temporal_encoder._extra_state", "recurrent_type", "lstm"),
        ("temporal_encoder._extra_state", "bidirectional", False),
        (
            "temporal_encoder._extra_state",
            "segment_policy",
            "cross_missing_gaps",
        ),
        (
            "reliability_estimator._extra_state",
            "score_policy_version",
            "different_policy",
        ),
    ],
)
def test_child_checkpoint_configuration_mismatch_remains_strict(
    extra_state_key: str,
    field: str,
    replacement: object,
) -> None:
    """Delegate semantic checkpoint validation to every relevant child."""
    source = _branch()
    target = _branch()
    state = copy.deepcopy(source.state_dict())
    extra = dict(state[extra_state_key])
    extra[field] = replacement
    state[extra_state_key] = extra
    before = copy.deepcopy(target.state_dict()[extra_state_key])

    with pytest.raises(RuntimeError, match="configuration|architecture"):
        target.load_state_dict(state, strict=True)
    assert target.state_dict()[extra_state_key] == before


def test_state_contains_no_runtime_inputs_metadata_or_paths() -> None:
    """Keep checkpoint state limited to parameters and child configuration."""
    branch = _branch(quality_feature_dim=2)
    values, mask = _valid_only_inputs()
    quality = torch.randn(2, 2)
    prior = torch.tensor([[0.2], [0.8]])
    branch(
        values,
        mask,
        channel_names=branch.channel_embedding.channel_names,
        physio_quality_features=quality,
        physio_quality_prior=prior,
    )
    state = branch.state_dict()
    forbidden_key_fragments = (
        "physio_input",
        "mask",
        "quality_features",
        "quality_prior",
        "segment_metadata",
        "path",
    )
    for key in state:
        assert not any(fragment in key for fragment in forbidden_key_fragments)
    for value in state.values():
        if isinstance(value, str):
            assert ":\\" not in value


def test_inputs_remain_unchanged() -> None:
    """Never mutate values, masks, optional quality evidence, or prior."""
    branch = _branch(quality_feature_dim=2).eval()
    values, mask = _inputs()
    quality = torch.randn(2, 2)
    prior = torch.tensor([[0.3], [0.7]])
    snapshots = tuple(
        tensor.clone() for tensor in (values, mask, quality, prior)
    )

    branch(
        values,
        mask,
        channel_names=branch.channel_embedding.channel_names,
        physio_quality_features=quality,
        physio_quality_prior=prior,
    )

    for actual, expected in zip((values, mask, quality, prior), snapshots, strict=True):
        assert torch.equal(actual, expected)


def test_public_api_docstrings_cover_shapes_masks_and_missing_behavior() -> None:
    """Document all public tensor contracts and fully missing semantics."""
    class_doc = inspect.getdoc(PhysiologicalEmotionBranch)
    output_doc = inspect.getdoc(PhysiologicalEmotionBranchOutput)
    forward_doc = inspect.getdoc(PhysiologicalEmotionBranch.forward)
    assert class_doc is not None
    assert output_doc is not None
    assert forward_doc is not None
    combined = " ".join((class_doc, output_doc, forward_doc))
    for token in (
        "[B, T, C]",
        "[B, T, temporal_dim]",
        "[B, T]",
        "[B, T, 1]",
        "[B, 1]",
        "[B]",
        "True=valid",
        "Fully missing",
        "learned physiology gate score",
    ):
        assert token in combined


def test_source_scope_has_no_later_stage_or_forbidden_business_symbols() -> None:
    """Keep Stage 10A limited to composition and representation output."""
    source = inspect.getsource(
        __import__(
            "emotion_model.physiology.physiology_branch",
            fromlist=["unused"],
        )
    )
    tree = ast.parse(source)
    public_classes = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_")
    }
    assert public_classes == {
        "PhysiologicalEmotionBranch",
        "PhysiologicalEmotionBranchOutput",
    }
    forbidden = (
        "PhysioEmotionClassifier",
        "temporal_attention_pool",
        "DataLoader",
        "Dataset",
        "collate",
        "participant_split",
        "optimizer",
        "cross_modal",
        "medical_diagnosis",
        "K_EmoCon",
        "clean_speech",
        "reconstruct_waveform",
        "denoise_output",
        "noise_subtraction",
        "speech_enhancement",
    )
    for token in forbidden:
        assert token not in source
