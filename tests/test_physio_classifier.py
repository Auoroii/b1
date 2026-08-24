"""CPU tests for physiology-only emotion classification."""

from __future__ import annotations

import ast
import copy
import inspect
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace
from typing import Any

import pytest
import torch
from torch import Tensor, nn

import emotion_model.physiology.physio_classifier as classifier_module
from emotion_model.common import derive_quadrant_probabilities
from emotion_model.multimodal import (
    class_weighted_cross_entropy,
    multiclass_focal_loss,
)
from emotion_model.physiology import (
    MultiScalePhysioConv,
    PhysioChannelEmbedding,
    PhysioChannelFusion,
    PhysioChannelSpec,
    PhysioEmotionClassifier,
    PhysioEmotionClassifierOutput,
    PhysiologicalEmotionBranch,
    PhysiologicalEmotionBranchOutput,
    PhysioReliabilityEstimator,
    PhysioResidualConvBlock,
    PhysioSignalKind,
    PhysioTemporalEncoder,
)

PHYSIO_DIM = 4
QUALITY_DIM = 2


def _specs() -> tuple[PhysioChannelSpec, ...]:
    """Return explicit ordered channel semantics."""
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


def _make_branch(
    *,
    with_quality: bool = False,
    dropout: float = 0.0,
    temporal_dim: int = PHYSIO_DIM,
    bidirectional: bool = True,
) -> PhysiologicalEmotionBranch:
    """Build a compact complete physiology branch."""
    torch.manual_seed(1101)
    specs = _specs()
    quality_dim = QUALITY_DIM if with_quality else None
    return PhysiologicalEmotionBranch(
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
            temporal_dim,
            num_layers=1,
            bidirectional=bidirectional,
            dropout=dropout,
        ),
        PhysioReliabilityEstimator(
            temporal_dim,
            quality_feature_dim=quality_dim,
            hidden_dim=max(temporal_dim, 2),
            dropout=dropout,
        ),
    )


def _make_classifier(
    *,
    with_quality: bool = False,
    dropout: float = 0.0,
    classifier_hidden_dim: int | None = 5,
    independent_quadrant: bool = False,
    temporal_dim: int = PHYSIO_DIM,
    bidirectional: bool = True,
) -> PhysioEmotionClassifier:
    """Build a compact physiology classifier."""
    return PhysioEmotionClassifier(
        _make_branch(
            with_quality=with_quality,
            dropout=dropout,
            temporal_dim=temporal_dim,
            bidirectional=bidirectional,
        ),
        temporal_dim,
        classifier_hidden_dim=classifier_hidden_dim,
        dropout=dropout,
        enable_independent_quadrant_head=independent_quadrant,
    )


def _mixed_inputs(
    *,
    dtype: torch.dtype = torch.float32,
    padding_value: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Return one valid sample and one fully missing sample."""
    torch.manual_seed(1102)
    values = torch.randn(2, 6, 3, dtype=dtype)
    mask = torch.ones(2, 6, 3, dtype=torch.bool)
    mask[0, 1, 1] = False
    mask[0, 3, :] = False
    mask[1, :, :] = False
    values = torch.where(mask, values, torch.full_like(values, padding_value))
    return values, mask


def _valid_inputs(
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor]:
    """Return a nontrivial fully valid batch."""
    torch.manual_seed(1103)
    return (
        torch.randn(3, 6, 3, dtype=dtype),
        torch.ones(3, 6, 3, dtype=torch.bool),
    )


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


def _set_nonzero_reliability_head(classifier: PhysioEmotionClassifier) -> None:
    """Open the branch reliability context path for routing tests."""
    estimator = classifier.physiology_branch.reliability_estimator
    with torch.no_grad():
        estimator.output_layer.weight.copy_(
            torch.linspace(-0.4, 0.5, estimator.hidden_dim).reshape(1, -1)
        )
        estimator.output_layer.bias.fill_(0.1)


def _classification_loss(
    output: PhysioEmotionClassifierOutput,
    *,
    ignore_index: int = -100,
) -> Tensor:
    """Compute the default arousal plus valence classification loss."""
    arousal_target = torch.tensor([1, ignore_index], dtype=torch.long)
    valence_target = torch.tensor([0, ignore_index], dtype=torch.long)
    return class_weighted_cross_entropy(
        output.arousal_logits,
        arousal_target,
        ignore_index=ignore_index,
    ) + class_weighted_cross_entropy(
        output.valence_logits,
        valence_target,
        ignore_index=ignore_index,
    )


class _FirstCoordinateScorer(nn.Module):
    """Return the first hidden coordinate as controlled temporal logits."""

    def forward(self, sequence: Tensor) -> Tensor:
        """Map ``[B,T,H]`` to ``[B,T,1]``."""
        return sequence[..., :1]


def test_constructor_registers_eager_default_components() -> None:
    """Register branch, learned pooling, trunk, and two binary heads eagerly."""
    branch = _make_branch()
    classifier = PhysioEmotionClassifier(branch, PHYSIO_DIM)

    assert classifier.physiology_branch is branch
    assert classifier.classifier_hidden_dim == PHYSIO_DIM
    assert classifier.quadrant_head is None
    assert set(dict(classifier.named_children())) == {
        "physiology_branch",
        "_temporal_attention_pooling",
        "classifier_trunk",
        "arousal_head",
        "valence_head",
    }
    assert not any(
        isinstance(module, nn.LazyLinear) for module in classifier.modules()
    )
    assert not any(
        isinstance(module, nn.modules.batchnorm._BatchNorm)
        for module in classifier.modules()
    )
    assert not any(
        name.startswith("quadrant_head.") for name in classifier.state_dict()
    )


def test_independent_quadrant_head_is_explicit_and_registered() -> None:
    """Create an independent four-class head only when explicitly enabled."""
    classifier = _make_classifier(independent_quadrant=True)

    assert isinstance(classifier.quadrant_head, nn.Linear)
    assert classifier.quadrant_head.out_features == 4
    assert any(
        name.startswith("quadrant_head.") for name in classifier.state_dict()
    )


def test_arousal_and_valence_heads_have_independent_storage() -> None:
    """Keep the two binary tasks' final parameters completely independent."""
    classifier = _make_classifier()

    assert classifier.arousal_head is not classifier.valence_head
    assert classifier.arousal_head.weight is not classifier.valence_head.weight
    assert classifier.arousal_head.bias is not classifier.valence_head.bias
    assert (
        classifier.arousal_head.weight.data_ptr()
        != classifier.valence_head.weight.data_ptr()
    )
    assert (
        classifier.arousal_head.bias.data_ptr()
        != classifier.valence_head.bias.data_ptr()
    )


@pytest.mark.parametrize(
    ("keyword", "value", "exception", "message"),
    [
        ("physio_hidden_dim", 0, ValueError, "physio_hidden_dim"),
        ("physio_hidden_dim", True, TypeError, "physio_hidden_dim"),
        ("classifier_hidden_dim", 0, ValueError, "classifier_hidden_dim"),
        ("classifier_hidden_dim", 2.5, TypeError, "classifier_hidden_dim"),
        ("dropout", -0.1, ValueError, "dropout"),
        ("dropout", 1.0, ValueError, "dropout"),
        ("dropout", float("nan"), ValueError, "dropout"),
        ("dropout", True, TypeError, "dropout"),
        (
            "enable_independent_quadrant_head",
            1,
            TypeError,
            "enable_independent_quadrant_head",
        ),
    ],
)
def test_constructor_rejects_invalid_configuration(
    keyword: str,
    value: object,
    exception: type[Exception],
    message: str,
) -> None:
    """Reject invalid dimensions, dropout, and quadrant configuration."""
    arguments: dict[str, Any] = {
        "physiology_branch": _make_branch(),
        "physio_hidden_dim": PHYSIO_DIM,
    }
    arguments[keyword] = value
    with pytest.raises(exception, match=message):
        PhysioEmotionClassifier(**arguments)


def test_constructor_rejects_wrong_branch_type_and_dimension() -> None:
    """Require the exact branch type and its public temporal dimension."""
    with pytest.raises(TypeError, match="PhysiologicalEmotionBranch"):
        PhysioEmotionClassifier(nn.Identity(), PHYSIO_DIM)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must match"):
        PhysioEmotionClassifier(_make_branch(), PHYSIO_DIM + 2)


def test_scalar_hidden_dimension_uses_identity_normalization() -> None:
    """Avoid erasing scalar physiology information with LayerNorm(1)."""
    classifier = _make_classifier(
        temporal_dim=1,
        bidirectional=False,
        classifier_hidden_dim=1,
    )
    pooling = classifier._temporal_attention_pooling

    assert isinstance(pooling.score_network[0], nn.Identity)
    assert isinstance(classifier.classifier_trunk[0], nn.Identity)
    sequence = torch.tensor([[[1.0], [3.0], [2.0]]])
    mask = torch.tensor([[True, True, False]])
    pooling.score_network = _FirstCoordinateScorer()
    embedding, weights = pooling(sequence, mask)
    expected_weights = torch.softmax(torch.tensor([1.0, 3.0]), dim=0)
    expected_embedding = (
        expected_weights[0] * sequence[0, 0]
        + expected_weights[1] * sequence[0, 1]
    )
    assert torch.allclose(weights[0, :2], expected_weights)
    assert torch.allclose(embedding[0], expected_embedding)
    assert not torch.equal(embedding, torch.zeros_like(embedding))


def test_branch_called_once_with_all_input_objects_unchanged() -> None:
    """Forward every caller object directly to one branch invocation."""
    classifier = _make_classifier(with_quality=True).eval()
    values, valid_mask = _mixed_inputs()
    time_mask = valid_mask.any(dim=2)
    channel_mask = valid_mask.any(dim=1)
    quality = torch.tensor([[0.2, 0.8], [0.7, 0.3]])
    prior = torch.tensor([[0.6], [0.4]])
    names = list(classifier.physiology_branch.channel_embedding.channel_names)
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def capture(
        _module: nn.Module,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> None:
        calls.append((args, kwargs))

    handle = classifier.physiology_branch.register_forward_pre_hook(
        capture,
        with_kwargs=True,
    )
    output = classifier(
        values,
        valid_mask,
        channel_names=names,
        physio_time_mask=time_mask,
        physio_channel_mask=channel_mask,
        physio_quality_features=quality,
        physio_quality_prior=prior,
    )
    handle.remove()

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0] is values
    assert args[1] is valid_mask
    assert kwargs["channel_names"] is names
    assert kwargs["physio_time_mask"] is time_mask
    assert kwargs["physio_channel_mask"] is channel_mask
    assert kwargs["physio_quality_features"] is quality
    assert kwargs["physio_quality_prior"] is prior
    assert output.physiology_branch_output.quality_prior is prior


def test_wrong_branch_output_type_has_controlled_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate output type before any branch attribute access."""
    classifier = _make_classifier()
    monkeypatch.setattr(
        classifier.physiology_branch,
        "forward",
        lambda *args, **kwargs: object(),
    )
    values, mask = _mixed_inputs()
    with pytest.raises(
        RuntimeError,
        match=(
            "physiology_branch.*PhysiologicalEmotionBranchOutput.*object"
        ),
    ):
        classifier(
            values,
            mask,
            channel_names=classifier.physiology_branch.channel_embedding.channel_names,
        )


@pytest.mark.parametrize(
    ("field_name", "replacement_factory", "message"),
    [
        (
            "physio_sequence",
            lambda output: output.physio_sequence[:, :, :-1],
            "physio_sequence must have shape",
        ),
        (
            "physio_sequence",
            lambda output: output.physio_sequence[:1],
            "physio_sequence must have shape",
        ),
        (
            "physio_time_mask",
            lambda output: output.physio_time_mask.to(torch.float32),
            "physio_time_mask",
        ),
        (
            "sample_valid",
            lambda output: ~output.sample_valid,
            "sample_valid",
        ),
    ],
)
def test_branch_primary_contract_mismatch_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    replacement_factory: Callable[[PhysiologicalEmotionBranchOutput], Tensor],
    message: str,
) -> None:
    """Reject hidden, batch, mask, and validity contradictions."""
    classifier = _make_classifier().eval()
    original_forward = classifier.physiology_branch.forward

    def broken(*args: object, **kwargs: object) -> object:
        output = original_forward(*args, **kwargs)
        return replace(
            output,
            **{field_name: replacement_factory(output)},
        )

    monkeypatch.setattr(classifier.physiology_branch, "forward", broken)
    values, mask = _mixed_inputs()
    with pytest.raises(RuntimeError, match=message):
        classifier(
            values,
            mask,
            channel_names=classifier.physiology_branch.channel_embedding.channel_names,
        )


@pytest.mark.parametrize(
    ("valid_position", "replacement", "message"),
    [
        (True, float("nan"), "NaN or Inf"),
        (True, float("inf"), "NaN or Inf"),
        (False, 1.0, "exact zero"),
    ],
)
def test_branch_sequence_value_contract_is_enforced(
    monkeypatch: pytest.MonkeyPatch,
    valid_position: bool,
    replacement: float,
    message: str,
) -> None:
    """Reject non-finite valid or nonzero invalid branch sequence values."""
    classifier = _make_classifier().eval()
    original_forward = classifier.physiology_branch.forward

    def broken(*args: object, **kwargs: object) -> object:
        output = original_forward(*args, **kwargs)
        sequence = output.physio_sequence.clone()
        if valid_position:
            sequence[0, 0, 0] = replacement
        else:
            sequence[1, 0, 0] = replacement
        return replace(output, physio_sequence=sequence)

    monkeypatch.setattr(classifier.physiology_branch, "forward", broken)
    values, mask = _mixed_inputs()
    with pytest.raises(RuntimeError, match=message):
        classifier(
            values,
            mask,
            channel_names=classifier.physiology_branch.channel_embedding.channel_names,
        )


def test_output_shapes_validity_finiteness_and_frozen_dataclass() -> None:
    """Return complete valid and missing-sample classification diagnostics."""
    classifier = _make_classifier().eval()
    values, mask = _mixed_inputs()
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )

    assert isinstance(output, PhysioEmotionClassifierOutput)
    assert output.arousal_logits.shape == (2, 2)
    assert output.valence_logits.shape == (2, 2)
    assert output.arousal_probabilities.shape == (2, 2)
    assert output.valence_probabilities.shape == (2, 2)
    assert output.quadrant_probabilities.shape == (2, 4)
    assert output.physio_embedding.shape == (2, PHYSIO_DIM)
    assert output.temporal_attention_weights.shape == (2, 6)
    assert output.sample_valid.shape == (2,)
    assert output.sample_valid.dtype == torch.bool
    assert output.quadrant_logits is None
    assert torch.equal(
        output.sample_valid,
        output.physiology_branch_output.physio_time_mask.any(dim=1),
    )
    for tensor in (
        output.arousal_logits,
        output.valence_logits,
        output.arousal_probabilities,
        output.valence_probabilities,
        output.quadrant_probabilities,
        output.physio_embedding,
        output.temporal_attention_weights,
    ):
        assert bool(torch.isfinite(tensor).all())
    expected_embedding = torch.sum(
        output.temporal_attention_weights.unsqueeze(-1)
        * output.physiology_branch_output.physio_sequence,
        dim=1,
    )
    assert torch.equal(output.physio_embedding, expected_embedding)
    with pytest.raises(FrozenInstanceError):
        output.quadrant_logits = torch.zeros(2, 4)  # type: ignore[misc]


def test_private_pooling_matches_independent_manual_formula() -> None:
    """Independently verify time softmax and original-sequence weighted sum."""
    pooling = classifier_module._TemporalAttentionPooling(3, 2, 0.0)
    pooling.score_network = _FirstCoordinateScorer()
    sequence = torch.tensor(
        [
            [[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [100.0, 200.0, 300.0]],
            [[7.0, 8.0, 9.0], [11.0, 12.0, 13.0], [14.0, 15.0, 16.0]],
            [[2.0, 3.0, 4.0], [5.0, 6.0, 7.0], [8.0, 9.0, 10.0]],
        ]
    )
    mask = torch.tensor(
        [
            [True, True, False],
            [False, True, False],
            [False, False, False],
        ]
    )
    embedding, weights = pooling(sequence, mask)
    first_weights = torch.softmax(torch.tensor([1.0, 3.0]), dim=0)
    expected_first = (
        first_weights[0] * sequence[0, 0]
        + first_weights[1] * sequence[0, 1]
    )

    assert torch.allclose(weights[0, :2], first_weights)
    assert weights[0, 2] == 0
    assert torch.equal(weights[1], torch.tensor([0.0, 1.0, 0.0]))
    assert torch.equal(weights[2], torch.zeros(3))
    assert torch.allclose(embedding[0], expected_first)
    assert torch.equal(embedding[1], sequence[1, 1])
    assert torch.equal(embedding[2], torch.zeros(3))
    assert not torch.allclose(
        embedding[0],
        sequence[0, :2].mean(dim=0),
    )


def test_pooling_calls_public_safe_masked_softmax_on_time_dimension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove the public safe softmax is used with dim=1."""
    calls: list[tuple[Tensor, Tensor, int]] = []
    public_function = classifier_module.safe_masked_softmax

    def capture(logits: Tensor, mask: Tensor, dim: int = -1) -> Tensor:
        calls.append((logits, mask, dim))
        return public_function(logits, mask, dim=dim)

    monkeypatch.setattr(classifier_module, "safe_masked_softmax", capture)
    pooling = classifier_module._TemporalAttentionPooling(3, 2, 0.0)
    sequence = torch.randn(2, 4, 3)
    mask = torch.tensor(
        [[True, False, True, True], [False, False, False, False]]
    )
    pooling(sequence, mask)

    assert len(calls) == 1
    assert calls[0][0].shape == (2, 4)
    assert calls[0][1] is mask
    assert calls[0][2] == 1


def test_pooling_padding_values_do_not_affect_embedding() -> None:
    """Keep padding NaN, Inf, and extreme values outside scorer and pooling."""
    pooling = classifier_module._TemporalAttentionPooling(3, 2, 0.0).eval()
    sequence = torch.randn(2, 4, 3)
    mask = torch.tensor(
        [[True, True, False, False], [False, False, False, False]]
    )
    baseline_embedding, baseline_weights = pooling(sequence, mask)
    changed = sequence.clone()
    changed[~mask] = float("nan")
    changed[0, 3] = float("inf")
    actual_embedding, actual_weights = pooling(changed, mask)

    assert torch.equal(actual_embedding, baseline_embedding)
    assert torch.equal(actual_weights, baseline_weights)


def test_initial_invalid_sample_output_policy_is_all_zero() -> None:
    """Never publish uniform pseudo-predictions for a missing modality."""
    classifier = _make_classifier(independent_quadrant=True).eval()
    values, mask = _mixed_inputs()
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )

    assert output.sample_valid.tolist() == [True, False]
    for tensor in (
        output.physio_embedding,
        output.temporal_attention_weights,
        output.arousal_logits,
        output.valence_logits,
        output.arousal_probabilities,
        output.valence_probabilities,
        output.quadrant_probabilities,
    ):
        assert torch.equal(tensor[1], torch.zeros_like(tensor[1]))
    assert output.quadrant_logits is not None
    assert torch.equal(
        output.quadrant_logits[1],
        torch.zeros_like(output.quadrant_logits[1]),
    )
    assert torch.allclose(output.arousal_probabilities[0].sum(), torch.tensor(1.0))
    assert torch.allclose(output.valence_probabilities[0].sum(), torch.tensor(1.0))
    assert torch.allclose(output.quadrant_probabilities[0].sum(), torch.tensor(1.0))
    assert output.arousal_probabilities[1].sum() == 0
    assert output.valence_probabilities[1].sum() == 0
    assert output.quadrant_probabilities[1].sum() == 0


def test_controlled_heads_publish_raw_logits_then_softmax_valid_rows() -> None:
    """Independently prove logits have no sigmoid and valid probabilities use softmax."""
    classifier = _make_classifier(
        classifier_hidden_dim=PHYSIO_DIM,
    ).eval()
    classifier.classifier_trunk = nn.Identity()
    with torch.no_grad():
        classifier.arousal_head.weight.copy_(
            torch.tensor(
                [
                    [0.4, -0.2, 0.3, 0.1],
                    [-0.1, 0.5, 0.2, -0.4],
                ]
            )
        )
        classifier.arousal_head.bias.copy_(torch.tensor([0.2, -0.3]))
        classifier.valence_head.weight.copy_(
            torch.tensor(
                [
                    [-0.3, 0.1, 0.4, 0.2],
                    [0.5, -0.2, -0.1, 0.3],
                ]
            )
        )
        classifier.valence_head.bias.copy_(torch.tensor([-0.1, 0.25]))
    values, mask = _mixed_inputs()
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )
    expected_arousal = torch.nn.functional.linear(
        output.physio_embedding[:1],
        classifier.arousal_head.weight,
        classifier.arousal_head.bias,
    )
    expected_valence = torch.nn.functional.linear(
        output.physio_embedding[:1],
        classifier.valence_head.weight,
        classifier.valence_head.bias,
    )

    assert torch.allclose(output.arousal_logits[:1], expected_arousal)
    assert torch.allclose(output.valence_logits[:1], expected_valence)
    assert torch.allclose(
        output.arousal_probabilities[:1],
        torch.softmax(expected_arousal, dim=-1),
    )
    assert torch.allclose(
        output.valence_probabilities[:1],
        torch.softmax(expected_valence, dim=-1),
    )


def test_effective_attention_mask_and_single_valid_time() -> None:
    """Use exact branch time validity and assign one valid time weight one."""
    classifier = _make_classifier().eval()
    values = torch.randn(2, 5, 3)
    valid = torch.zeros(2, 5, 3, dtype=torch.bool)
    valid[0, 2, 1] = True
    output = classifier(
        values,
        valid,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )

    assert torch.equal(
        output.temporal_attention_weights[0],
        torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0]),
    )
    assert torch.equal(
        output.temporal_attention_weights[1],
        torch.zeros(5),
    )


def test_quadrant_uses_public_helper_and_preserves_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Call the common helper on valid rows and preserve its four-class order."""
    calls: list[tuple[Tensor, Tensor]] = []
    public_function = derive_quadrant_probabilities

    def capture(arousal: Tensor, valence: Tensor) -> Tensor:
        calls.append((arousal, valence))
        return public_function(arousal, valence)

    monkeypatch.setattr(
        classifier_module,
        "derive_quadrant_probabilities",
        capture,
    )
    classifier = _make_classifier().eval()
    values, mask = _mixed_inputs()
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )

    assert len(calls) == 1
    assert calls[0][0].shape == (1, 2)
    assert calls[0][1].shape == (1, 2)
    expected = public_function(
        output.arousal_probabilities[:1],
        output.valence_probabilities[:1],
    )
    assert torch.equal(output.quadrant_probabilities[:1], expected)
    assert torch.equal(output.quadrant_probabilities[1], torch.zeros(4))


def test_derived_quadrant_retains_gradient_to_both_binary_heads() -> None:
    """Keep derived probabilities connected to arousal and valence logits."""
    classifier = _make_classifier().eval()
    values, mask = _valid_inputs()
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )
    coefficients = torch.tensor([0.2, 0.7, 1.1, 1.9])
    (output.quadrant_probabilities * coefficients).sum().backward()

    _assert_finite_nonzero(classifier.arousal_head.weight.grad)
    _assert_finite_nonzero(classifier.valence_head.weight.grad)


def test_independent_head_does_not_replace_derived_probabilities() -> None:
    """Keep optional quadrant logits separate from public derived probabilities."""
    classifier = _make_classifier(independent_quadrant=True).eval()
    values, mask = _mixed_inputs()
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )

    assert output.quadrant_logits is not None
    assert output.quadrant_logits.shape == (2, 4)
    expected = derive_quadrant_probabilities(
        output.arousal_probabilities[:1],
        output.valence_probabilities[:1],
    )
    assert torch.equal(output.quadrant_probabilities[:1], expected)


def test_independent_quadrant_ce_is_explicit_and_not_default() -> None:
    """Train the optional head only when a caller explicitly supplies its loss."""
    classifier = _make_classifier(independent_quadrant=True).eval()
    values, mask = _mixed_inputs()
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )
    assert output.quadrant_logits is not None
    targets = torch.tensor([3, -100])
    loss = class_weighted_cross_entropy(output.quadrant_logits, targets)
    loss.backward()

    assert classifier.quadrant_head is not None
    _assert_finite_nonzero(classifier.quadrant_head.weight.grad)


def test_default_binary_loss_does_not_train_enabled_quadrant_head() -> None:
    """Leave the optional ablation head unused unless its loss is explicit."""
    classifier = _make_classifier(independent_quadrant=True).eval()
    values, mask = _mixed_inputs()
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )
    _classification_loss(output).backward()

    assert classifier.quadrant_head is not None
    assert classifier.quadrant_head.weight.grad is None
    assert classifier.quadrant_head.bias.grad is None


def test_quality_prior_changes_only_branch_reliability() -> None:
    """Exclude reliability from pooling and classification formulas."""
    classifier = _make_classifier(with_quality=True).eval()
    _set_nonzero_reliability_head(classifier)
    values, mask = _mixed_inputs()
    quality = torch.tensor([[0.2, 0.8], [0.7, 0.3]])
    prior_low = torch.tensor([[0.2], [0.4]])
    prior_high = torch.tensor([[0.8], [0.6]])
    names = classifier.physiology_branch.channel_embedding.channel_names
    low = classifier(
        values,
        mask,
        channel_names=names,
        physio_quality_features=quality,
        physio_quality_prior=prior_low,
    )
    high = classifier(
        values,
        mask,
        channel_names=names,
        physio_quality_features=quality,
        physio_quality_prior=prior_high,
    )

    assert not torch.equal(
        low.physiology_branch_output.physio_reliability[0],
        high.physiology_branch_output.physio_reliability[0],
    )
    assert torch.equal(
        low.physiology_branch_output.reliability_correction,
        high.physiology_branch_output.reliability_correction,
    )
    assert torch.equal(low.physio_embedding, high.physio_embedding)
    assert torch.equal(low.temporal_attention_weights, high.temporal_attention_weights)
    assert torch.equal(low.arousal_logits, high.arousal_logits)
    assert torch.equal(low.valence_logits, high.valence_logits)
    assert torch.equal(low.arousal_probabilities, high.arousal_probabilities)
    assert torch.equal(low.valence_probabilities, high.valence_probabilities)


def test_quality_features_do_not_change_classification_representation() -> None:
    """Route observable quality only through branch reliability."""
    classifier = _make_classifier(with_quality=True).eval()
    _set_nonzero_reliability_head(classifier)
    values, mask = _mixed_inputs()
    names = classifier.physiology_branch.channel_embedding.channel_names
    first_quality = torch.tensor([[0.1, 0.9], [0.2, 0.8]])
    second_quality = torch.tensor([[0.9, 0.1], [0.8, 0.2]])
    first = classifier(
        values,
        mask,
        channel_names=names,
        physio_quality_features=first_quality,
    )
    second = classifier(
        values,
        mask,
        channel_names=names,
        physio_quality_features=second_quality,
    )

    assert torch.equal(first.physio_embedding, second.physio_embedding)
    assert torch.equal(first.temporal_attention_weights, second.temporal_attention_weights)
    assert torch.equal(first.arousal_logits, second.arousal_logits)
    assert torch.equal(first.valence_logits, second.valence_logits)
    assert not torch.equal(
        first.physiology_branch_output.physio_reliability[0],
        second.physiology_branch_output.physio_reliability[0],
    )
    assert first.physiology_branch_output.quality_prior is None
    assert first.physiology_branch_output.reliability_score_type == "learned_gate_score"


def test_weighted_ce_and_focal_reuse_ignore_invalid_sample() -> None:
    """Reuse existing loss APIs and ignore the explicitly unavailable sample."""
    classifier = _make_classifier().eval()
    values, mask = _mixed_inputs()
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )
    arousal_target = torch.tensor([1, -100])
    valence_target = torch.tensor([0, -100])
    weights = torch.tensor([0.7, 1.3])
    arousal_ce = class_weighted_cross_entropy(
        output.arousal_logits,
        arousal_target,
        class_weights=weights,
    )
    valence_ce = class_weighted_cross_entropy(
        output.valence_logits,
        valence_target,
        class_weights=weights,
    )
    focal = multiclass_focal_loss(
        output.arousal_logits,
        arousal_target,
        gamma=1.5,
        class_weights=weights,
    )

    assert torch.equal(
        arousal_ce,
        class_weighted_cross_entropy(
            output.arousal_logits[:1],
            arousal_target[:1],
            class_weights=weights,
        ),
    )
    assert torch.equal(
        valence_ce,
        class_weighted_cross_entropy(
            output.valence_logits[:1],
            valence_target[:1],
            class_weights=weights,
        ),
    )
    assert bool(torch.isfinite(arousal_ce + valence_ce + focal))


def test_forward_signature_has_no_labels_or_loss() -> None:
    """Keep labels, class weights, and loss computation outside forward."""
    parameters = inspect.signature(PhysioEmotionClassifier.forward).parameters
    assert "labels" not in parameters
    assert "target" not in parameters
    assert "class_weights" not in parameters
    assert "loss" not in parameters


def test_default_classification_loss_reaches_representation_not_reliability() -> None:
    """Train all representation paths while leaving the gate estimator unused."""
    classifier = _make_classifier().eval()
    values, mask = _mixed_inputs()
    values = values.requires_grad_()
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )
    _classification_loss(output).backward()

    _assert_finite_nonzero(
        classifier._temporal_attention_pooling.score_network[1].weight.grad
    )
    _assert_finite_nonzero(
        classifier._temporal_attention_pooling.score_network[-1].weight.grad
    )
    _assert_finite_nonzero(classifier.classifier_trunk[1].weight.grad)
    _assert_finite_nonzero(classifier.arousal_head.weight.grad)
    _assert_finite_nonzero(classifier.valence_head.weight.grad)
    branch = classifier.physiology_branch
    for stem in branch.channel_embedding.channel_stems:
        _assert_finite_nonzero(stem[0].weight.grad)
    assert branch.channel_embedding.channel_identity_embedding is not None
    _assert_finite_nonzero(branch.channel_embedding.channel_identity_embedding.grad)
    for block in branch.multiscale_conv.channel_blocks:
        for scale in block.scale_branches:
            _assert_finite_nonzero(scale.convolution.weight.grad)
        _assert_finite_nonzero(block.fusion[1].weight.grad)
    for projector in branch.channel_fusion.channel_projectors:
        _assert_finite_nonzero(projector[1].weight.grad)
    _assert_finite_nonzero(branch.channel_fusion.attention_scorer[1].weight.grad)
    _assert_finite_nonzero(branch.channel_fusion.attention_scorer[-1].weight.grad)
    for layer in branch.residual_conv.layers:
        _assert_finite_nonzero(layer.convolution.weight.grad)
    _assert_finite_nonzero(branch.temporal_encoder.input_projection.weight.grad)
    _assert_finite_nonzero(branch.temporal_encoder.recurrent.weight_ih_l0.grad)
    _assert_finite_nonzero(branch.temporal_encoder.recurrent.weight_hh_l0.grad)
    for parameter in branch.reliability_estimator.parameters():
        assert parameter.grad is None
    assert values.grad is not None
    assert bool(torch.isfinite(values.grad).all())
    assert bool(values.grad[mask].abs().sum() > 0)
    assert torch.equal(values.grad[~mask], torch.zeros_like(values.grad[~mask]))


def test_optional_reliability_diagnostic_term_keeps_graph_connected() -> None:
    """Allow an explicit external diagnostic term without changing defaults."""
    classifier = _make_classifier().eval()
    values, mask = _mixed_inputs()
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )
    loss = _classification_loss(output) + 0.05 * (
        output.physiology_branch_output.physio_reliability.sum()
        + output.physiology_branch_output.reliability_correction.sum()
    )
    loss.backward()

    _assert_finite_nonzero(
        classifier.physiology_branch.reliability_estimator.output_layer.weight.grad
    )


def test_entire_missing_channel_has_zero_dedicated_gradients() -> None:
    """Block task gradients to parameters dedicated to an absent channel."""
    classifier = _make_classifier().eval()
    values = torch.randn(2, 6, 3, requires_grad=True)
    mask = torch.ones(2, 6, 3, dtype=torch.bool)
    mask[:, :, 1] = False
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )
    targets = torch.tensor([0, 1])
    (
        class_weighted_cross_entropy(output.arousal_logits, targets)
        + class_weighted_cross_entropy(output.valence_logits, targets.flip(0))
    ).backward()
    branch = classifier.physiology_branch

    _assert_zero_or_none(branch.channel_embedding.channel_stems[1][0].weight.grad)
    for scale in branch.multiscale_conv.channel_blocks[1].scale_branches:
        _assert_zero_or_none(scale.convolution.weight.grad)
    _assert_zero_or_none(
        branch.channel_fusion.channel_projectors[1][1].weight.grad
    )
    _assert_finite_nonzero(branch.channel_embedding.channel_stems[0][0].weight.grad)


def test_fully_missing_row_does_not_change_valid_row_outputs_or_gradients() -> None:
    """Keep valid classification independent of a co-batched missing sample."""
    mixed_classifier = _make_classifier().eval()
    single_classifier = _make_classifier().eval()
    single_classifier.load_state_dict(
        copy.deepcopy(mixed_classifier.state_dict()),
        strict=True,
    )
    values, mask = _mixed_inputs()
    mixed_values = values.clone().requires_grad_()
    single_values = values[:1].clone().requires_grad_()
    names = mixed_classifier.physiology_branch.channel_embedding.channel_names
    mixed_output = mixed_classifier(
        mixed_values,
        mask,
        channel_names=names,
    )
    single_output = single_classifier(
        single_values,
        mask[:1],
        channel_names=names,
    )

    assert torch.allclose(mixed_output.arousal_logits[:1], single_output.arousal_logits)
    assert torch.allclose(mixed_output.valence_logits[:1], single_output.valence_logits)
    assert torch.allclose(
        mixed_output.physio_embedding[:1],
        single_output.physio_embedding,
    )
    mixed_loss = _classification_loss(mixed_output)
    single_loss = class_weighted_cross_entropy(
        single_output.arousal_logits,
        torch.tensor([1]),
    ) + class_weighted_cross_entropy(
        single_output.valence_logits,
        torch.tensor([0]),
    )
    mixed_loss.backward()
    single_loss.backward()

    assert mixed_values.grad is not None
    assert single_values.grad is not None
    assert torch.allclose(mixed_values.grad[:1], single_values.grad)
    assert torch.equal(
        mixed_values.grad[1],
        torch.zeros_like(mixed_values.grad[1]),
    )
    assert torch.allclose(
        mixed_classifier.arousal_head.weight.grad,
        single_classifier.arousal_head.weight.grad,
    )


def test_all_missing_batch_outputs_and_all_ignore_backward_are_safe() -> None:
    """Return no pseudo-prediction and preserve finite zero-gradient backward."""
    classifier = _make_classifier(independent_quadrant=True).eval()
    values = torch.full((2, 5, 3), float("nan"), requires_grad=True)
    mask = torch.zeros(2, 5, 3, dtype=torch.bool)
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )

    assert not output.sample_valid.any()
    branch_output = output.physiology_branch_output
    assert not branch_output.physio_time_mask.any()
    assert not branch_output.channel_available_mask.any()
    assert torch.equal(
        branch_output.physio_sequence,
        torch.zeros_like(branch_output.physio_sequence),
    )
    assert torch.equal(
        branch_output.channel_attention_weights,
        torch.zeros_like(branch_output.channel_attention_weights),
    )
    assert torch.equal(
        branch_output.channel_coverage,
        torch.zeros_like(branch_output.channel_coverage),
    )
    assert torch.equal(
        branch_output.physio_reliability,
        torch.zeros_like(branch_output.physio_reliability),
    )
    assert torch.equal(
        branch_output.reliability_correction,
        torch.zeros_like(branch_output.reliability_correction),
    )
    for tensor in (
        output.physio_embedding,
        output.temporal_attention_weights,
        output.arousal_logits,
        output.valence_logits,
        output.arousal_probabilities,
        output.valence_probabilities,
        output.quadrant_probabilities,
        output.quadrant_logits,
    ):
        assert tensor is not None
        assert torch.equal(tensor, torch.zeros_like(tensor))
    targets = torch.full((2,), -100, dtype=torch.long)
    loss = class_weighted_cross_entropy(
        output.arousal_logits,
        targets,
    ) + class_weighted_cross_entropy(
        output.valence_logits,
        targets,
    )
    assert loss == 0
    assert bool(torch.isfinite(loss))
    loss.backward()

    _assert_zero_or_none(values.grad)
    for parameter in classifier.parameters():
        _assert_zero_or_none(parameter.grad)


def test_real_adamw_step_updates_task_paths_not_reliability() -> None:
    """Perform one weight-decay-free optimizer step on valid classification loss."""
    classifier = _make_classifier().eval()
    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=1e-2,
        weight_decay=0.0,
    )
    values, mask = _mixed_inputs()
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )
    loss = _classification_loss(output)
    tracked = {
        "pooling": classifier._temporal_attention_pooling.score_network[-1].weight,
        "trunk": classifier.classifier_trunk[1].weight,
        "arousal": classifier.arousal_head.weight,
        "valence": classifier.valence_head.weight,
        "branch": classifier.physiology_branch.temporal_encoder.input_projection.weight,
        "reliability": (
            classifier.physiology_branch.reliability_estimator.output_layer.weight
        ),
    }
    before = {
        name: parameter.detach().clone() for name, parameter in tracked.items()
    }
    reliability_before = {
        name: parameter.detach().clone()
        for name, parameter in (
            classifier.physiology_branch.reliability_estimator.named_parameters()
        )
    }
    loss.backward()
    for name in ("pooling", "trunk", "arousal", "valence", "branch"):
        _assert_finite_nonzero(tracked[name].grad)
    assert tracked["reliability"].grad is None
    optimizer.step()

    for name in ("pooling", "trunk", "arousal", "valence", "branch"):
        assert not torch.equal(tracked[name].detach(), before[name])
        assert bool(torch.isfinite(tracked[name]).all())
    assert torch.equal(tracked["reliability"].detach(), before["reliability"])
    for name, parameter in (
        classifier.physiology_branch.reliability_estimator.named_parameters()
    ):
        assert torch.equal(parameter.detach(), reliability_before[name])
    optimizer.zero_grad(set_to_none=True)
    assert all(parameter.grad is None for parameter in classifier.parameters())


def test_train_eval_propagation_dropout_and_determinism() -> None:
    """Propagate modes, activate dropout, and keep validity diagnostics stable."""
    classifier = _make_classifier(dropout=0.5)
    values, mask = _mixed_inputs()
    names = classifier.physiology_branch.channel_embedding.channel_names
    assert "train" not in PhysioEmotionClassifier.__dict__

    classifier.eval()
    eval_a = classifier(values, mask, channel_names=names)
    eval_b = classifier(values, mask, channel_names=names)
    assert not classifier.training
    assert not classifier.physiology_branch.training
    assert all(
        not component.training
        for component in classifier.physiology_branch.children()
    )
    assert torch.equal(eval_a.arousal_logits, eval_b.arousal_logits)
    assert torch.equal(eval_a.valence_logits, eval_b.valence_logits)
    assert torch.equal(eval_a.physio_embedding, eval_b.physio_embedding)

    classifier.train()
    train_a = classifier(values, mask, channel_names=names)
    train_b = classifier(values, mask, channel_names=names)
    assert classifier.training
    assert classifier.physiology_branch.training
    assert all(
        component.training
        for component in classifier.physiology_branch.children()
    )
    assert not torch.equal(train_a.arousal_logits, train_b.arousal_logits)
    for output in (train_a, train_b):
        assert torch.equal(
            output.arousal_logits[1],
            torch.zeros_like(output.arousal_logits[1]),
        )
        assert torch.equal(
            output.valence_logits[1],
            torch.zeros_like(output.valence_logits[1]),
        )
        assert torch.equal(
            output.arousal_probabilities[1],
            torch.zeros_like(output.arousal_probabilities[1]),
        )
        assert torch.equal(
            output.quadrant_probabilities[1],
            torch.zeros_like(output.quadrant_probabilities[1]),
        )
    assert torch.equal(
        train_a.physiology_branch_output.physio_time_mask,
        eval_a.physiology_branch_output.physio_time_mask,
    )
    assert torch.equal(
        train_a.physiology_branch_output.channel_coverage,
        eval_a.physiology_branch_output.channel_coverage,
    )
    assert torch.equal(train_a.sample_valid, eval_a.sample_valid)
    assert (
        train_a.physiology_branch_output.reliability_score_type
        == eval_a.physiology_branch_output.reliability_score_type
    )


@pytest.mark.parametrize("independent_quadrant", [False, True])
def test_state_dict_round_trip(
    independent_quadrant: bool,
) -> None:
    """Reproduce exact eval outputs for both head configurations."""
    classifier = _make_classifier(
        with_quality=True,
        independent_quadrant=independent_quadrant,
    ).eval()
    values, mask = _mixed_inputs()
    quality = torch.tensor([[0.2, 0.8], [0.7, 0.3]])
    prior = torch.tensor([[0.6], [0.4]])
    expected = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
        physio_quality_features=quality,
        physio_quality_prior=prior,
    )
    state = copy.deepcopy(classifier.state_dict())
    restored = _make_classifier(
        with_quality=True,
        independent_quadrant=independent_quadrant,
    ).eval()
    restored.load_state_dict(state, strict=True)
    actual = restored(
        values,
        mask,
        channel_names=restored.physiology_branch.channel_embedding.channel_names,
        physio_quality_features=quality,
        physio_quality_prior=prior,
    )

    assert torch.equal(actual.arousal_logits, expected.arousal_logits)
    assert torch.equal(actual.valence_logits, expected.valence_logits)
    assert torch.equal(
        actual.quadrant_probabilities,
        expected.quadrant_probabilities,
    )
    assert torch.equal(actual.physio_embedding, expected.physio_embedding)
    assert torch.equal(
        actual.temporal_attention_weights,
        expected.temporal_attention_weights,
    )
    if independent_quadrant:
        assert torch.equal(actual.quadrant_logits, expected.quadrant_logits)
    else:
        assert actual.quadrant_logits is expected.quadrant_logits is None


@pytest.mark.parametrize(
    "target_factory",
    [
        lambda: _make_classifier(dropout=0.2),
        lambda: _make_classifier(independent_quadrant=True),
        lambda: _make_classifier(
            temporal_dim=6,
            classifier_hidden_dim=5,
        ),
    ],
)
def test_classifier_configuration_mismatch_rejects_strict_load(
    target_factory: Callable[[], PhysioEmotionClassifier],
) -> None:
    """Reject dropout, head policy, and hidden-dimension mismatches."""
    source = _make_classifier()
    target = target_factory()
    fingerprint_before = copy.deepcopy(target.get_extra_state())
    with pytest.raises(RuntimeError, match="configuration|size mismatch"):
        target.load_state_dict(copy.deepcopy(source.state_dict()), strict=True)
    assert target.get_extra_state() == fingerprint_before


def test_invalid_output_policy_mismatch_is_rejected_without_overwrite() -> None:
    """Protect the all-zero missing-sample public contract in checkpoints."""
    source = _make_classifier()
    target = _make_classifier()
    state = copy.deepcopy(source.state_dict())
    extra = dict(state["_extra_state"])
    extra["invalid_sample_output_policy"] = "uniform"
    state["_extra_state"] = extra
    before = target.get_extra_state()

    with pytest.raises(RuntimeError, match="output policy"):
        target.load_state_dict(state, strict=True)
    assert target.get_extra_state() == before


def test_nested_branch_configuration_mismatch_remains_strict() -> None:
    """Retain child checkpoint validation through the classifier state tree."""
    source = _make_classifier()
    target = _make_classifier()
    state = copy.deepcopy(source.state_dict())
    extra = dict(state["physiology_branch.temporal_encoder._extra_state"])
    extra["segment_policy"] = "cross_missing_gaps"
    state["physiology_branch.temporal_encoder._extra_state"] = extra
    classifier_fingerprint = copy.deepcopy(target.get_extra_state())
    branch_fingerprint = copy.deepcopy(
        target.physiology_branch.temporal_encoder.get_extra_state()
    )

    with pytest.raises(RuntimeError, match="configuration"):
        target.load_state_dict(state, strict=True)
    assert target.get_extra_state() == classifier_fingerprint
    assert (
        target.physiology_branch.temporal_encoder.get_extra_state()
        == branch_fingerprint
    )


def test_state_excludes_runtime_inputs_labels_and_paths() -> None:
    """Store only parameters and construction fingerprints."""
    classifier = _make_classifier(with_quality=True)
    values, mask = _mixed_inputs()
    classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
        physio_quality_features=torch.randn(2, 2),
        physio_quality_prior=torch.tensor([[0.2], [0.8]]),
    )
    forbidden = (
        "physio_input",
        "mask",
        "quality_features",
        "quality_prior",
        "label",
        "target",
        "path",
    )
    for key, value in classifier.state_dict().items():
        assert not any(token in key for token in forbidden)
        if isinstance(value, str):
            assert ":\\" not in value


def test_forward_does_not_create_modules_or_parameters() -> None:
    """Keep the complete architecture eager and checkpoint-stable."""
    classifier = _make_classifier().eval()
    modules_before = {
        name: id(module) for name, module in classifier.named_modules()
    }
    parameters_before = {
        name: id(parameter) for name, parameter in classifier.named_parameters()
    }
    state_keys_before = tuple(classifier.state_dict())
    values, mask = _mixed_inputs()
    classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )
    assert {
        name: id(module) for name, module in classifier.named_modules()
    } == modules_before
    assert {
        name: id(parameter) for name, parameter in classifier.named_parameters()
    } == parameters_before
    assert tuple(classifier.state_dict()) == state_keys_before


def test_inputs_and_branch_output_are_not_modified() -> None:
    """Preserve all caller tensors and the exact returned branch object."""
    classifier = _make_classifier(with_quality=True).eval()
    values, mask = _mixed_inputs()
    quality = torch.randn(2, 2)
    prior = torch.tensor([[0.2], [0.8]])
    snapshots = tuple(
        tensor.clone() for tensor in (values, mask, quality, prior)
    )
    captured: list[PhysiologicalEmotionBranchOutput] = []

    def capture(
        _module: nn.Module,
        _args: tuple[object, ...],
        output: object,
    ) -> None:
        assert isinstance(output, PhysiologicalEmotionBranchOutput)
        captured.append(output)

    handle = classifier.physiology_branch.register_forward_hook(capture)
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
        physio_quality_features=quality,
        physio_quality_prior=prior,
    )
    handle.remove()

    for actual, expected in zip((values, mask, quality, prior), snapshots, strict=True):
        assert torch.equal(actual, expected)
    assert len(captured) == 1
    assert output.physiology_branch_output is captured[0]
    assert output.sample_valid is captured[0].sample_valid


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_core_path_supports_floating_precision(dtype: torch.dtype) -> None:
    """Run CPU classification and backward in float32 and float64."""
    classifier = _make_classifier().to(dtype=dtype).eval()
    values, mask = _mixed_inputs(dtype=dtype)
    values = values.requires_grad_()
    output = classifier(
        values,
        mask,
        channel_names=classifier.physiology_branch.channel_embedding.channel_names,
    )
    loss = _classification_loss(output)
    loss.backward()

    assert output.arousal_logits.dtype == dtype
    assert output.physio_embedding.dtype == dtype
    assert output.temporal_attention_weights.dtype == dtype
    assert bool(torch.isfinite(output.arousal_logits).all())
    _assert_finite_nonzero(values.grad)


def test_public_api_docstrings_cover_shapes_missing_and_score_semantics() -> None:
    """Document mask, zero-invalid output, shapes, and reliability separation."""
    class_doc = inspect.getdoc(PhysioEmotionClassifier)
    output_doc = inspect.getdoc(PhysioEmotionClassifierOutput)
    forward_doc = inspect.getdoc(PhysioEmotionClassifier.forward)
    assert class_doc is not None
    assert output_doc is not None
    assert forward_doc is not None
    combined = " ".join((class_doc, output_doc, forward_doc))
    for token in (
        "[B, T, C]",
        "[B, T, H]",
        "[B, 2]",
        "[B, 4]",
        "[B, T]",
        "[B]",
        "True=valid",
        "exact zero",
        "learned gate score",
        "Reliability",
    ):
        assert token in combined


def test_public_exports_and_stage_scope() -> None:
    """Export stable classifier APIs without implementing later stages."""
    import emotion_model.physiology as physiology

    assert physiology.PhysioEmotionClassifier is PhysioEmotionClassifier
    assert (
        physiology.PhysioEmotionClassifierOutput
        is PhysioEmotionClassifierOutput
    )
    assert not hasattr(physiology, "MultimodalEmotionModel")

    source = inspect.getsource(classifier_module)
    tree = ast.parse(source)
    public_classes = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_")
    }
    assert public_classes == {
        "PhysioEmotionClassifier",
        "PhysioEmotionClassifierOutput",
    }
    forbidden = (
        "class_weighted_cross_entropy",
        "multiclass_focal_loss",
        "Dataset",
        "DataLoader",
        "collate",
        "participant_split",
        "optimizer",
        "cross_modal",
        "MultimodalEmotionModel",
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
