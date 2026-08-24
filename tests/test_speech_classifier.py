"""Offline CPU tests for the speech-only emotion classifier."""

import inspect
from dataclasses import FrozenInstanceError, replace
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from transformers import WavLMConfig, WavLMModel

import emotion_model.speech.speech_classifier as classifier_module
from emotion_model.common import derive_quadrant_probabilities
from emotion_model.multimodal import (
    class_weighted_cross_entropy,
    multiclass_focal_loss,
)
from emotion_model.speech import (
    AdaptiveFeatureModulation,
    AntiNoiseSpeechBranch,
    AntiNoiseSpeechBranchOutput,
    EmotionRepresentationLearner,
    HierarchicalFeatureFusion,
    NoiseConditionEncoder,
    SpeechEmotionClassifier,
    SpeechEmotionClassifierOutput,
    SpeechReliabilityEstimator,
    WavLMEncoder,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore:Support for mismatched key_padding_mask and attn_mask is deprecated.*:"
    "UserWarning"
)

WAVLM_DIM = 4
SPEECH_DIM = 4
NOISE_DIM = 4
QUALITY_DIM = 2
NUM_LAYERS = 12


def _make_tiny_wavlm() -> WavLMModel:
    """Create a random local 12-layer WavLM without pretrained lookup."""
    torch.manual_seed(701)
    return WavLMModel(
        WavLMConfig(
            hidden_size=WAVLM_DIM,
            num_hidden_layers=NUM_LAYERS,
            num_attention_heads=1,
            intermediate_size=8,
            hidden_dropout=0.2,
            activation_dropout=0.2,
            attention_dropout=0.2,
            feat_proj_dropout=0.2,
            layerdrop=0.0,
            apply_spec_augment=False,
            feat_extract_norm="layer",
            conv_dim=(2,),
            conv_stride=(2,),
            conv_kernel=(3,),
            num_conv_pos_embeddings=4,
            num_conv_pos_embedding_groups=1,
            num_buckets=4,
            max_bucket_distance=8,
        )
    )


def _make_branch(
    *,
    freeze_wavlm: bool = True,
    with_quality: bool = False,
    dropout: float = 0.0,
) -> AntiNoiseSpeechBranch:
    """Build the complete injected speech branch from compact modules."""
    quality_dim = QUALITY_DIM if with_quality else None
    return AntiNoiseSpeechBranch(
        WavLMEncoder(_make_tiny_wavlm(), freeze_wavlm=freeze_wavlm),
        NoiseConditionEncoder(
            WAVLM_DIM,
            NOISE_DIM,
            quality_feature_dim=quality_dim,
            projection_hidden_dim=5,
            dropout=dropout,
        ),
        EmotionRepresentationLearner(
            WAVLM_DIM,
            SPEECH_DIM,
            num_layers=1,
            num_attention_heads=1,
            feedforward_dim=8,
            dropout=dropout,
        ),
        AdaptiveFeatureModulation(
            SPEECH_DIM,
            NOISE_DIM,
            hidden_dim=5,
            dropout=dropout,
        ),
        HierarchicalFeatureFusion(
            WAVLM_DIM,
            SPEECH_DIM,
            NOISE_DIM,
            weighting_mode="dynamic",
            fusion_hidden_dim=5,
            dropout=dropout,
        ),
        SpeechReliabilityEstimator(
            SPEECH_DIM,
            NOISE_DIM,
            quality_feature_dim=quality_dim,
            hidden_dim=5,
            dropout=dropout,
        ),
    )


def _make_classifier(
    *,
    freeze_wavlm: bool = True,
    with_quality: bool = False,
    dropout: float = 0.0,
    classifier_hidden_dim: int | None = 5,
    independent_quadrant: bool = False,
) -> SpeechEmotionClassifier:
    """Build a speech classifier around a local tiny speech branch."""
    return SpeechEmotionClassifier(
        _make_branch(
            freeze_wavlm=freeze_wavlm,
            with_quality=with_quality,
            dropout=dropout,
        ),
        SPEECH_DIM,
        classifier_hidden_dim=classifier_hidden_dim,
        dropout=dropout,
        enable_independent_quadrant_head=independent_quadrant,
    )


def _right_padded_batch(*, padding_value: float = 0.0) -> tuple[Tensor, Tensor]:
    """Return a batch with one full and one right-padded raw sequence."""
    waveform = torch.tensor(
        [
            [0.1, 0.2, -0.1, 0.3, -0.2, 0.4, -0.3],
            [0.5, -0.4, 0.25, padding_value, padding_value, padding_value, padding_value],
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor(
        [
            [True, True, True, True, True, True, True],
            [True, True, True, False, False, False, False],
        ]
    )
    return waveform, mask


def _assert_finite_nonzero_gradient(module: nn.Module) -> None:
    """Require a finite, nonzero gradient in at least one trainable parameter."""
    gradients = [
        parameter.grad
        for parameter in module.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    assert gradients
    assert all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
    assert any(bool(gradient.abs().sum() > 0) for gradient in gradients)


def _parameter_snapshot(module: nn.Module) -> dict[str, Tensor]:
    """Clone trainable and frozen parameters for update comparisons."""
    return {name: parameter.detach().clone() for name, parameter in module.named_parameters()}


def _any_parameter_changed(module: nn.Module, before: dict[str, Tensor]) -> bool:
    """Return whether at least one named parameter differs from its snapshot."""
    return any(
        not torch.equal(parameter.detach(), before[name])
        for name, parameter in module.named_parameters()
    )


class _FirstCoordinateScorer(nn.Module):
    """Return the first hidden coordinate as a controlled temporal logit."""

    def forward(self, sequence: Tensor) -> Tensor:
        """Map ``[B, T, H]`` to deterministic logits ``[B, T, 1]``."""
        return sequence[..., :1]


def test_constructor_registers_eager_components_and_default_has_no_quadrant_head() -> None:
    """Register the exact branch and omit independent quadrant parameters by default."""
    branch = _make_branch()
    classifier = SpeechEmotionClassifier(branch, SPEECH_DIM)

    assert classifier.speech_branch is branch
    assert classifier.quadrant_head is None
    assert "speech_branch" in dict(classifier.named_children())
    assert "_temporal_attention_pooling" in dict(classifier.named_children())
    assert not any(isinstance(module, nn.LazyLinear) for module in classifier.modules())
    assert not any(name.startswith("quadrant_head.") for name in classifier.state_dict())


def test_independent_quadrant_head_is_explicit_and_registered() -> None:
    """Create the four-class head only for the requested ablation configuration."""
    classifier = _make_classifier(independent_quadrant=True)

    assert isinstance(classifier.quadrant_head, nn.Linear)
    assert classifier.quadrant_head.out_features == 4
    assert any(name.startswith("quadrant_head.") for name in classifier.state_dict())


def test_arousal_and_valence_heads_have_distinct_parameters() -> None:
    """Use separate final Linear modules without shared parameter storage."""
    classifier = _make_classifier()

    assert classifier.arousal_head is not classifier.valence_head
    assert classifier.arousal_head.weight is not classifier.valence_head.weight
    assert classifier.arousal_head.bias is not classifier.valence_head.bias
    assert (
        classifier.arousal_head.weight.data_ptr()
        != classifier.valence_head.weight.data_ptr()
    )


@pytest.mark.parametrize(
    ("keyword", "value", "exception", "message"),
    [
        ("speech_hidden_dim", 0, ValueError, "speech_hidden_dim"),
        ("speech_hidden_dim", True, TypeError, "speech_hidden_dim"),
        ("classifier_hidden_dim", 0, ValueError, "classifier_hidden_dim"),
        ("classifier_hidden_dim", 2.5, TypeError, "classifier_hidden_dim"),
        ("dropout", -0.1, ValueError, "dropout"),
        ("dropout", 1.1, ValueError, "dropout"),
        ("dropout", float("nan"), ValueError, "dropout"),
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
    """Reject invalid dimensions, dropout, and ablation flags."""
    arguments: dict[str, Any] = {
        "speech_branch": _make_branch(),
        "speech_hidden_dim": SPEECH_DIM,
    }
    arguments[keyword] = value

    with pytest.raises(exception, match=message):
        SpeechEmotionClassifier(**arguments)


def test_constructor_rejects_wrong_branch_and_hidden_contract() -> None:
    """Reject a non-branch module and a declared hidden-size mismatch."""
    with pytest.raises(TypeError, match="speech_branch"):
        SpeechEmotionClassifier(nn.Identity(), SPEECH_DIM)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="match the injected branch"):
        SpeechEmotionClassifier(_make_branch(), SPEECH_DIM + 1)


def test_forward_shapes_probabilities_branch_identity_and_input_immutability() -> None:
    """Return all finite public outputs and preserve the exact branch result."""
    classifier = _make_classifier().eval()
    waveform, mask = _right_padded_batch()
    original_waveform = waveform.clone()
    original_mask = mask.clone()
    captured: list[AntiNoiseSpeechBranchOutput] = []
    handle = classifier.speech_branch.register_forward_hook(
        lambda _module, _inputs, output: captured.append(output)
    )
    try:
        output = classifier(waveform, mask)
    finally:
        handle.remove()

    assert isinstance(output, SpeechEmotionClassifierOutput)
    assert output.arousal_logits.shape == (2, 2)
    assert output.valence_logits.shape == (2, 2)
    assert output.arousal_probabilities.shape == (2, 2)
    assert output.valence_probabilities.shape == (2, 2)
    assert output.quadrant_probabilities.shape == (2, 4)
    assert output.speech_embedding.shape == (2, SPEECH_DIM)
    assert output.temporal_attention_weights.shape == (2, 3)
    assert output.speech_branch_output is captured[0]
    assert output.quadrant_logits is None
    torch.testing.assert_close(output.arousal_probabilities.sum(dim=1), torch.ones(2))
    torch.testing.assert_close(output.valence_probabilities.sum(dim=1), torch.ones(2))
    torch.testing.assert_close(output.quadrant_probabilities.sum(dim=1), torch.ones(2))
    assert torch.equal(waveform, original_waveform)
    assert torch.equal(mask, original_mask)
    for tensor in (
        output.arousal_logits,
        output.valence_logits,
        output.arousal_probabilities,
        output.valence_probabilities,
        output.quadrant_probabilities,
        output.speech_embedding,
        output.temporal_attention_weights,
    ):
        assert bool(torch.isfinite(tensor).all())
    with pytest.raises(FrozenInstanceError):
        output.quadrant_logits = torch.zeros((2, 4))


def test_forward_invokes_branch_exactly_once() -> None:
    """Do not duplicate WavLM or branch execution inside the classifier."""
    classifier = _make_classifier().eval()
    waveform, mask = _right_padded_batch()
    call_count = 0

    def count_calls(_module: nn.Module, _inputs: tuple[object, ...]) -> None:
        nonlocal call_count
        call_count += 1

    handle = classifier.speech_branch.register_forward_pre_hook(count_calls)
    try:
        classifier(waveform, mask)
    finally:
        handle.remove()
    assert call_count == 1


def test_branch_sequence_and_mask_objects_pass_directly_to_pooling() -> None:
    """Pass the exact branch sequence and mask to pooling without recomputation."""
    classifier = _make_classifier().eval()
    waveform, mask = _right_padded_batch()
    branch_outputs: list[AntiNoiseSpeechBranchOutput] = []
    pooling_inputs: list[tuple[object, ...]] = []
    handles = [
        classifier.speech_branch.register_forward_hook(
            lambda _module, _inputs, output: branch_outputs.append(output)
        ),
        classifier._temporal_attention_pooling.register_forward_pre_hook(
            lambda _module, inputs: pooling_inputs.append(inputs)
        ),
    ]
    try:
        output = classifier(waveform, mask)
    finally:
        for handle in handles:
            handle.remove()

    assert len(branch_outputs) == 1
    assert len(pooling_inputs) == 1
    assert pooling_inputs[0][0] is branch_outputs[0].speech_sequence
    assert pooling_inputs[0][1] is branch_outputs[0].speech_mask
    assert output.speech_branch_output is branch_outputs[0]


def test_attention_pooling_matches_independent_weighted_sum_and_mask_contract() -> None:
    """Verify time softmax and weighted sum from controlled independent logits."""
    classifier = _make_classifier().eval()
    classifier._temporal_attention_pooling.score_network = _FirstCoordinateScorer()
    sequence = torch.tensor(
        [
            [[1.0, 2.0, 3.0, 4.0], [2.0, 0.0, -1.0, 1.0], [9.0, 9.0, 9.0, 9.0]],
            [[-1.0, 1.0, 2.0, 0.0], [7.0, 7.0, 7.0, 7.0], [8.0, 8.0, 8.0, 8.0]],
        ]
    )
    mask = torch.tensor([[True, True, False], [True, False, False]])

    embedding, weights = classifier._temporal_attention_pooling(sequence, mask)

    expected_first_weights = torch.softmax(torch.tensor([1.0, 2.0]), dim=0)
    expected_weights = torch.tensor(
        [
            [expected_first_weights[0], expected_first_weights[1], 0.0],
            [1.0, 0.0, 0.0],
        ]
    )
    torch.testing.assert_close(weights, expected_weights)
    assert torch.equal(weights[~mask], torch.zeros_like(weights[~mask]))
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
    assert weights[1, 0].item() == 1.0
    expected = torch.stack(
        (
            expected_first_weights[0] * sequence[0, 0]
            + expected_first_weights[1] * sequence[0, 1],
            sequence[1, 0],
        )
    )
    torch.testing.assert_close(embedding, expected)


def test_private_pooling_all_padding_and_arbitrary_padding_are_safe() -> None:
    """Return zero for all padding and ignore NaN/Inf/large padded values."""
    classifier = _make_classifier().eval()
    mask = torch.tensor([[True, False, False], [False, False, False]])
    baseline = torch.zeros((2, 3, SPEECH_DIM))
    baseline[0, 0] = torch.tensor([0.2, -0.1, 0.4, 0.3])
    changed = baseline.clone()
    changed[0, 1:] = torch.tensor(
        [[float("nan"), float("inf"), float("-inf"), 1.0e30]] * 2
    )
    changed[1] = torch.tensor(
        [[float("nan"), float("inf"), float("-inf"), 1.0e30]] * 3
    )

    baseline_embedding, baseline_weights = classifier._temporal_attention_pooling(
        baseline, mask
    )
    changed_embedding, changed_weights = classifier._temporal_attention_pooling(
        changed, mask
    )

    torch.testing.assert_close(changed_embedding, baseline_embedding)
    torch.testing.assert_close(changed_weights, baseline_weights)
    assert torch.equal(changed_embedding[1], torch.zeros(SPEECH_DIM))
    assert torch.equal(changed_weights[1], torch.zeros(3))


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf")])
def test_private_pooling_rejects_nonfinite_valid_values(invalid_value: float) -> None:
    """Reject non-finite data at a valid time position."""
    classifier = _make_classifier()
    sequence = torch.zeros((1, 2, SPEECH_DIM))
    sequence[0, 0, 0] = invalid_value
    with pytest.raises(ValueError, match="valid positions"):
        classifier._temporal_attention_pooling(
            sequence,
            torch.tensor([[True, False]]),
        )


def test_branch_output_type_and_contract_violations_fail_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject wrong output types, contradictory validity, and padding leakage."""
    waveform, mask = _right_padded_batch()
    classifier = _make_classifier().eval()
    monkeypatch.setattr(classifier.speech_branch, "forward", lambda *args, **kwargs: object())
    with pytest.raises(RuntimeError, match="AntiNoiseSpeechBranchOutput"):
        classifier(waveform, mask)

    classifier = _make_classifier().eval()
    original_forward = classifier.speech_branch.forward

    def invalid_validity(*args: object, **kwargs: object) -> AntiNoiseSpeechBranchOutput:
        output = original_forward(*args, **kwargs)  # type: ignore[arg-type]
        return replace(output, sample_valid=~output.sample_valid)

    monkeypatch.setattr(classifier.speech_branch, "forward", invalid_validity)
    with pytest.raises(RuntimeError, match="sample_valid"):
        classifier(waveform, mask)

    classifier = _make_classifier().eval()
    original_forward = classifier.speech_branch.forward

    def padding_leak(*args: object, **kwargs: object) -> AntiNoiseSpeechBranchOutput:
        output = original_forward(*args, **kwargs)  # type: ignore[arg-type]
        sequence = output.speech_sequence.clone()
        sequence[~output.speech_mask] = 1.0
        return replace(output, speech_sequence=sequence)

    monkeypatch.setattr(classifier.speech_branch, "forward", padding_leak)
    with pytest.raises(RuntimeError, match="exactly zero"):
        classifier(waveform, mask)


def test_derived_quadrants_use_public_api_order_and_retain_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Call the public derivation utility and retain both binary-head paths."""
    classifier = _make_classifier().eval()
    waveform, mask = _right_padded_batch()
    calls: list[tuple[Tensor, Tensor]] = []
    public_function = derive_quadrant_probabilities

    def recording_derivation(arousal: Tensor, valence: Tensor) -> Tensor:
        calls.append((arousal, valence))
        return public_function(arousal, valence)

    monkeypatch.setattr(
        classifier_module,
        "derive_quadrant_probabilities",
        recording_derivation,
    )
    output = classifier(waveform, mask)
    assert calls == [(output.arousal_probabilities, output.valence_probabilities)]
    independent_reference = public_function(
        output.arousal_probabilities,
        output.valence_probabilities,
    )
    torch.testing.assert_close(output.quadrant_probabilities, independent_reference)

    output.arousal_logits.retain_grad()
    output.valence_logits.retain_grad()
    coefficients = torch.tensor([0.0, 1.0, 2.0, 4.0])
    (output.quadrant_probabilities * coefficients).sum().backward()
    assert output.arousal_logits.grad is not None
    assert output.valence_logits.grad is not None
    assert bool(output.arousal_logits.grad.abs().sum() > 0)
    assert bool(output.valence_logits.grad.abs().sum() > 0)


def test_binary_probabilities_are_softmax_of_unsquashed_independent_logits() -> None:
    """Expose raw logits and derive each binary distribution with softmax."""
    classifier = _make_classifier().eval()
    waveform, mask = _right_padded_batch()
    output = classifier(waveform, mask)

    torch.testing.assert_close(
        output.arousal_probabilities,
        torch.softmax(output.arousal_logits, dim=-1),
    )
    torch.testing.assert_close(
        output.valence_probabilities,
        torch.softmax(output.valence_logits, dim=-1),
    )
    assert output.arousal_logits is not output.valence_logits


def test_independent_quadrant_logits_do_not_replace_derived_probabilities() -> None:
    """Keep derived probabilities authoritative when the ablation head is enabled."""
    classifier = _make_classifier(independent_quadrant=True).eval()
    waveform, mask = _right_padded_batch()
    assert classifier.quadrant_head is not None
    with torch.no_grad():
        classifier.quadrant_head.weight.zero_()
        classifier.quadrant_head.bias.copy_(torch.tensor([20.0, -20.0, -20.0, -20.0]))

    output = classifier(waveform, mask)

    assert output.quadrant_logits is not None
    assert output.quadrant_logits.shape == (2, 4)
    expected = derive_quadrant_probabilities(
        output.arousal_probabilities,
        output.valence_probabilities,
    )
    torch.testing.assert_close(output.quadrant_probabilities, expected)
    assert not torch.allclose(
        output.quadrant_probabilities,
        torch.softmax(output.quadrant_logits, dim=-1),
    )


def test_attention_classifier_heads_and_branch_receive_nonzero_gradients() -> None:
    """Backpropagate both binary tasks through pooling and major branch paths."""
    classifier = _make_classifier().train()
    waveform, mask = _right_padded_batch()
    output = classifier(waveform, mask)
    loss = class_weighted_cross_entropy(
        output.arousal_logits,
        torch.tensor([0, 1]),
    ) + class_weighted_cross_entropy(
        output.valence_logits,
        torch.tensor([1, 0]),
    )
    loss.backward()

    assert bool(torch.isfinite(loss))
    _assert_finite_nonzero_gradient(classifier._temporal_attention_pooling)
    _assert_finite_nonzero_gradient(classifier.classifier_trunk)
    _assert_finite_nonzero_gradient(classifier.arousal_head)
    _assert_finite_nonzero_gradient(classifier.valence_head)
    _assert_finite_nonzero_gradient(
        classifier.speech_branch.emotion_representation_learner
    )
    _assert_finite_nonzero_gradient(classifier.speech_branch.adaptive_modulation)
    _assert_finite_nonzero_gradient(classifier.speech_branch.hierarchical_fusion)
    _assert_finite_nonzero_gradient(classifier.speech_branch.noise_condition_encoder)


def test_existing_losses_support_classifier_outputs_and_all_ignored_targets() -> None:
    """Reuse CE/Focal APIs without embedding any loss in classifier forward."""
    classifier = _make_classifier(independent_quadrant=True).eval()
    waveform, mask = _right_padded_batch()
    output = classifier(waveform, mask)
    targets = torch.tensor([0, 1])
    arousal_ce = class_weighted_cross_entropy(output.arousal_logits, targets)
    valence_focal = multiclass_focal_loss(
        output.valence_logits,
        targets,
        gamma=2.0,
    )
    ignored = class_weighted_cross_entropy(
        output.arousal_logits,
        torch.full((2,), -100, dtype=torch.long),
    )

    assert arousal_ce.ndim == 0 and bool(torch.isfinite(arousal_ce))
    assert valence_focal.ndim == 0 and bool(torch.isfinite(valence_focal))
    assert ignored.item() == 0.0
    ignored.backward()
    assert output.arousal_logits.grad_fn is not None


@pytest.mark.parametrize("independent_quadrant", [False, True])
def test_state_dict_round_trip_and_configuration_difference(
    independent_quadrant: bool,
) -> None:
    """Round-trip each explicit head configuration with deterministic eval output."""
    source = _make_classifier(
        independent_quadrant=independent_quadrant,
        dropout=0.2,
    ).eval()
    target = _make_classifier(
        independent_quadrant=independent_quadrant,
        dropout=0.2,
    ).eval()
    target.load_state_dict(source.state_dict())
    waveform, mask = _right_padded_batch()

    expected = source(waveform, mask)
    actual = target(waveform, mask)

    for actual_tensor, expected_tensor in (
        (actual.arousal_logits, expected.arousal_logits),
        (actual.valence_logits, expected.valence_logits),
        (actual.quadrant_probabilities, expected.quadrant_probabilities),
        (actual.speech_embedding, expected.speech_embedding),
        (actual.temporal_attention_weights, expected.temporal_attention_weights),
    ):
        torch.testing.assert_close(actual_tensor, expected_tensor)
    if independent_quadrant:
        assert actual.quadrant_logits is not None
        assert expected.quadrant_logits is not None
        torch.testing.assert_close(actual.quadrant_logits, expected.quadrant_logits)
    else:
        assert actual.quadrant_logits is None


def test_checkpoint_head_configuration_mismatch_is_explicit() -> None:
    """Let strict state loading report missing or unexpected quadrant keys."""
    default = _make_classifier()
    independent = _make_classifier(independent_quadrant=True)
    with pytest.raises(RuntimeError, match="Missing key"):
        independent.load_state_dict(default.state_dict())
    with pytest.raises(RuntimeError, match="Unexpected key"):
        default.load_state_dict(independent.state_dict())


def test_train_eval_mode_propagation_and_determinism() -> None:
    """Preserve frozen/unfrozen WavLM mode rules through the classifier."""
    frozen = _make_classifier(freeze_wavlm=True, dropout=0.4)
    frozen.train()
    assert frozen.training
    assert frozen.speech_branch.training
    assert not frozen.speech_branch.wavlm_encoder.model.training
    for trainable_component in (
        frozen._temporal_attention_pooling,
        frozen.classifier_trunk,
        frozen.arousal_head,
        frozen.valence_head,
        frozen.speech_branch.noise_condition_encoder,
        frozen.speech_branch.emotion_representation_learner,
        frozen.speech_branch.adaptive_modulation,
        frozen.speech_branch.hierarchical_fusion,
        frozen.speech_branch.reliability_estimator,
    ):
        assert trainable_component.training

    unfrozen = _make_classifier(freeze_wavlm=False, dropout=0.4)
    unfrozen.train()
    assert unfrozen.speech_branch.wavlm_encoder.model.training
    unfrozen.eval()
    assert not any(module.training for module in unfrozen.modules())
    waveform, mask = _right_padded_batch()
    first = unfrozen(waveform, mask)
    second = unfrozen(waveform, mask)
    torch.testing.assert_close(first.arousal_logits, second.arousal_logits)
    torch.testing.assert_close(
        first.temporal_attention_weights,
        second.temporal_attention_weights,
    )


def test_wavlm_freeze_state_is_defined_by_construction_not_state_dict() -> None:
    """Keep the target constructor's freeze policy after loading tensor state."""
    frozen = _make_classifier(freeze_wavlm=True)
    unfrozen = _make_classifier(freeze_wavlm=False)

    unfrozen.load_state_dict(frozen.state_dict())
    unfrozen.train()

    assert unfrozen.speech_branch.wavlm_encoder.model.training
    assert all(
        parameter.requires_grad
        for parameter in unfrozen.speech_branch.wavlm_encoder.model.parameters()
    )


def test_train_dropout_can_change_outputs() -> None:
    """Exercise train-time stochasticity without changing mask constraints."""
    classifier = _make_classifier(dropout=0.5).train()
    waveform, mask = _right_padded_batch()
    outputs = [classifier(waveform, mask).arousal_logits for _ in range(4)]
    assert any(not torch.equal(outputs[0], candidate) for candidate in outputs[1:])


def test_padding_waveform_nan_is_ignored_and_inputs_remain_unchanged() -> None:
    """Keep arbitrary raw padding from changing classifier outputs."""
    classifier = _make_classifier().eval()
    baseline_waveform, mask = _right_padded_batch()
    changed_waveform, _ = _right_padded_batch()
    changed_waveform[1, 3:] = torch.tensor(
        [float("nan"), float("inf"), float("-inf"), 1.0e30]
    )
    original = changed_waveform.clone()
    baseline = classifier(baseline_waveform, mask)
    changed = classifier(changed_waveform, mask)

    torch.testing.assert_close(changed.arousal_logits, baseline.arousal_logits)
    torch.testing.assert_close(changed.valence_logits, baseline.valence_logits)
    torch.testing.assert_close(changed.speech_embedding, baseline.speech_embedding)
    torch.testing.assert_close(changed_waveform, original, equal_nan=True)


def test_quality_inputs_are_forwarded_and_score_semantics_preserved() -> None:
    """Pass quality observations through the classifier without synthesis."""
    classifier = _make_classifier(with_quality=True).eval()
    waveform, mask = _right_padded_batch()
    features = torch.tensor([[0.8, 0.1], [0.4, 0.3]])
    prior = torch.tensor([[0.25], [0.75]])
    original_features = features.clone()
    original_prior = prior.clone()
    output = classifier(
        waveform,
        mask,
        speech_quality_features=features,
        speech_quality_prior=prior,
    )

    assert output.speech_branch_output.reliability_score_type == (
        "quality_adjusted_reliability"
    )
    assert output.speech_branch_output.quality_prior is prior
    assert torch.equal(features, original_features)
    assert torch.equal(prior, original_prior)

    without_prior = classifier(
        waveform,
        mask,
        speech_quality_features=features,
    )
    assert without_prior.speech_branch_output.reliability_score_type == (
        "learned_gate_score"
    )
    assert without_prior.speech_branch_output.quality_prior is None


def test_frozen_wavlm_optimizer_step_updates_classifier_but_not_wavlm() -> None:
    """Run one real AdamW step while keeping frozen WavLM parameters unchanged."""
    classifier = _make_classifier(freeze_wavlm=True).train()
    waveform, mask = _right_padded_batch()
    wavlm = classifier.speech_branch.wavlm_encoder.model
    wavlm_before = _parameter_snapshot(wavlm)
    head_before = _parameter_snapshot(classifier.arousal_head)
    pooling_before = _parameter_snapshot(classifier._temporal_attention_pooling)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in classifier.parameters() if parameter.requires_grad),
        lr=1.0e-3,
    )

    output = classifier(waveform, mask)
    loss = class_weighted_cross_entropy(
        output.arousal_logits,
        torch.tensor([0, 1]),
    ) + class_weighted_cross_entropy(
        output.valence_logits,
        torch.tensor([1, 0]),
    )
    loss.backward()

    assert all(parameter.grad is None for parameter in wavlm.parameters())
    _assert_finite_nonzero_gradient(classifier.arousal_head)
    _assert_finite_nonzero_gradient(classifier._temporal_attention_pooling)
    changed_head_candidates = {
        name
        for name, parameter in classifier.arousal_head.named_parameters()
        if parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
    }
    changed_pooling_candidates = {
        name
        for name, parameter in classifier._temporal_attention_pooling.named_parameters()
        if parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
    }
    optimizer.step()
    assert any(
        not torch.equal(parameter.detach(), head_before[name])
        for name, parameter in classifier.arousal_head.named_parameters()
        if name in changed_head_candidates
    )
    assert any(
        not torch.equal(parameter.detach(), pooling_before[name])
        for name, parameter in classifier._temporal_attention_pooling.named_parameters()
        if name in changed_pooling_candidates
    )
    assert not _any_parameter_changed(wavlm, wavlm_before)
    assert all(bool(torch.isfinite(parameter).all()) for parameter in classifier.parameters())
    optimizer.zero_grad(set_to_none=True)
    assert all(
        parameter.grad is None
        for parameter in classifier.parameters()
        if parameter.requires_grad
    )


def test_unfrozen_wavlm_optimizer_step_updates_real_wavlm_parameters() -> None:
    """Backpropagate to and update at least one actual WavLM parameter."""
    classifier = _make_classifier(freeze_wavlm=False).train()
    waveform, mask = _right_padded_batch()
    wavlm = classifier.speech_branch.wavlm_encoder.model
    wavlm_before = _parameter_snapshot(wavlm)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=1.0e-3)

    output = classifier(waveform, mask)
    loss = class_weighted_cross_entropy(
        output.arousal_logits,
        torch.tensor([0, 1]),
    ) + class_weighted_cross_entropy(
        output.valence_logits,
        torch.tensor([1, 0]),
    )
    loss.backward()
    wavlm_gradients = [
        parameter.grad for parameter in wavlm.parameters() if parameter.grad is not None
    ]
    assert wavlm_gradients
    assert all(bool(torch.isfinite(gradient).all()) for gradient in wavlm_gradients)
    assert any(bool(gradient.abs().sum() > 0) for gradient in wavlm_gradients)
    nonzero_gradient_names = {
        name
        for name, parameter in wavlm.named_parameters()
        if parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
    }
    optimizer.step()

    assert any(
        not torch.equal(parameter.detach(), wavlm_before[name])
        for name, parameter in wavlm.named_parameters()
        if name in nonzero_gradient_names
    )
    assert all(bool(torch.isfinite(parameter).all()) for parameter in classifier.parameters())


def test_no_pretrained_lookup_and_scope_remains_classifier_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Avoid network lookup and keep stage 7 free of later-stage constructs."""

    def forbidden_pretrained(*args: object, **kwargs: object) -> None:
        raise AssertionError("from_pretrained must not be called")

    monkeypatch.setattr(WavLMModel, "from_pretrained", forbidden_pretrained)
    classifier = _make_classifier()
    waveform, mask = _right_padded_batch()
    classifier(waveform, mask)

    source = inspect.getsource(classifier_module).lower()
    forbidden_business_identifiers = (
        "clean_speech",
        "reconstruct_waveform",
        "denoise_output",
        "noise_subtraction",
        "speech_enhancement",
    )
    for identifier in forbidden_business_identifiers:
        assert identifier not in source
    for out_of_scope_name in (
        "dataset",
        "optimizer",
        "physiology",
        "training_loop",
        "evaluation_loop",
    ):
        assert out_of_scope_name not in source
