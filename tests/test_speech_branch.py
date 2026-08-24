"""Offline CPU integration tests for the complete speech representation branch."""

import inspect
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from transformers import WavLMConfig, WavLMModel

import emotion_model.speech.speech_branch as branch_module
from emotion_model.speech import (
    AdaptiveFeatureModulation,
    AdaptiveFeatureModulationOutput,
    AntiNoiseSpeechBranch,
    AntiNoiseSpeechBranchOutput,
    EmotionRepresentationLearner,
    EmotionRepresentationOutput,
    HierarchicalFeatureFusion,
    HierarchicalFeatureFusionOutput,
    NoiseConditionEncoder,
    NoiseConditionOutput,
    SpeechReliabilityEstimator,
    SpeechReliabilityOutput,
    WavLMEncoder,
    WavLMEncoderOutput,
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
    """Create a local random 12-layer WavLM without pretrained weights."""
    torch.manual_seed(107)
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
    """Construct the complete branch from dependency-injected compact modules."""
    quality_dim = QUALITY_DIM if with_quality else None
    return AntiNoiseSpeechBranch(
        WavLMEncoder(
            _make_tiny_wavlm(),
            freeze_wavlm=freeze_wavlm,
        ),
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
            residual_scale_init=0.1,
        ),
        HierarchicalFeatureFusion(
            WAVLM_DIM,
            SPEECH_DIM,
            NOISE_DIM,
            weighting_mode="dynamic",
            fusion_hidden_dim=5,
            dropout=dropout,
            residual_scale_init=0.1,
        ),
        SpeechReliabilityEstimator(
            SPEECH_DIM,
            NOISE_DIM,
            quality_feature_dim=quality_dim,
            hidden_dim=5,
            dropout=dropout,
        ),
    )


def _right_padded_batch(*, padding_value: float = 0.0) -> tuple[Tensor, Tensor]:
    """Return waveform [2, 7] and two different valid-prefix lengths."""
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


def _quality_features() -> Tensor:
    """Return two observable quality-feature rows."""
    return torch.tensor([[0.8, 0.1], [0.35, 0.4]])


def _quality_prior() -> Tensor:
    """Return an interior quality prior."""
    return torch.tensor([[0.25], [0.75]])


def _assert_module_has_finite_nonzero_gradient(module: nn.Module) -> None:
    """Require at least one finite nonzero parameter gradient."""
    gradients = [
        parameter.grad
        for parameter in module.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    assert gradients
    assert all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
    assert any(bool(gradient.abs().sum() > 0) for gradient in gradients)


def test_constructor_registers_injected_components_and_complete_state() -> None:
    """Register the exact injected modules without replacements or lazy layers."""
    branch = _make_branch()
    children = dict(branch.named_children())
    state_names = tuple(branch.state_dict())

    assert children["wavlm_encoder"] is branch.wavlm_encoder
    assert children["noise_condition_encoder"] is branch.noise_condition_encoder
    assert (
        children["emotion_representation_learner"]
        is branch.emotion_representation_learner
    )
    assert children["adaptive_modulation"] is branch.adaptive_modulation
    assert children["hierarchical_fusion"] is branch.hierarchical_fusion
    assert children["reliability_estimator"] is branch.reliability_estimator
    for child_name in children:
        assert any(name.startswith(f"{child_name}.") for name in state_names)
    assert not any(isinstance(module, nn.LazyLinear) for module in branch.modules())


@pytest.mark.parametrize(
    "component_name",
    [
        "wavlm_encoder",
        "noise_condition_encoder",
        "emotion_representation_learner",
        "adaptive_modulation",
        "hierarchical_fusion",
        "reliability_estimator",
    ],
)
def test_constructor_rejects_wrong_component_types(component_name: str) -> None:
    """Reject invalid dependencies with the component name in the error."""
    valid = _make_branch()
    arguments: dict[str, Any] = {
        "wavlm_encoder": valid.wavlm_encoder,
        "noise_condition_encoder": valid.noise_condition_encoder,
        "emotion_representation_learner": valid.emotion_representation_learner,
        "adaptive_modulation": valid.adaptive_modulation,
        "hierarchical_fusion": valid.hierarchical_fusion,
        "reliability_estimator": valid.reliability_estimator,
    }
    arguments[component_name] = object()

    with pytest.raises(TypeError, match=component_name):
        AntiNoiseSpeechBranch(**arguments)


def test_constructor_rejects_incompatible_dimensions_and_quality_contracts() -> None:
    """Fail early for public dimension and shared-quality mismatches."""
    valid = _make_branch()
    with pytest.raises(ValueError, match="adaptive_modulation.feature_dim"):
        AntiNoiseSpeechBranch(
            valid.wavlm_encoder,
            valid.noise_condition_encoder,
            valid.emotion_representation_learner,
            AdaptiveFeatureModulation(5, NOISE_DIM),
            valid.hierarchical_fusion,
            valid.reliability_estimator,
        )

    quality_reliability = SpeechReliabilityEstimator(
        SPEECH_DIM,
        NOISE_DIM,
        quality_feature_dim=QUALITY_DIM,
    )
    with pytest.raises(ValueError, match="same quality_feature_dim"):
        AntiNoiseSpeechBranch(
            valid.wavlm_encoder,
            valid.noise_condition_encoder,
            valid.emotion_representation_learner,
            valid.adaptive_modulation,
            valid.hierarchical_fusion,
            quality_reliability,
        )


def test_forward_data_flow_shapes_h12_layers_and_shared_mask() -> None:
    """Prove the fixed H12 and H1--H12 data flow with one shared feature mask."""
    branch = _make_branch().eval()
    waveform, raw_mask = _right_padded_batch()
    captured_wavlm: list[WavLMEncoderOutput] = []
    captured_noise: list[tuple[object, ...]] = []
    captured_emotion: list[tuple[object, ...]] = []
    captured_modulation: list[tuple[object, ...]] = []
    captured_fusion: list[tuple[object, ...]] = []
    captured_reliability: list[tuple[object, ...]] = []
    captured_noise_outputs: list[NoiseConditionOutput] = []
    captured_emotion_outputs: list[EmotionRepresentationOutput] = []
    captured_modulation_outputs: list[AdaptiveFeatureModulationOutput] = []
    captured_fusion_outputs: list[HierarchicalFeatureFusionOutput] = []
    captured_reliability_outputs: list[SpeechReliabilityOutput] = []
    handles = [
        branch.wavlm_encoder.register_forward_hook(
            lambda _module, _inputs, output: captured_wavlm.append(output)
        ),
        branch.noise_condition_encoder.register_forward_pre_hook(
            lambda _module, inputs: captured_noise.append(inputs)
        ),
        branch.noise_condition_encoder.register_forward_hook(
            lambda _module, _inputs, output: captured_noise_outputs.append(output)
        ),
        branch.emotion_representation_learner.register_forward_pre_hook(
            lambda _module, inputs: captured_emotion.append(inputs)
        ),
        branch.emotion_representation_learner.register_forward_hook(
            lambda _module, _inputs, output: captured_emotion_outputs.append(
                output
            )
        ),
        branch.adaptive_modulation.register_forward_pre_hook(
            lambda _module, inputs: captured_modulation.append(inputs)
        ),
        branch.adaptive_modulation.register_forward_hook(
            lambda _module, _inputs, output: captured_modulation_outputs.append(
                output
            )
        ),
        branch.hierarchical_fusion.register_forward_pre_hook(
            lambda _module, inputs: captured_fusion.append(inputs)
        ),
        branch.hierarchical_fusion.register_forward_hook(
            lambda _module, _inputs, output: captured_fusion_outputs.append(output)
        ),
        branch.reliability_estimator.register_forward_pre_hook(
            lambda _module, inputs: captured_reliability.append(inputs)
        ),
        branch.reliability_estimator.register_forward_hook(
            lambda _module, _inputs, output: captured_reliability_outputs.append(
                output
            )
        ),
    ]
    try:
        output = branch(waveform, raw_mask)
    finally:
        for handle in handles:
            handle.remove()

    assert isinstance(output, AntiNoiseSpeechBranchOutput)
    assert len(captured_wavlm) == 1
    wavlm_output = captured_wavlm[0]
    feature_mask = wavlm_output.feature_attention_mask
    assert len(wavlm_output.hidden_states) == NUM_LAYERS
    assert captured_noise[0][0] is wavlm_output.hidden_states
    assert captured_fusion[0][0] is wavlm_output.hidden_states
    assert captured_emotion[0][0] is wavlm_output.last_hidden_state
    assert captured_emotion[0][0] is wavlm_output.hidden_states[11]
    for captured_inputs, mask_index in (
        (captured_noise[0], 1),
        (captured_emotion[0], 1),
        (captured_modulation[0], 2),
        (captured_fusion[0], 2),
        (captured_reliability[0], 2),
    ):
        assert captured_inputs[mask_index] is feature_mask
    assert len(captured_noise_outputs) == 1
    assert len(captured_emotion_outputs) == 1
    assert len(captured_modulation_outputs) == 1
    assert len(captured_fusion_outputs) == 1
    assert len(captured_reliability_outputs) == 1
    noise_output = captured_noise_outputs[0]
    emotion_output = captured_emotion_outputs[0]
    modulation_output = captured_modulation_outputs[0]
    fusion_output = captured_fusion_outputs[0]
    reliability_output = captured_reliability_outputs[0]

    assert output.speech_sequence.shape == (2, 3, SPEECH_DIM)
    assert output.speech_mask is feature_mask
    assert output.speech_mask.dtype == torch.bool
    assert torch.equal(
        output.speech_mask,
        torch.tensor([[True, True, True], [True, False, False]]),
    )
    assert output.noise_condition.shape == (2, NOISE_DIM)
    assert output.speech_reliability.shape == (2, 1)
    assert output.speech_layer_weights.shape == (2, NUM_LAYERS)
    assert output.noise_layer_weights.shape == (2, NUM_LAYERS)
    assert output.reliability_correction.shape == (2, 1)
    assert torch.equal(output.sample_valid, torch.ones(2, dtype=torch.bool))
    torch.testing.assert_close(output.speech_layer_weights.sum(dim=1), torch.ones(2))
    torch.testing.assert_close(output.noise_layer_weights.sum(dim=1), torch.ones(2))
    assert bool((output.speech_reliability >= 0.0).all())
    assert bool((output.speech_reliability <= 1.0).all())
    assert output.reliability_score_type == "learned_gate_score"
    assert output.quality_prior is None
    assert output.speech_sequence is fusion_output.speech_sequence
    assert output.speech_layer_weights is fusion_output.speech_layer_weights
    assert output.noise_condition is noise_output.noise_condition
    assert output.noise_layer_weights is noise_output.noise_layer_weights
    assert output.speech_reliability is reliability_output.speech_reliability
    assert output.reliability_correction is reliability_output.learned_correction
    assert output.quality_prior is reliability_output.quality_prior
    assert captured_modulation[0][0] is emotion_output.emotion_feature
    assert captured_fusion[0][1] is modulation_output.modulated_feature
    assert torch.equal(
        output.speech_sequence[~output.speech_mask],
        torch.zeros_like(output.speech_sequence[~output.speech_mask]),
    )
    for tensor in (
        output.speech_sequence,
        output.noise_condition,
        output.speech_reliability,
        output.speech_layer_weights,
        output.noise_layer_weights,
    ):
        assert bool(torch.isfinite(tensor).all())
    with pytest.raises(FrozenInstanceError):
        output.reliability_score_type = "changed"


def test_padding_nan_is_ignored_and_raw_inputs_are_not_modified() -> None:
    """Keep arbitrary raw padding from contaminating any public branch output."""
    branch = _make_branch().eval()
    baseline_waveform, mask = _right_padded_batch()
    changed_waveform, _ = _right_padded_batch()
    changed_waveform[1, 3:] = torch.tensor(
        [float("nan"), float("inf"), float("-inf"), 1.0e30]
    )
    original_waveform = changed_waveform.clone()
    original_mask = mask.clone()

    baseline = branch(baseline_waveform, mask)
    changed = branch(changed_waveform, mask)

    for actual, expected in (
        (changed.speech_sequence, baseline.speech_sequence),
        (changed.noise_condition, baseline.noise_condition),
        (changed.speech_reliability, baseline.speech_reliability),
        (changed.speech_layer_weights, baseline.speech_layer_weights),
        (changed.noise_layer_weights, baseline.noise_layer_weights),
    ):
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(changed_waveform, original_waveform, equal_nan=True)
    assert torch.equal(mask, original_mask)


@pytest.mark.parametrize(
    ("waveform", "mask", "message"),
    [
        (
            torch.ones((1, 7)),
            torch.tensor([[True, False, True, False, False, False, False]]),
            "internal",
        ),
        (
            torch.ones((1, 3)),
            torch.zeros((1, 3), dtype=torch.bool),
            "fully padded",
        ),
        (
            torch.ones((1, 2)),
            torch.ones((1, 2), dtype=torch.bool),
            "too short",
        ),
    ],
)
def test_invalid_raw_speech_contract_is_inherited_from_wavlm(
    waveform: Tensor,
    mask: Tensor,
    message: str,
) -> None:
    """Inherit hole, missing-speech, and convolution-length rejection."""
    with pytest.raises(ValueError, match=message):
        _make_branch()(waveform, mask)


def test_branch_rejects_optional_input_batch_broadcasting() -> None:
    """Reject optional inputs whose batch would otherwise broadcast."""
    branch = _make_branch(with_quality=True)
    waveform, mask = _right_padded_batch()

    with pytest.raises(ValueError, match="speech_quality_features batch"):
        branch(
            waveform,
            mask,
            speech_quality_features=torch.ones((1, QUALITY_DIM)),
        )
    with pytest.raises(ValueError, match="speech_quality_prior batch"):
        branch(
            waveform,
            mask,
            speech_quality_prior=torch.ones((1, 1)),
        )


def test_quality_features_and_prior_follow_only_authorized_paths() -> None:
    """Pass shared quality features twice and prior only to reliability."""
    branch = _make_branch(with_quality=True).eval()
    waveform, mask = _right_padded_batch()
    features = _quality_features()
    prior = _quality_prior()
    original_features = features.clone()
    original_prior = prior.clone()
    captured_noise: list[tuple[object, ...]] = []
    captured_reliability: list[tuple[object, ...]] = []
    handles = [
        branch.noise_condition_encoder.register_forward_pre_hook(
            lambda _module, inputs: captured_noise.append(inputs)
        ),
        branch.reliability_estimator.register_forward_pre_hook(
            lambda _module, inputs: captured_reliability.append(inputs)
        ),
    ]
    try:
        output = branch(
            waveform,
            mask,
            speech_quality_features=features,
            speech_quality_prior=prior,
        )
    finally:
        for handle in handles:
            handle.remove()

    assert captured_noise[0][2] is features
    assert len(captured_noise[0]) == 3
    assert captured_reliability[0][3] is features
    assert captured_reliability[0][4] is prior
    assert output.reliability_score_type == "quality_adjusted_reliability"
    assert output.quality_prior is prior
    torch.testing.assert_close(output.speech_reliability, prior)
    assert torch.equal(output.reliability_correction, torch.zeros((2, 1)))
    assert torch.equal(features, original_features)
    assert torch.equal(prior, original_prior)

    different_prior = torch.tensor([[0.4], [0.6]])
    changed = branch(
        waveform,
        mask,
        speech_quality_features=features,
        speech_quality_prior=different_prior,
    )
    torch.testing.assert_close(changed.noise_condition, output.noise_condition)
    torch.testing.assert_close(
        changed.noise_layer_weights,
        output.noise_layer_weights,
    )


def test_configured_quality_features_may_be_omitted_without_synthesis() -> None:
    """Allow both configured components to use their documented no-feature path."""
    branch = _make_branch(with_quality=True).eval()
    waveform, mask = _right_padded_batch()

    output = branch(waveform, mask)

    assert output.quality_prior is None
    assert output.reliability_score_type == "learned_gate_score"


def test_invalid_quality_feature_and_prior_contracts_are_rejected() -> None:
    """Delegate exact optional input validation to the existing components."""
    waveform, mask = _right_padded_batch()
    with pytest.raises(ValueError, match="quality_feature_dim"):
        _make_branch()(waveform, mask, speech_quality_features=_quality_features())
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        _make_branch(with_quality=True)(
            waveform,
            mask,
            speech_quality_features=_quality_features(),
            speech_quality_prior=torch.tensor([[0.2], [1.1]]),
        )


def test_component_mask_and_validity_disagreement_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject contradictory downstream mask and sample-valid outputs."""
    branch = _make_branch().eval()
    waveform, mask = _right_padded_batch()
    original_emotion_forward = branch.emotion_representation_learner.forward

    def conflicting_emotion(
        hidden_state: Tensor,
        feature_attention_mask: Tensor,
    ) -> EmotionRepresentationOutput:
        output = original_emotion_forward(hidden_state, feature_attention_mask)
        return EmotionRepresentationOutput(
            emotion_feature=output.emotion_feature,
            feature_attention_mask=~output.feature_attention_mask,
            sample_valid=output.sample_valid,
        )

    monkeypatch.setattr(
        branch.emotion_representation_learner,
        "forward",
        conflicting_emotion,
    )
    with pytest.raises(RuntimeError, match="inconsistent with WavLMEncoder"):
        branch(waveform, mask)

    branch = _make_branch().eval()
    original_noise_forward = branch.noise_condition_encoder.forward

    def conflicting_noise(
        hidden_states: object,
        feature_attention_mask: Tensor,
        speech_quality_features: Tensor | None = None,
    ) -> NoiseConditionOutput:
        output = original_noise_forward(
            hidden_states,  # type: ignore[arg-type]
            feature_attention_mask,
            speech_quality_features,
        )
        return NoiseConditionOutput(
            noise_condition=output.noise_condition,
            noise_layer_weights=output.noise_layer_weights,
            sample_valid=~output.sample_valid,
        )

    monkeypatch.setattr(
        branch.noise_condition_encoder,
        "forward",
        conflicting_noise,
    )
    with pytest.raises(RuntimeError, match="sample_valid inconsistent"):
        branch(waveform, mask)


def test_component_wrong_output_type_is_a_controlled_contract_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Convert an invalid component return type into a clear runtime error."""
    branch = _make_branch().eval()
    waveform, mask = _right_padded_batch()

    def invalid_noise_output(*args: object, **kwargs: object) -> object:
        return object()

    monkeypatch.setattr(
        branch.noise_condition_encoder,
        "forward",
        invalid_noise_output,
    )

    with pytest.raises(RuntimeError, match="must return NoiseConditionOutput"):
        branch(waveform, mask)


def test_reliability_score_type_must_match_prior_presence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a semantically contradictory reliability estimator output."""
    branch = _make_branch().eval()
    waveform, mask = _right_padded_batch()
    original_forward = branch.reliability_estimator.forward

    def conflicting_score_type(
        speech_sequence: Tensor,
        noise_condition: Tensor,
        speech_mask: Tensor,
        speech_quality_features: Tensor | None = None,
        speech_quality_prior: Tensor | None = None,
    ) -> SpeechReliabilityOutput:
        output = original_forward(
            speech_sequence,
            noise_condition,
            speech_mask,
            speech_quality_features,
            speech_quality_prior,
        )
        return SpeechReliabilityOutput(
            speech_reliability=output.speech_reliability,
            learned_correction=output.learned_correction,
            quality_prior=output.quality_prior,
            sample_valid=output.sample_valid,
            score_type="quality_adjusted_reliability",
        )

    monkeypatch.setattr(
        branch.reliability_estimator,
        "forward",
        conflicting_score_type,
    )

    with pytest.raises(RuntimeError, match="inconsistent with quality-prior"):
        branch(waveform, mask)


def test_frozen_and_unfrozen_train_eval_modes_propagate_correctly() -> None:
    """Preserve the injected WavLM encoder's special frozen train contract."""
    frozen = _make_branch(freeze_wavlm=True, dropout=0.2)
    frozen.train()

    assert frozen.training
    assert frozen.wavlm_encoder.training
    assert not frozen.wavlm_encoder.model.training
    assert all(
        not parameter.requires_grad
        for parameter in frozen.wavlm_encoder.model.parameters()
    )
    assert frozen.noise_condition_encoder.training
    assert frozen.emotion_representation_learner.training
    assert frozen.adaptive_modulation.training
    assert frozen.hierarchical_fusion.training
    assert frozen.reliability_estimator.training

    frozen.eval()
    assert all(not module.training for module in frozen.modules())

    unfrozen = _make_branch(freeze_wavlm=False, dropout=0.2)
    unfrozen.train()
    assert unfrozen.wavlm_encoder.training
    assert unfrozen.wavlm_encoder.model.training
    assert all(
        parameter.requires_grad
        for parameter in unfrozen.wavlm_encoder.model.parameters()
    )
    unfrozen.eval()
    assert not unfrozen.wavlm_encoder.model.training


def test_eval_is_deterministic_and_train_dropout_changes_outputs() -> None:
    """Keep evaluation deterministic while allowing training stochasticity."""
    branch = _make_branch(freeze_wavlm=True, dropout=0.6)
    waveform, mask = _right_padded_batch()

    branch.eval()
    first_eval = branch(waveform, mask)
    second_eval = branch(waveform, mask)
    branch.train()
    first_train = branch(waveform, mask)
    second_train = branch(waveform, mask)

    torch.testing.assert_close(first_eval.speech_sequence, second_eval.speech_sequence)
    torch.testing.assert_close(first_eval.noise_condition, second_eval.noise_condition)
    assert (
        not torch.allclose(first_train.speech_sequence, second_train.speech_sequence)
        or not torch.allclose(first_train.noise_condition, second_train.noise_condition)
    )


def test_frozen_branch_backward_reaches_all_trainable_component_boundaries() -> None:
    """Backpropagate through every trainable component while WavLM stays frozen."""
    branch = _make_branch(freeze_wavlm=True).train()
    waveform, mask = _right_padded_batch()
    output = branch(waveform, mask)
    sequence_coefficients = torch.arange(
        output.speech_sequence.numel(),
        dtype=output.speech_sequence.dtype,
    ).reshape_as(output.speech_sequence)
    layer_coefficients = torch.arange(NUM_LAYERS, dtype=torch.float32).unsqueeze(0)
    condition_coefficients = torch.arange(NOISE_DIM, dtype=torch.float32).unsqueeze(0)
    loss = (
        (output.speech_sequence * sequence_coefficients).sum()
        + (output.noise_condition * condition_coefficients).sum()
        + output.speech_reliability.sum()
        + (output.speech_layer_weights * layer_coefficients).sum()
        + (output.noise_layer_weights * layer_coefficients).sum()
    )

    loss.backward()

    assert all(parameter.grad is None for parameter in branch.wavlm_encoder.parameters())
    _assert_module_has_finite_nonzero_gradient(
        branch.emotion_representation_learner
    )
    _assert_module_has_finite_nonzero_gradient(
        branch.emotion_representation_learner.input_projection
    )
    _assert_module_has_finite_nonzero_gradient(
        branch.emotion_representation_learner.transformer_encoder
    )
    emotion_layer = (
        branch.emotion_representation_learner.transformer_encoder.layers[0]
    )
    _assert_module_has_finite_nonzero_gradient(emotion_layer.self_attn)
    _assert_module_has_finite_nonzero_gradient(emotion_layer.linear1)
    _assert_module_has_finite_nonzero_gradient(emotion_layer.linear2)
    _assert_module_has_finite_nonzero_gradient(branch.adaptive_modulation)
    gamma_output_layer = branch.adaptive_modulation.gamma_mlp[-1]
    beta_output_layer = branch.adaptive_modulation.beta_mlp[-1]
    assert isinstance(gamma_output_layer, nn.Linear)
    assert isinstance(beta_output_layer, nn.Linear)
    _assert_module_has_finite_nonzero_gradient(gamma_output_layer)
    _assert_module_has_finite_nonzero_gradient(beta_output_layer)
    for conditional_network in (
        branch.adaptive_modulation.gamma_mlp,
        branch.adaptive_modulation.beta_mlp,
    ):
        early_parameters = [
            parameter
            for module in list(conditional_network.children())[:-1]
            for parameter in module.parameters()
        ]
        assert early_parameters
        for parameter in early_parameters:
            assert parameter.grad is not None
            assert bool(torch.isfinite(parameter.grad).all())
            assert torch.equal(parameter.grad, torch.zeros_like(parameter.grad))
    _assert_module_has_finite_nonzero_gradient(branch.hierarchical_fusion)
    for projection in branch.hierarchical_fusion.layer_projections:
        _assert_module_has_finite_nonzero_gradient(projection)
    _assert_module_has_finite_nonzero_gradient(
        branch.hierarchical_fusion.fusion_network
    )
    assert branch.hierarchical_fusion.dynamic_weighting is not None
    _assert_module_has_finite_nonzero_gradient(
        branch.hierarchical_fusion.dynamic_weighting
    )
    _assert_module_has_finite_nonzero_gradient(branch.reliability_estimator)
    reliability_early_parameters = [
        parameter
        for module in list(
            branch.reliability_estimator.context_network.children()
        )[:-1]
        for parameter in module.parameters()
    ]
    assert reliability_early_parameters
    for parameter in reliability_early_parameters:
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad).all())
        assert torch.equal(parameter.grad, torch.zeros_like(parameter.grad))
    _assert_module_has_finite_nonzero_gradient(branch.noise_condition_encoder)
    _assert_module_has_finite_nonzero_gradient(
        branch.noise_condition_encoder.layer_projection
    )
    _assert_module_has_finite_nonzero_gradient(
        branch.noise_condition_encoder.layer_attention
    )
    reliability_output_layer = branch.reliability_estimator.context_network[-1]
    assert isinstance(reliability_output_layer, nn.Linear)
    assert reliability_output_layer.weight.grad is not None
    assert bool(reliability_output_layer.weight.grad.abs().sum() > 0)
    assert branch.adaptive_modulation.residual_scale.grad is not None
    assert torch.equal(
        branch.adaptive_modulation.residual_scale.grad,
        torch.zeros_like(branch.adaptive_modulation.residual_scale.grad),
    )


def test_unfrozen_branch_backward_reaches_real_wavlm_and_downstream_modules() -> None:
    """Reach actual WavLM parameters and all main downstream modules."""
    branch = _make_branch(freeze_wavlm=False).train()
    waveform, mask = _right_padded_batch()
    output = branch(waveform, mask)
    coefficients = torch.arange(
        output.speech_sequence.numel(),
        dtype=output.speech_sequence.dtype,
    ).reshape_as(output.speech_sequence)
    loss = (
        (output.speech_sequence * coefficients).sum()
        + output.noise_condition.square().sum()
        + output.speech_reliability.sum()
    )

    loss.backward()

    wavlm_gradients = [
        parameter.grad
        for parameter in branch.wavlm_encoder.model.parameters()
        if parameter.grad is not None
    ]
    assert wavlm_gradients
    assert all(bool(torch.isfinite(gradient).all()) for gradient in wavlm_gradients)
    assert any(bool(gradient.abs().sum() > 0) for gradient in wavlm_gradients)
    _assert_module_has_finite_nonzero_gradient(
        branch.emotion_representation_learner
    )
    _assert_module_has_finite_nonzero_gradient(branch.hierarchical_fusion)
    _assert_module_has_finite_nonzero_gradient(branch.noise_condition_encoder)


def test_branch_state_dict_round_trip_preserves_eval_outputs() -> None:
    """Restore all six injected components and reproduce compact outputs."""
    source = _make_branch(with_quality=True, dropout=0.2).eval()
    saved_state = {
        name: value.detach().clone()
        for name, value in source.state_dict().items()
    }
    restored = _make_branch(with_quality=True, dropout=0.2).eval()
    load_result = restored.load_state_dict(saved_state)
    waveform, mask = _right_padded_batch()
    features = _quality_features()
    prior = _quality_prior()

    expected = source(
        waveform,
        mask,
        speech_quality_features=features,
        speech_quality_prior=prior,
    )
    actual = restored(
        waveform,
        mask,
        speech_quality_features=features,
        speech_quality_prior=prior,
    )

    assert load_result.missing_keys == []
    assert load_result.unexpected_keys == []
    for actual_tensor, expected_tensor in (
        (actual.speech_sequence, expected.speech_sequence),
        (actual.speech_mask, expected.speech_mask),
        (actual.noise_condition, expected.noise_condition),
        (actual.speech_reliability, expected.speech_reliability),
        (actual.speech_layer_weights, expected.speech_layer_weights),
        (actual.noise_layer_weights, expected.noise_layer_weights),
        (actual.sample_valid, expected.sample_valid),
        (actual.reliability_correction, expected.reliability_correction),
    ):
        torch.testing.assert_close(actual_tensor, expected_tensor)
    assert actual.reliability_score_type == expected.reliability_score_type
    assert actual.quality_prior is prior


def test_state_dict_does_not_override_constructor_freeze_configuration() -> None:
    """Keep WavLM freezing as constructor state rather than tensor state."""
    frozen = _make_branch(freeze_wavlm=True).eval()
    unfrozen = _make_branch(freeze_wavlm=False).eval()

    load_result = unfrozen.load_state_dict(frozen.state_dict())

    assert load_result.missing_keys == []
    assert load_result.unexpected_keys == []
    assert frozen.wavlm_encoder.freeze_wavlm
    assert not unfrozen.wavlm_encoder.freeze_wavlm
    assert all(
        not parameter.requires_grad
        for parameter in frozen.wavlm_encoder.model.parameters()
    )
    assert all(
        parameter.requires_grad
        for parameter in unfrozen.wavlm_encoder.model.parameters()
    )


def test_construction_never_calls_pretrained_or_network_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Construct every dependency from local random configuration only."""

    def fail_from_pretrained(*args: object, **kwargs: object) -> None:
        raise AssertionError("from_pretrained must not be called")

    monkeypatch.setattr(WavLMModel, "from_pretrained", fail_from_pretrained)

    branch = _make_branch()

    assert isinstance(branch.wavlm_encoder.model, WavLMModel)


def test_stage_six_c_source_excludes_out_of_scope_identifiers() -> None:
    """Exclude enhancement, classifier, data, training, and multimodal assembly."""
    source = inspect.getsource(branch_module)
    prohibited_identifiers = (
        "clean" + "_speech",
        "reconstruct" + "_waveform",
        "denoise" + "_output",
        "noise" + "_subtraction",
        "speech" + "_enhancement",
        "SpeechEmotion" + "Classifier",
        "Dataset",
        "Training" + "Loop",
        "Physiology" + "Branch",
        "Multimodal" + "Model",
    )

    assert all(identifier not in source for identifier in prohibited_identifiers)
