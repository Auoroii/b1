"""Mask-safe temporal speech emotion representation learning."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emotion_model.common import (
    apply_query_mask,
    valid_to_key_padding_mask,
    validate_sequence_mask,
)


def _validate_positive_int(value: int, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer; received {value!r}.")
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero; received {value}.")


def _validate_dropout(dropout: float) -> float:
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
        raise TypeError(f"dropout must be a real number; received {dropout!r}.")
    normalized_dropout = float(dropout)
    if not 0.0 <= normalized_dropout <= 1.0:
        raise ValueError(
            "dropout must be between 0 and 1 inclusive; "
            f"received {normalized_dropout}."
        )
    return normalized_dropout


@dataclass(frozen=True)
class EmotionRepresentationOutput:
    """Mask-safe temporal emotion features.

    Attributes:
        emotion_feature: Floating-point tensor with shape
            ``[B, T_s, speech_hidden_dim]``. Invalid query positions and fully
            padded samples are exact finite zeros.
        feature_attention_mask: Boolean tensor with shape ``[B, T_s]`` using
            project semantics: ``True`` is valid and ``False`` is padding.
        sample_valid: Boolean tensor with shape ``[B]``. It is ``True`` exactly
            when the corresponding mask row contains at least one valid frame.
    """

    emotion_feature: Tensor
    feature_attention_mask: Tensor
    sample_valid: Tensor


class EmotionRepresentationLearner(nn.Module):
    """Learn compact temporal speech emotion features without time pooling.

    Args:
        input_dim: Input WavLM feature dimension in ``[B, T_s, input_dim]``.
        speech_hidden_dim: Transformer feature dimension in
            ``[B, T_s, speech_hidden_dim]``.
        num_layers: Number of compact Transformer encoder layers.
        num_attention_heads: Number of self-attention heads.
        feedforward_dim: Transformer feed-forward width. Defaults to
            ``4 * speech_hidden_dim``.
        dropout: Projection and Transformer dropout probability in ``[0, 1]``.

    Raises:
        TypeError: If numeric arguments have invalid types.
        ValueError: If dimensions are not positive, hidden size is not
            divisible by the head count, or dropout is outside its legal range.

    All modules are created in the constructor. The temporal dimension is
    retained; this module does not pool or classify the sequence.
    """

    def __init__(
        self,
        input_dim: int,
        speech_hidden_dim: int,
        *,
        num_layers: int = 1,
        num_attention_heads: int = 4,
        feedforward_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        _validate_positive_int(input_dim, name="input_dim")
        _validate_positive_int(speech_hidden_dim, name="speech_hidden_dim")
        _validate_positive_int(num_layers, name="num_layers")
        _validate_positive_int(
            num_attention_heads,
            name="num_attention_heads",
        )
        if speech_hidden_dim % num_attention_heads != 0:
            raise ValueError(
                "speech_hidden_dim must be divisible by num_attention_heads; "
                f"received {speech_hidden_dim} and {num_attention_heads}."
            )
        if feedforward_dim is None:
            feedforward_dim = 4 * speech_hidden_dim
        else:
            _validate_positive_int(feedforward_dim, name="feedforward_dim")
        dropout_probability = _validate_dropout(dropout)

        self.input_dim = input_dim
        self.speech_hidden_dim = speech_hidden_dim
        self.num_layers = num_layers
        self.num_attention_heads = num_attention_heads
        self.feedforward_dim = feedforward_dim

        self.input_projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, speech_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_probability),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=speech_hidden_dim,
            nhead=num_attention_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout_probability,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

    def _validate_inputs(
        self,
        hidden_state: Tensor,
        feature_attention_mask: Tensor,
    ) -> None:
        if not isinstance(hidden_state, Tensor):
            raise TypeError(
                "hidden_state must be a floating-point Tensor with shape "
                "[B, T_s, input_dim]."
            )
        if hidden_state.ndim != 3:
            raise ValueError(
                "hidden_state must have exact shape [B, T_s, input_dim]; "
                f"received {tuple(hidden_state.shape)}."
            )
        if not hidden_state.is_floating_point():
            raise TypeError(
                f"hidden_state must be floating point; received {hidden_state.dtype}."
            )
        if hidden_state.shape[-1] != self.input_dim:
            raise ValueError(
                "hidden_state feature dimension must match input_dim; "
                f"expected {self.input_dim}, received {hidden_state.shape[-1]}."
            )
        if not isinstance(feature_attention_mask, Tensor):
            raise TypeError(
                "feature_attention_mask must be a boolean Tensor with shape [B, T_s]."
            )
        validate_sequence_mask(hidden_state, feature_attention_mask)

        valid_element_mask = feature_attention_mask.unsqueeze(-1).expand_as(hidden_state)
        nonfinite_valid_values = valid_element_mask & ~torch.isfinite(hidden_state)
        if bool(nonfinite_valid_values.any()):
            raise ValueError(
                "hidden_state contains NaN or Inf at a valid feature position."
            )

    def forward(
        self,
        hidden_state: Tensor,
        feature_attention_mask: Tensor,
    ) -> EmotionRepresentationOutput:
        """Learn a mask-safe temporal emotion representation.

        Args:
            hidden_state: Floating-point tensor with exact shape
                ``[B, T_s, input_dim]``.
            feature_attention_mask: Boolean tensor with exact shape
                ``[B, T_s]`` where ``True`` marks valid frames. Padding values
                in ``hidden_state`` may be arbitrary, including NaN and Inf.

        Returns:
            :class:`EmotionRepresentationOutput` containing
            ``emotion_feature`` with shape
            ``[B, T_s, speech_hidden_dim]``, the unchanged-polarity boolean
            mask ``[B, T_s]``, and ``sample_valid`` with shape ``[B]``.
            Invalid queries and fully padded samples are exact finite zeros.

        Raises:
            TypeError: If tensor dtypes or argument types are invalid.
            ValueError: If tensor ranks, shapes, devices, hidden width, or
                finite-value requirements do not match the contract.
            RuntimeError: If finite valid inputs produce a non-finite output.

        Padding is replaced by zero in a new tensor. To avoid all-key-masked
        attention rows, only samples with at least one valid frame are sent to
        the Transformer. They are written back into a graph-connected zero
        batch, then :func:`apply_query_mask` strictly clears invalid queries.
        The public mask is never temporarily changed and inputs are not
        modified.
        """
        self._validate_inputs(hidden_state, feature_attention_mask)
        sample_valid = feature_attention_mask.any(dim=1)
        sanitized_hidden_state = torch.where(
            feature_attention_mask.unsqueeze(-1),
            hidden_state,
            torch.zeros_like(hidden_state),
        )
        projected_feature = self.input_projection(sanitized_hidden_state)
        emotion_feature = projected_feature * 0.0

        valid_indices = torch.nonzero(sample_valid, as_tuple=False).squeeze(1)
        if valid_indices.numel() > 0:
            valid_projected_feature = projected_feature.index_select(0, valid_indices)
            valid_attention_mask = feature_attention_mask.index_select(0, valid_indices)
            key_padding_mask = valid_to_key_padding_mask(valid_attention_mask)
            valid_emotion_feature = self.transformer_encoder(
                valid_projected_feature,
                src_key_padding_mask=key_padding_mask,
            )
            emotion_feature = emotion_feature.index_copy(
                0,
                valid_indices,
                valid_emotion_feature,
            )

        emotion_feature = apply_query_mask(
            emotion_feature,
            feature_attention_mask,
        )
        if not bool(torch.isfinite(emotion_feature).all()):
            raise RuntimeError("emotion_feature contains NaN or Inf.")
        return EmotionRepresentationOutput(
            emotion_feature=emotion_feature,
            feature_attention_mask=feature_attention_mask,
            sample_valid=sample_valid,
        )
