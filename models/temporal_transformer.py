import math
from typing import Dict, Optional

import torch
import torch.nn as nn


class TemporalTransformer(nn.Module):
    """Lightweight temporal transformer for frame and event representations."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        attention_window: int = 9,
    ):
        super().__init__()
        self.attention_window = max(1, int(attention_window))
        if self.attention_window % 2 == 0:
            self.attention_window += 1
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.event_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.event_score_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        fused_frame_features: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        single_sequence = fused_frame_features.dim() == 2
        if single_sequence:
            fused_frame_features = fused_frame_features.unsqueeze(0)
            if padding_mask is not None and padding_mask.dim() == 1:
                padding_mask = padding_mask.unsqueeze(0)

        tokens = self.input_projection(fused_frame_features)
        tokens = tokens + self._sinusoidal_position_encoding(
            tokens.shape[1],
            tokens.shape[2],
            tokens.device,
            tokens.dtype,
        )
        event_token = self.event_token.expand(tokens.shape[0], -1, -1)
        sequence = torch.cat([event_token, tokens], dim=1)

        sequence_padding_mask = None
        if padding_mask is not None:
            event_mask = torch.zeros(
                padding_mask.shape[0],
                1,
                dtype=torch.bool,
                device=padding_mask.device,
            )
            sequence_padding_mask = torch.cat([event_mask, padding_mask.bool()], dim=1)

        attention_mask = self._local_attention_mask(
            tokens.shape[1],
            tokens.device,
        )
        encoded = self.encoder(
            sequence,
            mask=attention_mask,
            src_key_padding_mask=sequence_padding_mask,
        )
        event_embedding = encoded[:, 0]
        frame_features = encoded[:, 1:]
        if single_sequence:
            frame_features = frame_features.squeeze(0)
        event_score = torch.sigmoid(self.event_score_head(event_embedding))
        return {
            "event_embedding": event_embedding,
            "frame_level_temporal_features": frame_features,
            "event_score": event_score,
        }

    @staticmethod
    def _sinusoidal_position_encoding(length, dimension, device, dtype):
        position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
        scale = torch.exp(
            torch.arange(0, dimension, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / dimension)
        )
        encoding = torch.zeros(1, length, dimension, device=device, dtype=torch.float32)
        encoding[0, :, 0::2] = torch.sin(position * scale)
        encoding[0, :, 1::2] = torch.cos(position * scale)
        return encoding.to(dtype=dtype)

    def _local_attention_mask(self, frame_count: int, device) -> torch.Tensor:
        """Keep frame tokens local while the event token aggregates globally."""
        sequence_length = frame_count + 1
        mask = torch.ones(
            sequence_length,
            sequence_length,
            dtype=torch.bool,
            device=device,
        )
        mask[0, :] = False
        radius = self.attention_window // 2
        for frame_index in range(frame_count):
            start = max(0, frame_index - radius)
            end = min(frame_count, frame_index + radius + 1)
            mask[frame_index + 1, start + 1 : end + 1] = False
        return mask
