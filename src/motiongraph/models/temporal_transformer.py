"""Temporal Transformer architecture with positional encoding and attention masks."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from motiongraph.features.encoders import (
    LightweightCNNFrameEncoder,
    TemporalFeatureAggregator,
    TemporalPositionalEmbedding,
)
from motiongraph.models.base import BaseActionModel


class TemporalTransformerModel(BaseActionModel):
    """Frame CNN embeddings + temporal positional encoding + multi-head self-attention."""

    arch_name = "temporal_transformer"

    def __init__(
        self,
        num_classes: int,
        class_names: list[str] | None = None,
        clip_length: int = 16,
        image_size: int = 112,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.2,
        predict_boundaries: bool = False,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            class_names=class_names,
            clip_length=clip_length,
            image_size=image_size,
            predict_boundaries=predict_boundaries,
        )
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout_rate = dropout

        self.frame_encoder = LightweightCNNFrameEncoder(
            in_channels=3, feature_dim=hidden_dim, base_width=32
        )
        self.pos_encoding = TemporalPositionalEmbedding(
            feature_dim=hidden_dim, max_len=max(128, clip_length + 16), mode="sinusoidal"
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.temporal_pool = TemporalFeatureAggregator(feature_dim=hidden_dim, mode="attention")
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.boundary_head = (
            nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, 2))
            if predict_boundaries
            else None
        )

    def get_model_config(self) -> dict[str, Any]:
        cfg = super().get_model_config()
        cfg.update(
            {
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "num_heads": self.num_heads,
                "dropout": self.dropout_rate,
            }
        )
        return cfg

    def forward_features(self, clips: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        seq = self.frame_encoder(clips)  # (B, T, D)
        seq = self.pos_encoding(seq)
        src_key_padding_mask = (mask == 0) if mask is not None else None
        encoded = self.transformer(seq, src_key_padding_mask=src_key_padding_mask)
        encoded = self.norm(encoded)
        return self.temporal_pool(encoded, mask=mask)

    def forward_dict(self, clips: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        pooled = self.forward_features(clips, mask=mask)
        out = {"logits": self.classifier(pooled)}
        if self.boundary_head is not None:
            out["boundary_offsets"] = torch.sigmoid(self.boundary_head(pooled))
        return out
