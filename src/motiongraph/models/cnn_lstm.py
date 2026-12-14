"""CNN-LSTM spatiotemporal sequence architecture."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from motiongraph.features.encoders import LightweightCNNFrameEncoder, TemporalFeatureAggregator
from motiongraph.models.base import BaseActionModel


class CNNLSTMModel(BaseActionModel):
    """2D CNN spatial encoder + LSTM sequence model + temporal pooling + classification head."""

    arch_name = "cnn_lstm"

    def __init__(
        self,
        num_classes: int,
        class_names: list[str] | None = None,
        clip_length: int = 16,
        image_size: int = 112,
        hidden_dim: int = 128,
        num_layers: int = 2,
        bidirectional: bool = True,
        pooling: str = "attention",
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
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.pooling_mode = pooling
        self.dropout_rate = dropout

        self.frame_encoder = LightweightCNNFrameEncoder(
            in_channels=3, feature_dim=hidden_dim, base_width=32
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        lstm_out_dim = hidden_dim * (2 if bidirectional else 1)
        self.seq_norm = nn.LayerNorm(lstm_out_dim)
        self.temporal_pool = TemporalFeatureAggregator(
            feature_dim=lstm_out_dim,
            mode=pooling if pooling in {"mean", "max", "attention", "diff_mean"} else "attention",  # type: ignore[arg-type]
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim, num_classes),
        )
        self.boundary_head = (
            nn.Sequential(nn.Linear(lstm_out_dim, 64), nn.SiLU(), nn.Linear(64, 2))
            if predict_boundaries
            else None
        )

    def get_model_config(self) -> dict[str, Any]:
        cfg = super().get_model_config()
        cfg.update(
            {
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "bidirectional": self.bidirectional,
                "pooling": self.pooling_mode,
                "dropout": self.dropout_rate,
            }
        )
        return cfg

    def forward_features(self, clips: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        spatial_seq = self.frame_encoder(clips)  # (B, T, D)
        lstm_seq, _ = self.lstm(spatial_seq)
        lstm_seq = self.seq_norm(lstm_seq)
        return self.temporal_pool(lstm_seq, mask=mask)

    def forward_dict(self, clips: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        pooled = self.forward_features(clips, mask=mask)
        out = {"logits": self.classifier(pooled)}
        if self.boundary_head is not None:
            out["boundary_offsets"] = torch.sigmoid(self.boundary_head(pooled))
        return out
