"""Frame-only 2D CNN baseline ignoring temporal frame order."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from motiongraph.features.encoders import LightweightCNNFrameEncoder
from motiongraph.models.base import BaseActionModel


class FrameOnlyClassifier(BaseActionModel):
    """Per-frame 2D CNN baseline that averages spatial predictions across time without temporal modeling."""

    arch_name = "frame_only"

    def __init__(
        self,
        num_classes: int,
        class_names: list[str] | None = None,
        clip_length: int = 16,
        image_size: int = 112,
        hidden_dim: int = 128,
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
        self.dropout_rate = dropout
        self.encoder = LightweightCNNFrameEncoder(in_channels=3, feature_dim=hidden_dim, base_width=32)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.boundary_head = nn.Linear(hidden_dim, 2) if predict_boundaries else None

    def get_model_config(self) -> dict[str, Any]:
        cfg = super().get_model_config()
        cfg.update({"hidden_dim": self.hidden_dim, "dropout": self.dropout_rate})
        return cfg

    def forward_features(self, clips: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        seq = self.encoder(clips)  # (B, T, D)
        if mask is not None:
            m = mask.unsqueeze(-1).to(dtype=seq.dtype)
            return (seq * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return seq.mean(dim=1)

    def forward_dict(self, clips: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        seq = self.encoder(clips)  # (B, T, D)
        frame_logits = self.head(seq)  # (B, T, C)
        if mask is not None:
            m = mask.unsqueeze(-1).to(dtype=frame_logits.dtype)
            logits = (frame_logits * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            pooled = (seq * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            logits = frame_logits.mean(dim=1)
            pooled = seq.mean(dim=1)
        out = {"logits": logits}
        if self.boundary_head is not None:
            out["boundary_offsets"] = torch.sigmoid(self.boundary_head(pooled))
        return out
