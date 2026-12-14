"""Lightweight 3D CNN with residual blocks and temporal downsampling."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from motiongraph.models.base import BaseActionModel


class ResidualBlock3D(nn.Module):
    """3D residual block with optional spatiotemporal downsampling."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: tuple[int, int, int] = (1, 1, 1),
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(
            out_ch, out_ch, kernel_size=3, stride=(1, 1, 1), padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.shortcut = (
            nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_ch),
            )
            if stride != (1, 1, 1) or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class Lightweight3DCNN(BaseActionModel):
    """Compact 3D ResNet-style spatiotemporal model suited for 6 GB VRAM."""

    arch_name = "cnn_3d"

    def __init__(
        self,
        num_classes: int,
        class_names: list[str] | None = None,
        clip_length: int = 16,
        image_size: int = 112,
        hidden_dim: int = 128,
        dropout: float = 0.25,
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
        w = max(16, hidden_dim // 4)

        self.stem = nn.Sequential(
            nn.Conv3d(3, w, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2), bias=False),
            nn.BatchNorm3d(w),
            nn.SiLU(inplace=True),
        )
        self.layer1 = ResidualBlock3D(w, w, stride=(1, 1, 1))
        self.layer2 = ResidualBlock3D(w, w * 2, stride=(2, 2, 2))
        self.layer3 = ResidualBlock3D(w * 2, w * 4, stride=(2, 2, 2))
        self.layer4 = ResidualBlock3D(w * 4, hidden_dim, stride=(2, 2, 2))
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.norm = nn.LayerNorm(hidden_dim)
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
        cfg.update({"hidden_dim": self.hidden_dim, "dropout": self.dropout_rate})
        return cfg

    def forward_features(self, clips: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.stem(clips)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.global_pool(x).flatten(1)
        return self.norm(x)

    def forward_dict(self, clips: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        feat = self.forward_features(clips, mask=mask)
        out = {"logits": self.classifier(feat)}
        if self.boundary_head is not None:
            out["boundary_offsets"] = torch.sigmoid(self.boundary_head(feat))
        return out
