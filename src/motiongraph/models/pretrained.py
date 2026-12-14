"""Optional pretrained Torchvision video recognition wrappers kept separate from scratch training."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torchvision.models.video as tv_video

from motiongraph.models.base import BaseActionModel


class PretrainedVideoClassifier(BaseActionModel):
    """Wrapper around Torchvision Kinetics-400 pretrained video models (`r3d_18`, `mc3_18`, `r2plus1d_18`).

    Explicitly marks `is_pretrained=True` so pretrained results remain separate from scratch models.
    """

    arch_name = "pretrained_video"

    SUPPORTED_BACKBONES = ("r3d_18", "mc3_18", "r2plus1d_18")

    def __init__(
        self,
        backbone: str = "r3d_18",
        num_classes: int | None = None,
        class_names: list[str] | None = None,
        clip_length: int = 16,
        image_size: int = 112,
        use_pretrained_weights: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        if backbone not in self.SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose from {self.SUPPORTED_BACKBONES}")

        if backbone == "r3d_18":
            weights = tv_video.R3D_18_Weights.DEFAULT if use_pretrained_weights else None
            net = tv_video.r3d_18(weights=weights)
        elif backbone == "mc3_18":
            weights = tv_video.MC3_18_Weights.DEFAULT if use_pretrained_weights else None
            net = tv_video.mc3_18(weights=weights)
        else:
            weights = tv_video.R2Plus1D_18_Weights.DEFAULT if use_pretrained_weights else None
            net = tv_video.r2plus1d_18(weights=weights)

        kinetics_categories = (
            list(weights.meta.get("categories", []))
            if weights is not None and hasattr(weights, "meta")
            else []
        )
        resolved_num_classes = num_classes or (len(kinetics_categories) if kinetics_categories else 400)
        resolved_names = class_names or (
            kinetics_categories if len(kinetics_categories) == resolved_num_classes else None
        )

        super().__init__(
            num_classes=resolved_num_classes,
            class_names=resolved_names,
            clip_length=clip_length,
            image_size=image_size,
            predict_boundaries=False,
            is_pretrained=True,
        )
        self.backbone_name = backbone
        self.freeze_backbone = freeze_backbone
        self.net = net

        if freeze_backbone:
            for p in self.net.parameters():
                p.requires_grad = False

        if resolved_num_classes != self.net.fc.out_features:
            in_f = self.net.fc.in_features
            self.net.fc = nn.Linear(in_f, resolved_num_classes)

    def get_model_config(self) -> dict[str, Any]:
        cfg = super().get_model_config()
        cfg.update(
            {
                "backbone": self.backbone_name,
                "freeze_backbone": self.freeze_backbone,
            }
        )
        return cfg

    def forward_features(self, clips: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.net.stem(clips)
        x = self.net.layer1(x)
        x = self.net.layer2(x)
        x = self.net.layer3(x)
        x = self.net.layer4(x)
        x = self.net.avgpool(x)
        return x.flatten(1)

    def forward_dict(self, clips: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        return {"logits": self.net(clips)}
