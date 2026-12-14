"""Learned visual and spatiotemporal feature encoders."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from motiongraph.types import FeatureBundle


class ConvBlock2d(nn.Module):
    """Lightweight 2D residual convolution block for frame encoding."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class LightweightCNNFrameEncoder(nn.Module):
    """Trainable 2D CNN encoder mapping `(B, C, T, H, W)` -> `(B, T, feature_dim)`."""

    def __init__(self, in_channels: int = 3, feature_dim: int = 128, base_width: int = 32) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_width, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_width),
            nn.SiLU(inplace=True),
        )
        self.stage1 = ConvBlock2d(base_width, base_width, stride=1)
        self.stage2 = ConvBlock2d(base_width, base_width * 2, stride=2)
        self.stage3 = ConvBlock2d(base_width * 2, base_width * 4, stride=2)
        self.stage4 = ConvBlock2d(base_width * 4, feature_dim, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        if clips.ndim != 5:
            raise ValueError(f"Expected 5D tensor (B, C, T, H, W), got {tuple(clips.shape)}")
        b, c, t, h, w = clips.shape
        x = clips.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        x = self.norm(x)
        return x.view(b, t, self.feature_dim)


class TemporalPositionalEmbedding(nn.Module):
    """Sinusoidal or learned temporal positional embedding for `(B, T, D)` sequences."""

    def __init__(
        self,
        feature_dim: int,
        max_len: int = 256,
        mode: Literal["sinusoidal", "learned"] = "sinusoidal",
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.mode = mode
        if mode == "learned":
            self.emb = nn.Embedding(max_len, feature_dim)
        else:
            pe = torch.zeros(max_len, feature_dim)
            pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(
                torch.arange(0, feature_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / feature_dim)
            )
            pe[:, 0::2] = torch.sin(pos * div)
            if feature_dim % 2 == 1:
                pe[:, 1::2] = torch.cos(pos * div[:-1])
            else:
                pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        if self.mode == "learned":
            positions = torch.arange(t, device=x.device).unsqueeze(0)
            return x + self.emb(positions)
        return x + self.pe[:, :t, :].to(dtype=x.dtype, device=x.device)


class TemporalFeatureAggregator(nn.Module):
    """Aggregate `(B, T, D)` temporal sequences into clip-level embeddings."""

    def __init__(
        self,
        feature_dim: int,
        mode: Literal["mean", "max", "attention", "diff_mean"] = "attention",
    ) -> None:
        super().__init__()
        self.mode = mode
        if mode == "attention":
            self.attn = nn.Sequential(
                nn.Linear(feature_dim, max(16, feature_dim // 2)),
                nn.Tanh(),
                nn.Linear(max(16, feature_dim // 2), 1),
            )
        elif mode == "diff_mean":
            self.proj = nn.Linear(feature_dim * 2, feature_dim)

    def forward(self, seq: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.mode == "mean":
            if mask is not None:
                m = mask.unsqueeze(-1).to(dtype=seq.dtype)
                return (seq * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            return seq.mean(dim=1)
        if self.mode == "max":
            return seq.max(dim=1).values
        if self.mode == "diff_mean":
            mean_feat = seq.mean(dim=1)
            if seq.shape[1] > 1:
                diff_feat = torch.abs(seq[:, 1:, :] - seq[:, :-1, :]).mean(dim=1)
            else:
                diff_feat = torch.zeros_like(mean_feat)
            return self.proj(torch.cat([mean_feat, diff_feat], dim=-1))
        # attention
        scores = self.attn(seq).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (seq * weights).sum(dim=1)


class PretrainedVisualBackbone(nn.Module):
    """Optional pretrained 2D ImageNet backbone (`resnet18` or `mobilenet_v3_small`)."""

    def __init__(self, backbone_name: str = "resnet18", feature_dim: int = 128, freeze: bool = True) -> None:
        super().__init__()
        import torchvision.models as tv_models

        if backbone_name == "resnet18":
            weights = tv_models.ResNet18_Weights.DEFAULT
            net = tv_models.resnet18(weights=weights)
            in_dim = net.fc.in_features
            net.fc = nn.Identity()
        elif backbone_name == "mobilenet_v3_small":
            weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT
            net = tv_models.mobilenet_v3_small(weights=weights)
            in_dim = net.classifier[0].in_features
            net.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported pretrained 2D backbone: {backbone_name}")

        self.backbone = net
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.proj = nn.Sequential(nn.Linear(in_dim, feature_dim), nn.LayerNorm(feature_dim))
        self.feature_dim = feature_dim

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = clips.shape
        x = clips.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        feats = self.backbone(x)
        feats = self.proj(feats)
        return feats.view(b, t, self.feature_dim)


class SpatiotemporalFeatureExtractor:
    """Unified extractor supporting learned CNN features and heuristic motion descriptors."""

    def __init__(
        self,
        feature_dim: int = 128,
        use_pretrained_backbone: str | None = None,
        normalize_features: bool = True,
        positional_encoding: Literal["sinusoidal", "learned"] = "sinusoidal",
        device: str = "cpu",
    ) -> None:
        self.feature_dim = feature_dim
        self.normalize_features = normalize_features
        self.device = torch.device(device)
        if use_pretrained_backbone:
            self.encoder: nn.Module = PretrainedVisualBackbone(
                backbone_name=use_pretrained_backbone, feature_dim=feature_dim, freeze=True
            ).to(self.device)
        else:
            self.encoder = LightweightCNNFrameEncoder(feature_dim=feature_dim).to(self.device)
        self.pos_enc = TemporalPositionalEmbedding(feature_dim, mode=positional_encoding).to(self.device)
        self.encoder.eval()

    @torch.inference_mode()
    def extract_learned(
        self,
        clip_tensor: torch.Tensor,
        timestamps: list[float],
        add_positional_encoding: bool = True,
    ) -> FeatureBundle:
        """Extract learned visual temporal sequence `(T, D)` from a `(C, T, H, W)` or `(1, C, T, H, W)` clip."""
        x = clip_tensor.unsqueeze(0) if clip_tensor.ndim == 4 else clip_tensor
        x = x.to(self.device)
        seq = self.encoder(x)
        if add_positional_encoding:
            seq = self.pos_enc(seq)
        if self.normalize_features:
            seq = F.normalize(seq, p=2, dim=-1)
        arr = seq.squeeze(0).cpu().numpy()
        return FeatureBundle(
            features=arr,
            feature_kind="learned_visual",
            feature_dim=int(arr.shape[-1]),
            timestamps=list(timestamps),
            extra={"positional_encoding": add_positional_encoding, "l2_normalized": self.normalize_features},
        )
