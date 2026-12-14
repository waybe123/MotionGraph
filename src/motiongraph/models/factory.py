"""Model factory and checkpoint loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from motiongraph.models.base import (
    BaseActionModel,
    load_safetensors_weights,
    read_checkpoint_metadata,
)
from motiongraph.models.cnn_3d import Lightweight3DCNN
from motiongraph.models.cnn_lstm import CNNLSTMModel
from motiongraph.models.frame_baseline import FrameOnlyClassifier
from motiongraph.models.pretrained import PretrainedVideoClassifier
from motiongraph.models.temporal_transformer import TemporalTransformerModel

SUPPORTED_ARCHITECTURES = (
    "frame_only",
    "cnn_lstm",
    "cnn_3d",
    "temporal_transformer",
    "pretrained_video",
)


def build_model(
    arch: str,
    num_classes: int,
    class_names: list[str] | None = None,
    clip_length: int = 16,
    image_size: int = 112,
    hidden_dim: int = 128,
    num_layers: int = 2,
    num_heads: int = 4,
    dropout: float = 0.2,
    predict_boundaries: bool = False,
    bidirectional: bool = True,
    pooling: str = "attention",
    backbone: str = "r3d_18",
    use_pretrained_weights: bool = True,
    freeze_backbone: bool = False,
) -> BaseActionModel:
    """Instantiate a MotionGraph neural architecture by name."""
    if arch == "frame_only":
        return FrameOnlyClassifier(
            num_classes=num_classes,
            class_names=class_names,
            clip_length=clip_length,
            image_size=image_size,
            hidden_dim=hidden_dim,
            dropout=dropout,
            predict_boundaries=predict_boundaries,
        )
    if arch == "cnn_lstm":
        return CNNLSTMModel(
            num_classes=num_classes,
            class_names=class_names,
            clip_length=clip_length,
            image_size=image_size,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            pooling=pooling,
            dropout=dropout,
            predict_boundaries=predict_boundaries,
        )
    if arch == "cnn_3d":
        return Lightweight3DCNN(
            num_classes=num_classes,
            class_names=class_names,
            clip_length=clip_length,
            image_size=image_size,
            hidden_dim=hidden_dim,
            dropout=dropout,
            predict_boundaries=predict_boundaries,
        )
    if arch == "temporal_transformer":
        return TemporalTransformerModel(
            num_classes=num_classes,
            class_names=class_names,
            clip_length=clip_length,
            image_size=image_size,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            predict_boundaries=predict_boundaries,
        )
    if arch == "pretrained_video":
        return PretrainedVideoClassifier(
            backbone=backbone,
            num_classes=num_classes,
            class_names=class_names,
            clip_length=clip_length,
            image_size=image_size,
            use_pretrained_weights=use_pretrained_weights,
            freeze_backbone=freeze_backbone,
        )
    raise ValueError(f"Unknown architecture '{arch}'. Choose from {SUPPORTED_ARCHITECTURES}")


def load_model_checkpoint(
    checkpoint_path: str | Path,
    device: str = "cpu",
) -> tuple[BaseActionModel, dict[str, Any]]:
    """Load a safetensors checkpoint and reconstruct its architecture safely."""
    meta = read_checkpoint_metadata(checkpoint_path)
    cfg = dict(meta["model_config"])
    arch = cfg.pop("arch")
    cfg.pop("is_pretrained", None)
    if arch == "pretrained_video":
        cfg["use_pretrained_weights"] = False
    model = build_model(arch=arch, **cfg)
    load_safetensors_weights(model, checkpoint_path, device=device)
    model.to(device)
    model.eval()
    return model, meta
