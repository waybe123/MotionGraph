"""Base model class and safe safetensors checkpoint serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file


class BaseActionModel(nn.Module):
    """Base interface for all MotionGraph action recognition architectures."""

    arch_name: str = "base"

    def __init__(
        self,
        num_classes: int,
        class_names: list[str] | None = None,
        clip_length: int = 16,
        image_size: int = 112,
        predict_boundaries: bool = False,
        is_pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        self.clip_length = clip_length
        self.image_size = image_size
        self.predict_boundaries = predict_boundaries
        self.is_pretrained = is_pretrained

    def get_model_config(self) -> dict[str, Any]:
        return {
            "arch": self.arch_name,
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "clip_length": self.clip_length,
            "image_size": self.image_size,
            "predict_boundaries": self.predict_boundaries,
            "is_pretrained": self.is_pretrained,
        }

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_features(self, clips: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError

    def forward_dict(self, clips: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def forward(self, clips: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_dict(clips, mask=mask)["logits"]

    def save_checkpoint(
        self,
        checkpoint_path: str | Path,
        extra_metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Save weights in `.safetensors` and configuration in sidecar `.json` (no pickle)."""
        ckpt = Path(checkpoint_path)
        if ckpt.suffix != ".safetensors":
            ckpt = ckpt.with_suffix(".safetensors")
        ckpt.parent.mkdir(parents=True, exist_ok=True)

        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(state, str(ckpt))

        meta = {
            "format": "motiongraph-safetensors-v1",
            "model_config": self.get_model_config(),
            "parameter_count": self.parameter_count(),
            "extra": extra_metadata or {},
        }
        meta_path = ckpt.with_suffix(".json")
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return ckpt


def read_checkpoint_metadata(checkpoint_path: str | Path) -> dict[str, Any]:
    ckpt = Path(checkpoint_path)
    meta_path = ckpt.with_suffix(".json")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing model config sidecar JSON: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_safetensors_weights(model: nn.Module, checkpoint_path: str | Path, device: str = "cpu") -> None:
    ckpt = Path(checkpoint_path)
    state = load_file(str(ckpt), device=device)
    model.load_state_dict(state, strict=True)
