"""High-level ActionRecognizer SDK for clip, video, and batch inference."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import torch

from motiongraph.models.base import BaseActionModel
from motiongraph.models.factory import load_model_checkpoint
from motiongraph.models.pretrained import PretrainedVideoClassifier
from motiongraph.training.trainer import resolve_device
from motiongraph.types import ActionPrediction
from motiongraph.video.reader import VideoReader
from motiongraph.video.sampler import ClipSampler


class ActionRecognizer:
    """High-level inference interface for MotionGraph action recognition models."""

    def __init__(
        self,
        model: BaseActionModel,
        device: str = "auto",
        model_id: str | None = None,
        sampling_mode: str = "uniform",
    ) -> None:
        self.device = resolve_device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.model_id = model_id or model.arch_name
        self.sampling_mode = sampling_mode

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str = "auto",
    ) -> ActionRecognizer:
        """Load a MotionGraph `.safetensors` model checkpoint safely."""
        resolved = resolve_device(device)
        model, meta = load_model_checkpoint(checkpoint_path, device=str(resolved))
        extra = meta.get("extra", {})
        sampling = str(extra.get("sampling_mode", "uniform"))
        model_id = f"{model.arch_name}:{Path(checkpoint_path).stem}"
        return cls(model=model, device=str(resolved), model_id=model_id, sampling_mode=sampling)

    @classmethod
    def from_pretrained(
        cls,
        backbone: str = "r3d_18",
        device: str = "auto",
        clip_length: int = 16,
        image_size: int = 112,
    ) -> ActionRecognizer:
        """Instantiate an optional pretrained Kinetics-400 Torchvision video recognizer."""
        model = PretrainedVideoClassifier(
            backbone=backbone,
            clip_length=clip_length,
            image_size=image_size,
            use_pretrained_weights=True,
        )
        return cls(model=model, device=device, model_id=f"pretrained:{backbone}")

    @torch.inference_mode()
    def predict_tensor(
        self,
        clip_tensor: torch.Tensor,
        start_time: float = 0.0,
        end_time: float = 0.0,
    ) -> ActionPrediction:
        """Predict action probabilities for a single `(C, T, H, W)` or `(1, C, T, H, W)` tensor."""
        x = clip_tensor.unsqueeze(0) if clip_tensor.ndim == 4 else clip_tensor
        x = x.to(self.device)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().tolist()
        best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
        names = self.model.class_names
        return ActionPrediction(
            label=names[best_idx],
            class_index=best_idx,
            confidence=float(probs[best_idx]),
            probabilities={names[i]: float(probs[i]) for i in range(len(names))},
            model_id=self.model_id,
            is_calibrated=False,
            is_pretrained=self.model.is_pretrained,
            start_time=start_time,
            end_time=end_time,
        )

    def predict(
        self,
        video_path: str | Path,
        start_time: float = 0.0,
        end_time: float | None = None,
    ) -> ActionPrediction:
        """Sample a clip from `video_path` and predict the action class."""
        reader = VideoReader()
        sampler = ClipSampler(
            clip_length=self.model.clip_length,
            image_size=self.model.image_size,
            sampling_mode=self.sampling_mode,  # type: ignore[arg-type]
        )
        clip = sampler.sample_video(
            video_path,
            reader=reader,
            start_time=start_time,
            end_time=end_time,
            device=self.device,
        )
        return self.predict_tensor(clip.tensor, start_time=clip.start_time, end_time=clip.end_time)

    @torch.inference_mode()
    def predict_batch(
        self,
        video_paths: Iterable[str | Path],
        batch_size: int = 8,
    ) -> list[ActionPrediction]:
        """Run batched action recognition across multiple video files."""
        paths = [Path(p) for p in video_paths]
        reader = VideoReader()
        sampler = ClipSampler(
            clip_length=self.model.clip_length,
            image_size=self.model.image_size,
            sampling_mode=self.sampling_mode,  # type: ignore[arg-type]
        )
        results: list[ActionPrediction] = []
        names = self.model.class_names

        for i in range(0, len(paths), max(1, batch_size)):
            chunk = paths[i : i + max(1, batch_size)]
            clips = [sampler.sample_video(p, reader=reader, device="cpu") for p in chunk]
            batch_tensor = torch.stack([c.tensor for c in clips], dim=0).to(self.device)
            logits = self.model(batch_tensor)
            probs_batch = torch.softmax(logits, dim=-1).cpu().tolist()
            for clip, probs in zip(clips, probs_batch, strict=True):
                best_idx = int(max(range(len(probs)), key=lambda j: probs[j]))
                results.append(
                    ActionPrediction(
                        label=names[best_idx],
                        class_index=best_idx,
                        confidence=float(probs[best_idx]),
                        probabilities={names[j]: float(probs[j]) for j in range(len(names))},
                        model_id=self.model_id,
                        is_calibrated=False,
                        is_pretrained=self.model.is_pretrained,
                        start_time=clip.start_time,
                        end_time=clip.end_time,
                    )
                )
        return results
