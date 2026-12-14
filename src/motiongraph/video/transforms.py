"""CPU and GPU spatial/temporal preprocessing and augmentations."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess_frames(
    frames: np.ndarray,
    image_size: int = 112,
    normalize: bool = True,
    channel_first_time: bool = True,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Convert `(T, H, W, 3)` uint8 frames into a resized, normalized PyTorch tensor.

    Supports both CPU and CUDA preprocessing.
    """
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected frames shape (T, H, W, 3), got {frames.shape}")

    tensor = torch.from_numpy(np.ascontiguousarray(frames)).to(device=device, dtype=torch.float32)
    tensor = tensor.permute(0, 3, 1, 2) / 255.0  # (T, C, H, W)

    if tensor.shape[-2] != image_size or tensor.shape[-1] != image_size:
        tensor = F.interpolate(
            tensor, size=(image_size, image_size), mode="bilinear", align_corners=False
        )

    if normalize:
        mean = torch.tensor(IMAGENET_MEAN, device=tensor.device, dtype=tensor.dtype).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=tensor.device, dtype=tensor.dtype).view(1, 3, 1, 1)
        tensor = (tensor - mean) / std

    if channel_first_time:
        tensor = tensor.permute(1, 0, 2, 3).contiguous()  # (C, T, H, W)
    return tensor


def apply_spatiotemporal_augmentation(
    clip: torch.Tensor,
    rng: np.random.Generator,
    horizontal_flip_prob: float = 0.5,
    brightness_jitter: float = 0.15,
    temporal_reverse_prob: float = 0.0,
) -> torch.Tensor:
    """Apply deterministic spatial and optional temporal augmentations to `(C, T, H, W)` tensor."""
    out = clip.clone()
    if rng.random() < horizontal_flip_prob:
        out = torch.flip(out, dims=[-1])
    if brightness_jitter > 0:
        scale = float(rng.uniform(1.0 - brightness_jitter, 1.0 + brightness_jitter))
        out = out * scale
    if temporal_reverse_prob > 0 and rng.random() < temporal_reverse_prob:
        out = torch.flip(out, dims=[1])
    return out


def collate_clip_batch(clips: list[torch.Tensor]) -> torch.Tensor:
    """Stack a list of `(C, T, H, W)` clip tensors into `(B, C, T, H, W)`."""
    return torch.stack(clips, dim=0)
