"""Temporal clip sampling, padding, and sliding-window segmentation."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from motiongraph.types import ClipSample, FrameBatch
from motiongraph.video.reader import VideoReader
from motiongraph.video.transforms import preprocess_frames

PadMode = Literal["repeat_last", "zero", "reflect"]
SamplingMode = Literal["uniform", "adaptive_motion"]


def pad_sequence(
    frames: np.ndarray,
    timestamps: list[float],
    frame_indices: list[int],
    target_length: int,
    pad_mode: PadMode = "repeat_last",
    fps: float = 25.0,
) -> tuple[np.ndarray, list[float], list[int], int]:
    """Pad a short frame sequence to `target_length` while preserving timestamps."""
    n = len(frames)
    if n >= target_length:
        return frames, timestamps, frame_indices, 0
    if n == 0:
        raise ValueError("Cannot pad an empty frame sequence")

    pad_needed = target_length - n
    dt = 1.0 / max(fps, 1e-6)
    last_ts = timestamps[-1] if timestamps else 0.0
    last_idx = frame_indices[-1] if frame_indices else 0

    if pad_mode == "repeat_last":
        pad_frames = np.repeat(frames[-1:], pad_needed, axis=0)
    elif pad_mode == "zero":
        pad_frames = np.zeros((pad_needed, *frames.shape[1:]), dtype=frames.dtype)
    elif pad_mode == "reflect":
        indices = [abs((n - 1) - ((i + 1) % max(2 * n - 2, 1))) if n > 1 else 0 for i in range(pad_needed)]
        indices = [min(max(idx, 0), n - 1) for idx in indices]
        pad_frames = frames[indices]
    else:
        raise ValueError(f"Unsupported pad_mode: {pad_mode}")

    out_frames = np.concatenate([frames, pad_frames], axis=0)
    out_ts = list(timestamps) + [last_ts + dt * (k + 1) for k in range(pad_needed)]
    out_idx = list(frame_indices) + [last_idx for _ in range(pad_needed)]
    return out_frames, out_ts, out_idx, pad_needed


def select_indices_uniform(
    num_available: int,
    num_samples: int,
    rng: np.random.Generator | None = None,
    jitter: bool = False,
) -> list[int]:
    """Select `num_samples` indices uniformly across `[0, num_available - 1]`."""
    if num_available <= 0:
        raise ValueError("num_available must be > 0")
    if num_samples <= 0:
        raise ValueError("num_samples must be > 0")
    if num_available == 1:
        return [0] * num_samples

    if jitter and rng is not None and num_available > num_samples:
        edges = np.linspace(0, num_available, num_samples + 1)
        picked = []
        for i in range(num_samples):
            lo = int(np.floor(edges[i]))
            hi = max(lo + 1, int(np.floor(edges[i + 1])))
            hi = min(hi, num_available)
            picked.append(int(rng.integers(lo, hi)))
        return picked

    idx = np.linspace(0, num_available - 1, num_samples)
    return [int(round(x)) for x in idx]


def select_indices_adaptive_motion(
    frames: np.ndarray,
    num_samples: int,
) -> list[int]:
    """Sample frames with higher density in regions with stronger inter-frame motion."""
    n = len(frames)
    if n <= 1:
        return [0] * num_samples
    if n <= num_samples:
        return select_indices_uniform(n, num_samples)

    gray = frames.astype(np.float32).mean(axis=-1)
    diffs = np.abs(np.diff(gray, axis=0)).mean(axis=(1, 2))
    # Baseline small floor so static segments still remain represented
    weights = np.concatenate([np.array([diffs.mean() + 1e-3]), diffs + 1e-3])
    cdf = np.cumsum(weights)
    cdf = cdf / cdf[-1]
    targets = np.linspace(0.0, 1.0, num_samples)
    picked = np.searchsorted(cdf, targets, side="left")
    picked = np.clip(picked, 0, n - 1)
    return [int(x) for x in picked]


class ClipSampler:
    """Samples fixed-length spatiotemporal clips from variable-length videos or FrameBatches."""

    def __init__(
        self,
        clip_length: int = 16,
        image_size: int = 112,
        sampling_mode: SamplingMode = "uniform",
        pad_mode: PadMode = "repeat_last",
        normalize: bool = True,
        channel_first_time: bool = True,
        seed: int = 42,
    ) -> None:
        self.clip_length = clip_length
        self.image_size = image_size
        self.sampling_mode = sampling_mode
        self.pad_mode = pad_mode
        self.normalize = normalize
        self.channel_first_time = channel_first_time
        self.seed = seed

    def sample_from_batch(
        self,
        batch: FrameBatch,
        rng: np.random.Generator | None = None,
        jitter: bool = False,
        device: str | torch.device = "cpu",
    ) -> ClipSample:
        """Sample a single `ClipSample` from a decoded `FrameBatch`."""
        frames = batch.frames
        timestamps = list(batch.timestamps)
        indices = list(batch.frame_indices)
        padded = 0

        if len(frames) < self.clip_length:
            frames, timestamps, indices, padded = pad_sequence(
                frames,
                timestamps,
                indices,
                self.clip_length,
                pad_mode=self.pad_mode,
                fps=batch.metadata.fps,
            )

        if self.sampling_mode == "adaptive_motion":
            picked = select_indices_adaptive_motion(frames, self.clip_length)
        else:
            picked = select_indices_uniform(len(frames), self.clip_length, rng=rng, jitter=jitter)

        sampled_frames = frames[picked]
        sampled_ts = [float(timestamps[i]) for i in picked]
        sampled_idx = [int(indices[i]) for i in picked]

        tensor = preprocess_frames(
            sampled_frames,
            image_size=self.image_size,
            normalize=self.normalize,
            channel_first_time=self.channel_first_time,
            device=device,
        )
        dt = 1.0 / max(batch.metadata.fps, 1e-6)
        return ClipSample(
            tensor=tensor,
            start_time=sampled_ts[0],
            end_time=sampled_ts[-1] + dt,
            timestamps=sampled_ts,
            frame_indices=sampled_idx,
            source_path=batch.metadata.path,
            padded_frames=padded,
            sampling_mode=self.sampling_mode,
        )

    def sample_video(
        self,
        video_path: str | Path,
        reader: VideoReader | None = None,
        start_time: float = 0.0,
        end_time: float | None = None,
        jitter: bool = False,
        device: str | torch.device = "cpu",
        seed: int | None = None,
    ) -> ClipSample:
        """Decode and sample a single clip from a video file."""
        rdr = reader or VideoReader()
        batch = rdr.read_range(
            video_path,
            start_time=start_time,
            end_time=end_time,
            target_size=(self.image_size, self.image_size),
        )
        rng = np.random.default_rng(self.seed if seed is None else seed)
        return self.sample_from_batch(batch, rng=rng, jitter=jitter, device=device)

    def iter_sliding_clips(
        self,
        video_path: str | Path,
        clip_duration: float = 2.0,
        overlap: float = 0.5,
        reader: VideoReader | None = None,
        device: str | torch.device = "cpu",
    ) -> Iterator[ClipSample]:
        """Stream overlapping sliding-window clips over a video while preserving timestamps."""
        rdr = reader or VideoReader()
        for batch in rdr.iter_streaming_windows(
            video_path,
            window_duration=clip_duration,
            overlap=overlap,
            target_size=(self.image_size, self.image_size),
        ):
            yield self.sample_from_batch(batch, jitter=False, device=device)
