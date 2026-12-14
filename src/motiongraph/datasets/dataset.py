"""PyTorch Dataset and deterministic synthetic action video generator."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from motiongraph.datasets.manifest import save_json_manifest
from motiongraph.types import GroundTruthSegment, VideoRecord
from motiongraph.video.reader import VideoReader, write_synthetic_video
from motiongraph.video.sampler import ClipSampler
from motiongraph.video.transforms import apply_spatiotemporal_augmentation


class VideoClipDataset(Dataset[dict[str, torch.Tensor | str | int]]):
    """PyTorch Dataset returning spatiotemporal clip tensors `(C, T, H, W)` and targets."""

    def __init__(
        self,
        records: list[VideoRecord],
        class_to_idx: dict[str, int],
        clip_length: int = 16,
        image_size: int = 112,
        sampling_mode: str = "uniform",
        augment: bool = False,
        seed: int = 42,
        cache_in_memory: bool = True,
    ) -> None:
        self.records = records
        self.class_to_idx = class_to_idx
        self.sampler = ClipSampler(
            clip_length=clip_length,
            image_size=image_size,
            sampling_mode=sampling_mode,  # type: ignore[arg-type]
            seed=seed,
        )
        self.reader = VideoReader()
        self.augment = augment
        self.seed = seed
        self.cache_in_memory = cache_in_memory
        self._clip_cache: dict[tuple[int, float, float | None], torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        rec = self.records[index]
        rng = np.random.default_rng(self.seed + index if not self.augment else None)

        start_time = 0.0
        end_time = None
        label_str = rec.label
        boundary_target = torch.tensor([0.0, 1.0], dtype=torch.float32)

        if rec.segments:
            seg = rec.segments[int(rng.integers(0, len(rec.segments)))]
            start_time = seg.start
            end_time = seg.end
            label_str = seg.label

        if label_str is None or label_str not in self.class_to_idx:
            raise KeyError(f"Label '{label_str}' not in class_to_idx for {rec.video_path}")

        cache_key = (index, start_time, end_time)
        if self.cache_in_memory and cache_key in self._clip_cache:
            tensor = self._clip_cache[cache_key]
        else:
            clip = self.sampler.sample_video(
                rec.video_path,
                reader=self.reader,
                start_time=start_time,
                end_time=end_time,
                jitter=False,
                device="cpu",
                seed=self.seed + index,
            )
            tensor = clip.tensor
            if self.cache_in_memory:
                self._clip_cache[cache_key] = tensor

        if self.augment:
            tensor = apply_spatiotemporal_augmentation(
                tensor,
                rng=rng,
                horizontal_flip_prob=0.3,
                brightness_jitter=0.12,
                temporal_reverse_prob=0.0,  # preserve directional motion classes
            )

        return {
            "clip": tensor,
            "label": torch.tensor(self.class_to_idx[label_str], dtype=torch.long),
            "boundary_target": boundary_target,
            "video_path": rec.video_path,
        }


def _render_synthetic_segment(
    action: str,
    num_frames: int,
    height: int,
    width: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render deterministic moving-pattern frames for synthetic motion testing."""
    frames = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
    # Subtle textured background so spatial appearance alone doesn't distinguish direction
    bg_tone = int(rng.integers(22, 38))
    frames[:] = bg_tone

    # Same object color across directional classes so temporal ordering is essential!
    color = (220, 160, 60)
    cy = int(rng.integers(height // 3, (2 * height) // 3))
    cx = int(rng.integers(width // 3, (2 * width) // 3))
    radius = max(7, min(height, width) // 10)

    for t in range(num_frames):
        frac = t / max(num_frames - 1, 1)
        frame = frames[t]
        if action == "slide_right":
            x = int(radius + frac * (width - 2 * radius))
            cv2.circle(frame, (x, cy), radius, color, -1)
        elif action == "slide_left":
            x = int((width - radius) - frac * (width - 2 * radius))
            cv2.circle(frame, (x, cy), radius, color, -1)
        elif action == "oscillate_vertical":
            y = int(height / 2 + np.sin(2.0 * np.pi * 2.0 * frac) * (height * 0.32))
            cv2.circle(frame, (cx, y), radius, color, -1)
        elif action == "expand_pulse":
            r = int(max(4, radius * (0.5 + 1.4 * abs(np.sin(np.pi * 2.0 * frac)))))
            cv2.circle(frame, (width // 2, height // 2), r, color, -1)
        elif action == "background":
            # Static circle in center (zero motion)
            cv2.circle(frame, (cx, cy), radius, (90, 95, 105), -1)
        else:
            raise ValueError(f"Unknown synthetic action: {action}")
    return frames


class SyntheticActionGenerator:
    """Generates controlled synthetic datasets with exact temporal action boundaries."""

    DEFAULT_CLASSES = ("slide_right", "slide_left", "oscillate_vertical", "expand_pulse", "background")

    def __init__(
        self,
        width: int = 128,
        height: int = 128,
        fps: float = 15.0,
        seed: int = 42,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.seed = seed

    def generate_classification_dataset(
        self,
        output_dir: str | Path,
        videos_per_class: int = 12,
        clip_seconds: float = 2.0,
        classes: tuple[str, ...] = ("slide_right", "slide_left", "oscillate_vertical", "expand_pulse"),
    ) -> list[VideoRecord]:
        """Generate a synthetic classification dataset with group-disjoint source IDs."""
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(self.seed)
        num_frames = max(8, int(round(clip_seconds * self.fps)))
        records: list[VideoRecord] = []

        for cls_name in classes:
            cls_dir = out_root / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(videos_per_class):
                vid_path = cls_dir / f"{cls_name}_{idx:03d}.mp4"
                frames = _render_synthetic_segment(
                    cls_name, num_frames, self.height, self.width, rng
                )
                write_synthetic_video(vid_path, frames, fps=self.fps)
                records.append(
                    VideoRecord(
                        video_path=str(vid_path),
                        label=cls_name,
                        source_video_id=vid_path.stem,
                        group_id=f"{cls_name}_grp_{idx}",
                        duration=float(num_frames / self.fps),
                        metadata={"is_synthetic": True},
                    )
                )

        save_json_manifest(
            records,
            out_root / "manifest.json",
            extra_metadata={"is_synthetic": True, "fps": self.fps},
        )
        return records

    def generate_temporal_localization_dataset(
        self,
        output_dir: str | Path,
        num_videos: int = 8,
        classes: tuple[str, ...] = ("slide_right", "slide_left", "oscillate_vertical", "expand_pulse"),
    ) -> tuple[list[VideoRecord], Path]:
        """Generate longer multi-action synthetic videos with exact start/end timestamps."""
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(self.seed + 999)
        records: list[VideoRecord] = []

        for v_idx in range(num_videos):
            # Alternate background -> action A -> background -> action B -> background
            n_actions = 2 if v_idx % 2 == 0 else 3
            chosen = [str(classes[(v_idx + j) % len(classes)]) for j in range(n_actions)]

            chunks: list[np.ndarray] = []
            gt_segments: list[GroundTruthSegment] = []
            cur_frame = 0

            def _add_chunk(
                action_name: str,
                secs: float,
                record_gt: bool,
                chunks_ref: list[np.ndarray] = chunks,
                gt_ref: list[GroundTruthSegment] = gt_segments,
            ) -> None:
                nonlocal cur_frame
                nf = max(8, int(round(secs * self.fps)))
                arr = _render_synthetic_segment(action_name, nf, self.height, self.width, rng)
                start_t = cur_frame / self.fps
                end_t = (cur_frame + nf) / self.fps
                chunks_ref.append(arr)
                if record_gt:
                    gt_ref.append(
                        GroundTruthSegment(label=action_name, start=float(start_t), end=float(end_t))
                    )
                cur_frame += nf

            _add_chunk("background", 1.5, False)
            for act in chosen:
                _add_chunk(act, 2.5, True)
                _add_chunk("background", 1.5, False)

            full_frames = np.concatenate(chunks, axis=0)
            vid_path = out_root / f"timeline_{v_idx:03d}.mp4"
            write_synthetic_video(vid_path, full_frames, fps=self.fps)
            records.append(
                VideoRecord(
                    video_path=str(vid_path),
                    label=None,
                    source_video_id=vid_path.stem,
                    group_id=f"timeline_grp_{v_idx}",
                    segments=gt_segments,
                    duration=float(len(full_frames) / self.fps),
                    metadata={"is_synthetic": True},
                )
            )

        manifest_path = save_json_manifest(
            records,
            out_root / "localization_manifest.json",
            extra_metadata={
                "is_synthetic": True,
                "note": "Controlled synthetic videos for temporal localization correctness verification.",
            },
        )
        return records, manifest_path
