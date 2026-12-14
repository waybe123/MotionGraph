"""Annotated video rendering and temporal action segment clip extraction."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from motiongraph.types import LocalizationResult
from motiongraph.video.reader import VideoDecodeError, VideoReader


def annotate_video(
    video_path: str | Path,
    result: LocalizationResult,
    output_path: str | Path,
) -> Path:
    """Render an annotated MP4 video displaying active action labels and timestamps.

    Does not perform facial recognition or individual identification.
    """
    reader = VideoReader()
    meta = reader.inspect(video_path)
    if meta.is_corrupted or meta.width <= 0 or meta.height <= 0:
        raise VideoDecodeError(f"Cannot annotate corrupted video: {video_path}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fps = meta.fps if meta.fps > 0 else 25.0
    out_w = max(meta.width, 320)
    out_h = max(meta.height, 240)

    writer = cv2.VideoWriter(
        str(out), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (out_w, out_h)
    )
    if not writer.isOpened():
        raise VideoDecodeError(f"Failed to create output video writer at {out}")

    try:
        for _idx, ts, rgb in reader.iter_frames(video_path):
            frame = rgb
            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            active = [
                s for s in result.segments if s.start - 1e-3 <= ts <= s.end + 1e-3
            ]
            # Top HUD banner
            overlay = bgr.copy()
            cv2.rectangle(overlay, (0, 0), (out_w, 46), (18, 22, 28), -1)
            cv2.addWeighted(overlay, 0.72, bgr, 0.28, 0, bgr)

            if active:
                top_seg = max(active, key=lambda s: s.confidence)
                banner_text = (
                    f"Action: {top_seg.label} ({top_seg.confidence:.2f}) | "
                    f"t={ts:.2f}s [{top_seg.start:.1f}-{top_seg.end:.1f}s]"
                )
                bar_color = (40, 200, 90)
            else:
                banner_text = f"Action: background/none | t={ts:.2f}s / {meta.duration:.2f}s"
                bar_color = (160, 160, 160)

            cv2.putText(
                bgr,
                banner_text,
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )

            # Bottom progress bar
            prog = min(1.0, max(0.0, ts / max(meta.duration, 1e-6)))
            cv2.rectangle(bgr, (0, out_h - 6), (out_w, out_h), (40, 40, 40), -1)
            cv2.rectangle(bgr, (0, out_h - 6), (int(out_w * prog), out_h), bar_color, -1)
            writer.write(bgr)
    finally:
        writer.release()

    return out


def extract_segments(
    video_path: str | Path,
    result: LocalizationResult,
    output_dir: str | Path,
) -> list[Path]:
    """Extract each localized temporal action segment into its own MP4 clip."""
    reader = VideoReader()
    meta = reader.inspect(video_path)
    fps = meta.fps if meta.fps > 0 else 25.0
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for i, seg in enumerate(result.segments):
        safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in seg.label)
        clip_path = out_root / f"seg_{i:02d}_{safe_label}_{seg.start:.2f}s_{seg.end:.2f}s.mp4"
        frames: list[np.ndarray] = []
        for _idx, _ts, rgb in reader.iter_frames(
            video_path, start_time=seg.start, end_time=seg.end
        ):
            frames.append(rgb)
        if not frames:
            continue

        h, w, _ = frames[0].shape
        writer = cv2.VideoWriter(
            str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h)
        )
        try:
            for rgb in frames:
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        written.append(clip_path)

    return written
