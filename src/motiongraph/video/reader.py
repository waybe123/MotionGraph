"""Timestamp-aware multi-format video decoding and bounded streaming."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from pathlib import Path

import av
import cv2
import numpy as np

from motiongraph.types import FrameBatch, VideoMetadata

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class VideoDecodeError(RuntimeError):
    """Raised when a video file cannot be opened or contains no readable frames."""


class VideoReader:
    """Memory-bounded, timestamp-aware video reader with PyAV primary and OpenCV fallback."""

    def __init__(
        self,
        max_frames_in_memory: int = 512,
        prefer_backend: str = "av",
    ) -> None:
        if max_frames_in_memory < 1:
            raise ValueError("max_frames_in_memory must be >= 1")
        self.max_frames_in_memory = max_frames_in_memory
        self.prefer_backend = prefer_backend

    def inspect(self, path: str | Path) -> VideoMetadata:
        """Extract metadata without loading all video frames into memory."""
        video_path = Path(path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        warnings: list[str] = []
        if video_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            warnings.append(f"Extension {video_path.suffix} is outside primary tested containers.")

        if self.prefer_backend == "av":
            try:
                return self._inspect_av(video_path, warnings)
            except Exception as exc:
                warnings.append(f"PyAV inspect failed ({exc}); falling back to OpenCV.")

        try:
            return self._inspect_cv2(video_path, warnings)
        except Exception as exc:
            return VideoMetadata(
                path=str(video_path),
                container_format=video_path.suffix.lstrip(".").lower() or "unknown",
                codec=None,
                width=0,
                height=0,
                fps=0.0,
                frame_count=0,
                duration=0.0,
                is_corrupted=True,
                warnings=warnings + [f"Decode failed: {exc}"],
            )

    def _inspect_av(self, video_path: Path, warnings: list[str]) -> VideoMetadata:
        with av.open(str(video_path)) as container:
            if not container.streams.video:
                raise VideoDecodeError(f"No video stream in {video_path}")
            stream = container.streams.video[0]
            fps = float(stream.average_rate or stream.guessed_rate or 0.0)
            if fps <= 0:
                fps = 25.0
                warnings.append("FPS missing from stream header; defaulted to 25.0 fps.")

            frame_count = int(stream.frames or 0)
            duration = 0.0
            if stream.duration is not None and stream.time_base is not None:
                duration = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                duration = float(container.duration / av.time_base)

            if frame_count <= 0 and duration > 0:
                frame_count = max(1, int(round(duration * fps)))
            elif duration <= 0 and frame_count > 0:
                duration = float(frame_count / fps)

            # Verify at least one frame decodes when metadata looks suspicious
            if frame_count <= 0 or stream.codec_context.width <= 0:
                count = 0
                last_ts = 0.0
                width = int(stream.codec_context.width or 0)
                height = int(stream.codec_context.height or 0)
                for idx, frame in enumerate(container.decode(video=0)):
                    if idx == 0:
                        width = frame.width
                        height = frame.height
                    count += 1
                    if frame.pts is not None and stream.time_base is not None:
                        last_ts = float(frame.pts * stream.time_base)
                if count == 0:
                    raise VideoDecodeError("Zero readable frames in stream.")
                frame_count = count
                duration = max(duration, last_ts + (1.0 / fps))
            else:
                width = int(stream.codec_context.width)
                height = int(stream.codec_context.height)

            return VideoMetadata(
                path=str(video_path),
                container_format=str(container.format.name),
                codec=str(stream.codec_context.name),
                width=width,
                height=height,
                fps=fps,
                frame_count=frame_count,
                duration=max(0.0, duration),
                pixel_format=str(stream.codec_context.pix_fmt),
                is_corrupted=False,
                warnings=warnings,
            )

    def _inspect_cv2(self, video_path: Path, warnings: list[str]) -> VideoMetadata:
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                raise VideoDecodeError(f"OpenCV could not open {video_path}")
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0:
                fps = 25.0
                warnings.append("FPS missing from OpenCV stream; defaulted to 25.0 fps.")
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration = float(frame_count / fps) if frame_count > 0 else 0.0
            if width <= 0 or height <= 0:
                raise VideoDecodeError("Invalid video dimensions.")
            return VideoMetadata(
                path=str(video_path),
                container_format=video_path.suffix.lstrip(".").lower(),
                codec="unknown",
                width=width,
                height=height,
                fps=fps,
                frame_count=frame_count,
                duration=duration,
                is_corrupted=False,
                warnings=warnings,
            )
        finally:
            cap.release()

    def iter_frames(
        self,
        path: str | Path,
        start_time: float = 0.0,
        end_time: float | None = None,
        target_size: tuple[int, int] | None = None,
        allow_partial_on_error: bool = True,
    ) -> Iterator[tuple[int, float, np.ndarray]]:
        """Stream `(frame_index, timestamp_sec, rgb_uint8_hwc)` with bounded memory."""
        video_path = Path(path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        if self.prefer_backend == "av":
            try:
                yield from self._iter_frames_av(
                    video_path, start_time, end_time, target_size, allow_partial_on_error
                )
                return
            except VideoDecodeError:
                raise
            except Exception:
                pass

        yield from self._iter_frames_cv2(
            video_path, start_time, end_time, target_size, allow_partial_on_error
        )

    def _iter_frames_av(
        self,
        video_path: Path,
        start_time: float,
        end_time: float | None,
        target_size: tuple[int, int] | None,
        allow_partial_on_error: bool,
    ) -> Iterator[tuple[int, float, np.ndarray]]:
        yielded = 0
        with av.open(str(video_path)) as container:
            if not container.streams.video:
                raise VideoDecodeError(f"No video stream found in {video_path}")
            stream = container.streams.video[0]
            fps = float(stream.average_rate or stream.guessed_rate or 25.0)
            time_base = stream.time_base

            if start_time > 0 and time_base is not None:
                try:
                    seek_pts = int(max(0.0, start_time - 0.5) / float(time_base))
                    container.seek(seek_pts, stream=stream, any_frame=False, backward=True)
                except Exception:
                    pass

            try:
                for idx, frame in enumerate(container.decode(video=0)):
                    if frame.pts is not None and time_base is not None:
                        ts = float(frame.pts * time_base)
                    else:
                        ts = float(idx / max(fps, 1e-6))

                    if ts < start_time - 1e-4:
                        continue
                    if end_time is not None and ts > end_time + 1e-4:
                        break

                    rgb = frame.to_ndarray(format="rgb24")
                    if target_size is not None:
                        h, w = target_size
                        if rgb.shape[0] != h or rgb.shape[1] != w:
                            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
                    yielded += 1
                    yield idx, ts, rgb
            except Exception as exc:
                if not allow_partial_on_error or yielded == 0:
                    raise VideoDecodeError(f"Error decoding {video_path}: {exc}") from exc

        if yielded == 0 and start_time <= 0.0:
            raise VideoDecodeError(f"Decoded zero frames from {video_path}")

    def _iter_frames_cv2(
        self,
        video_path: Path,
        start_time: float,
        end_time: float | None,
        target_size: tuple[int, int] | None,
        allow_partial_on_error: bool,
    ) -> Iterator[tuple[int, float, np.ndarray]]:
        cap = cv2.VideoCapture(str(video_path))
        yielded = 0
        try:
            if not cap.isOpened():
                raise VideoDecodeError(f"Cannot open video: {video_path}")
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if start_time > 0:
                cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000.0)
            idx = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                ts = pos_msec / 1000.0 if pos_msec > 0 else float(idx / max(fps, 1e-6))
                if ts < start_time - 1e-4:
                    idx += 1
                    continue
                if end_time is not None and ts > end_time + 1e-4:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if target_size is not None:
                    h, w = target_size
                    if rgb.shape[0] != h or rgb.shape[1] != w:
                        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
                yielded += 1
                yield idx, ts, rgb
                idx += 1
        except Exception as exc:
            if not allow_partial_on_error or yielded == 0:
                raise VideoDecodeError(f"OpenCV decode failure on {video_path}: {exc}") from exc
        finally:
            cap.release()

    def read_range(
        self,
        path: str | Path,
        start_time: float = 0.0,
        end_time: float | None = None,
        target_size: tuple[int, int] | None = None,
        max_frames: int | None = None,
    ) -> FrameBatch:
        """Read frames within `[start_time, end_time]` bounded by `max_frames_in_memory`."""
        meta = self.inspect(path)
        if meta.is_corrupted:
            raise VideoDecodeError(f"Corrupted video {path}: {'; '.join(meta.warnings)}")

        limit = min(max_frames or self.max_frames_in_memory, self.max_frames_in_memory)
        frames: list[np.ndarray] = []
        timestamps: list[float] = []
        indices: list[int] = []

        for idx, ts, rgb in self.iter_frames(
            path, start_time=start_time, end_time=end_time, target_size=target_size
        ):
            frames.append(rgb)
            timestamps.append(ts)
            indices.append(idx)
            if len(frames) >= limit:
                break

        if not frames:
            raise VideoDecodeError(f"No frames read in [{start_time}, {end_time}] from {path}")

        return FrameBatch(
            frames=np.stack(frames, axis=0),
            timestamps=timestamps,
            frame_indices=indices,
            metadata=meta,
        )

    def iter_streaming_windows(
        self,
        path: str | Path,
        window_duration: float,
        overlap: float = 0.5,
        target_size: tuple[int, int] | None = None,
    ) -> Iterator[FrameBatch]:
        """Single-pass streaming sliding-window generator using a bounded deque buffer."""
        if window_duration <= 0:
            raise ValueError("window_duration must be > 0")
        if not (0.0 <= overlap < 1.0):
            raise ValueError("overlap must be in [0.0, 1.0)")

        meta = self.inspect(path)
        if meta.is_corrupted:
            raise VideoDecodeError(f"Corrupted video {path}: {'; '.join(meta.warnings)}")

        stride = window_duration * (1.0 - overlap)
        buffer: deque[tuple[int, float, np.ndarray]] = deque(maxlen=self.max_frames_in_memory)
        next_window_start: float | None = None
        last_ts = 0.0

        for idx, ts, rgb in self.iter_frames(path, target_size=target_size):
            if next_window_start is None:
                next_window_start = ts
            buffer.append((idx, ts, rgb))
            last_ts = ts

            while next_window_start is not None and ts >= next_window_start + window_duration:
                win_end = next_window_start + window_duration
                win_items = [item for item in buffer if next_window_start - 1e-4 <= item[1] <= win_end]
                if win_items:
                    yield FrameBatch(
                        frames=np.stack([x[2] for x in win_items], axis=0),
                        timestamps=[x[1] for x in win_items],
                        frame_indices=[x[0] for x in win_items],
                        metadata=meta,
                    )
                next_window_start += stride
                while buffer and buffer[0][1] < next_window_start - 1e-4:
                    buffer.popleft()

        # Emit tail window for variable-length / short videos
        if buffer and next_window_start is not None:
            tail_items = [item for item in buffer if item[1] >= next_window_start - 1e-4]
            if not tail_items:
                tail_items = list(buffer)
            if tail_items and (last_ts >= next_window_start or next_window_start == tail_items[0][1]):
                yield FrameBatch(
                    frames=np.stack([x[2] for x in tail_items], axis=0),
                    timestamps=[x[1] for x in tail_items],
                    frame_indices=[x[0] for x in tail_items],
                    metadata=meta,
                )


def write_synthetic_video(
    output_path: str | Path,
    frames: np.ndarray,
    fps: float = 15.0,
) -> Path:
    """Write an RGB `(T, H, W, 3)` uint8 array to an MP4/AVI video file cleanly."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected (T, H, W, 3) frames, got {frames.shape}")
    t, h, w, _ = frames.shape
    if t == 0:
        raise ValueError("Cannot write empty frame sequence")

    ext = out.suffix.lower()
    fourcc_str = "mp4v" if ext in {".mp4", ".mov"} else "MJPG"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*fourcc_str), float(fps), (w, h))
    if not writer.isOpened():
        raise VideoDecodeError(f"Failed to open VideoWriter for {out}")
    try:
        for i in range(t):
            bgr = cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR)
            writer.write(bgr)
    finally:
        writer.release()
    return out
