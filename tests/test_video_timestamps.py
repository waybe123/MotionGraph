"""Video decoding, timestamp preservation, sampling, padding, and corrupted-file tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from motiongraph.video.reader import VideoDecodeError, VideoReader, write_synthetic_video
from motiongraph.video.sampler import (
    ClipSampler,
    pad_sequence,
    select_indices_adaptive_motion,
    select_indices_uniform,
)
from motiongraph.video.transforms import preprocess_frames


def test_video_metadata_and_timestamps_mp4_and_avi(tmp_path: Path) -> None:
    fps = 15.0
    n_frames = 30
    frames = np.zeros((n_frames, 64, 64, 3), dtype=np.uint8)
    for i in range(n_frames):
        frames[i, :, :, 0] = (i * 8) % 255

    mp4_path = write_synthetic_video(tmp_path / "sample.mp4", frames, fps=fps)
    avi_path = write_synthetic_video(tmp_path / "sample.avi", frames, fps=fps)

    reader = VideoReader(max_frames_in_memory=16)
    for vid in (mp4_path, avi_path):
        meta = reader.inspect(vid)
        assert not meta.is_corrupted
        assert meta.width == 64 and meta.height == 64
        assert meta.fps == pytest.approx(fps, abs=0.5)
        assert meta.duration >= 1.8

        ts_list = [ts for _, ts, _ in reader.iter_frames(vid)]
        assert len(ts_list) == n_frames
        assert ts_list == sorted(ts_list)
        assert ts_list[-1] > 1.5


def test_streaming_sliding_windows_bounded_memory(tmp_path: Path) -> None:
    frames = np.random.default_rng(1).integers(0, 255, size=(45, 48, 48, 3), dtype=np.uint8)
    vid = write_synthetic_video(tmp_path / "stream.mp4", frames, fps=15.0)  # 3.0s

    reader = VideoReader(max_frames_in_memory=24)
    windows = list(reader.iter_streaming_windows(vid, window_duration=1.0, overlap=0.5))
    assert len(windows) >= 4
    for w in windows:
        assert w.timestamps[0] < w.timestamps[-1]
        assert w.num_frames <= 24


def test_corrupted_video_handling(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"not a valid video header 12345")
    reader = VideoReader()
    meta = reader.inspect(bad)
    assert meta.is_corrupted is True
    with pytest.raises(VideoDecodeError):
        reader.read_range(bad)


def test_padding_and_sampling_modes(tmp_path: Path) -> None:
    short_frames = np.zeros((5, 32, 32, 3), dtype=np.uint8)
    ts = [i / 10.0 for i in range(5)]
    idx = list(range(5))
    padded, out_ts, out_idx, n_pad = pad_sequence(
        short_frames, ts, idx, target_length=12, pad_mode="repeat_last", fps=10.0
    )
    assert n_pad == 7
    assert padded.shape[0] == 12
    assert len(out_ts) == 12
    assert out_ts[-1] > ts[-1]

    # Adaptive motion concentrates samples where motion happens
    motion_frames = np.zeros((20, 32, 32, 3), dtype=np.uint8)
    motion_frames[12:18, 8:24, 8:24, :] = 250
    for k in range(12, 18):
        motion_frames[k, k : k + 6, k : k + 6, 1] = 255
    uni = select_indices_uniform(20, 8)
    ada = select_indices_adaptive_motion(motion_frames, 8)
    assert len(uni) == 8 and len(ada) == 8

    # CPU preprocessing sanity
    t_cpu = preprocess_frames(motion_frames[:8], image_size=64, device="cpu")
    assert tuple(t_cpu.shape) == (3, 8, 64, 64)

    # Sampler on short video with temporal padding
    short_vid = write_synthetic_video(tmp_path / "short.mp4", short_frames, fps=10.0)
    sampler = ClipSampler(clip_length=12, image_size=64)
    sample = sampler.sample_video(short_vid)
    assert tuple(sample.tensor.shape) == (3, 12, 64, 64)
    assert sample.padded_frames == 7
