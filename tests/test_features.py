"""Tests for heuristic motion vs learned visual features and feature caching."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from motiongraph.features import (
    FeatureCache,
    SpatiotemporalFeatureExtractor,
    extract_heuristic_motion_bundle,
)
from motiongraph.video.reader import write_synthetic_video


def test_heuristic_motion_vs_learned_features_and_cache(tmp_path: Path) -> None:
    frames = np.zeros((16, 64, 64, 3), dtype=np.uint8)
    for t in range(16):
        cv2.circle(frames[t], (10 + t * 3, 32), 6, (255, 255, 255), -1)

    vid = write_synthetic_video(tmp_path / "motion.mp4", frames, fps=15.0)
    ts = [t / 15.0 for t in range(16)]

    motion_bundle = extract_heuristic_motion_bundle(frames, ts, include_optical_flow=True)
    assert motion_bundle.feature_kind == "heuristic_motion"
    assert motion_bundle.extra["mean_motion_magnitude"] > 0.0

    extractor = SpatiotemporalFeatureExtractor(feature_dim=64, device="cpu")
    clip = torch.rand(3, 16, 64, 64)
    learned_bundle = extractor.extract_learned(clip, ts)
    assert learned_bundle.feature_kind == "learned_visual"
    assert learned_bundle.features.shape == (16, 64)

    cache = FeatureCache(tmp_path / "cache")
    key1 = cache.make_key(vid, {"dim": 64, "kind": "learned"})
    key2 = cache.make_key(vid, {"dim": 128, "kind": "learned"})
    assert key1 != key2
    assert cache.get(key1) is None

    cache.put(key1, learned_bundle)
    loaded = cache.get(key1)
    assert loaded is not None
    assert loaded.feature_kind == "learned_visual"
    assert np.allclose(loaded.features, learned_bundle.features, atol=1e-5)
