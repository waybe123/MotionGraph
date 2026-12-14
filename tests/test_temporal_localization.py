"""Temporal IoU, Temporal NMS, smoothing, and boundary localization tests."""

from __future__ import annotations

import numpy as np

from motiongraph.evaluation import compute_localization_metrics
from motiongraph.localization import (
    smooth_probability_matrix,
    temporal_iou,
    temporal_nms,
)
from motiongraph.types import GroundTruthSegment, TemporalSegment


def test_temporal_iou_and_nms() -> None:
    assert temporal_iou((1.0, 3.0), (2.0, 4.0)) == pytest.approx(1.0 / 3.0)
    assert temporal_iou((0.0, 1.0), (2.0, 3.0)) == 0.0

    segs = [
        TemporalSegment(label="walk", start=1.0, end=3.0, duration=2.0, confidence=0.9, model_id="m"),
        TemporalSegment(label="walk", start=1.2, end=3.1, duration=1.9, confidence=0.6, model_id="m"),
        TemporalSegment(label="jump", start=5.0, end=6.5, duration=1.5, confidence=0.8, model_id="m"),
    ]
    kept = temporal_nms(segs, iou_threshold=0.4)
    assert len(kept) == 2
    assert kept[0].label == "walk" and kept[0].confidence == 0.9
    assert kept[1].label == "jump"


def test_probability_smoothing_and_localization_metrics() -> None:
    raw = np.array([[0.1, 0.9], [0.8, 0.2], [0.1, 0.9], [0.1, 0.9]], dtype=np.float32)
    sm = smooth_probability_matrix(raw, kernel_size=3)
    assert sm.shape == raw.shape
    assert sm[2, 1] > sm[2, 0]

    preds = {
        "v1.mp4": [
            TemporalSegment(label="slide_right", start=1.4, end=4.1, duration=2.7, confidence=0.92, model_id="m"),
            TemporalSegment(label="slide_left", start=5.6, end=8.0, duration=2.4, confidence=0.88, model_id="m"),
        ]
    }
    gts = {
        "v1.mp4": [
            GroundTruthSegment(label="slide_right", start=1.5, end=4.0),
            GroundTruthSegment(label="slide_left", start=5.5, end=8.0),
        ]
    }
    metrics = compute_localization_metrics(preds, gts, tiou_threshold=0.5)
    assert metrics.segment_precision == 1.0
    assert metrics.segment_recall == 1.0
    assert metrics.mean_matched_tiou > 0.85
    assert metrics.map_by_tiou["mAP@0.5"] == 1.0


import pytest  # noqa: E402
