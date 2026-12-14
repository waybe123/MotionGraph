"""Dataset manifest, source-video-disjoint splitting, and leakage prevention tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from motiongraph.datasets import (
    SyntheticActionGenerator,
    assert_no_source_leakage,
    infer_source_group,
    load_dataset,
    split_records_group_disjoint,
    validate_and_analyze_dataset,
)
from motiongraph.types import VideoRecord


def test_ucf_and_kth_group_inference() -> None:
    assert infer_source_group(Path("v_Archery_g04_c02.avi")) == "Archery_g04"
    assert infer_source_group(Path("v_Archery_g04_c05.avi")) == "Archery_g04"
    assert infer_source_group(Path("person12_walking_d1_uncomp.avi")) == "person12"


def test_source_disjoint_split_prevents_leakage(tmp_path: Path) -> None:
    gen = SyntheticActionGenerator(width=64, height=64, fps=10.0, seed=7)
    records = gen.generate_classification_dataset(
        tmp_path / "synth", videos_per_class=6, clip_seconds=1.0, classes=("slide_right", "slide_left")
    )
    # Assign shared groups across pairs to simulate multiple clips from same source video
    for i, r in enumerate(records):
        r.group_id = f"{r.label}_source_{i // 2}"

    train_r, val_r, test_r = split_records_group_disjoint(records, seed=42)
    assert len(train_r) + len(val_r) + len(test_r) == len(records)
    assert_no_source_leakage(train_r, val_r, test_r)

    # Confirm leakage detector catches deliberate group overlap
    leaked_val = [VideoRecord(video_path="dummy_x.mp4", label="slide_right", group_id=train_r[0].resolved_group())]
    with pytest.raises(AssertionError):
        assert_no_source_leakage(train_r, leaked_val, test_r)

    loaded = load_dataset(tmp_path / "synth" / "manifest.json")
    report = validate_and_analyze_dataset(loaded, inspect_videos=True)
    assert report.num_valid == 12
    assert report.num_corrupted == 0
