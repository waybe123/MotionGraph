"""Source-video-disjoint and group-aware dataset splitting with leakage checks."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from motiongraph.types import VideoRecord


def split_records_group_disjoint(
    records: list[VideoRecord],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[VideoRecord], list[VideoRecord], list[VideoRecord]]:
    """Split records into train/val/test without splitting any source video or group across splits."""
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-5:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    # Preserve pre-assigned splits if all records already specify train/val/test cleanly
    pre = [r.split.lower() if r.split else None for r in records]
    if records and all(s in {"train", "val", "valid", "test"} for s in pre):
        train_r = [r for r in records if r.split and r.split.lower() == "train"]
        val_r = [r for r in records if r.split and r.split.lower() in {"val", "valid"}]
        test_r = [r for r in records if r.split and r.split.lower() == "test"]
        if train_r and (val_r or test_r):
            assert_no_source_leakage(train_r, val_r, test_r)
            return train_r, val_r, test_r

    rng = np.random.default_rng(seed)

    # Stratify by primary label while keeping each group atomic
    by_label_groups: dict[str, dict[str, list[VideoRecord]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        lbl = rec.label or (rec.segments[0].label if rec.segments else "unlabeled")
        grp = rec.resolved_group()
        by_label_groups[lbl][grp].append(rec)

    train_out: list[VideoRecord] = []
    val_out: list[VideoRecord] = []
    test_out: list[VideoRecord] = []

    assigned_group_split: dict[str, str] = {}

    for _lbl, grp_map in sorted(by_label_groups.items()):
        groups = sorted(grp_map.keys())
        rng.shuffle(groups)
        n = len(groups)
        n_train = max(1, int(round(n * train_ratio))) if n >= 3 else max(1, n - 1)
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        if n_train + n_val >= n and n >= 2:
            n_val = max(0, n - n_train - 1)
        for i, grp in enumerate(groups):
            if grp in assigned_group_split:
                target = assigned_group_split[grp]
            elif i < n_train:
                target = "train"
            elif i < n_train + n_val:
                target = "val"
            else:
                target = "test"
            assigned_group_split[grp] = target

            for rec in grp_map[grp]:
                rec.split = target
                if target == "train":
                    train_out.append(rec)
                elif target == "val":
                    val_out.append(rec)
                else:
                    test_out.append(rec)

    assert_no_source_leakage(train_out, val_out, test_out)
    return train_out, val_out, test_out


def assert_no_source_leakage(
    train_records: list[VideoRecord],
    val_records: list[VideoRecord],
    test_records: list[VideoRecord],
) -> None:
    """Raise AssertionError if any source video path or group ID spans multiple splits."""

    def _keys(recs: list[VideoRecord]) -> tuple[set[str], set[str]]:
        paths = {str(Path(r.video_path).resolve()) for r in recs}
        groups = {r.resolved_group() for r in recs}
        return paths, groups

    tr_p, tr_g = _keys(train_records)
    va_p, va_g = _keys(val_records)
    te_p, te_g = _keys(test_records)

    for name_a, set_a, name_b, set_b in [
        ("train_paths", tr_p, "val_paths", va_p),
        ("train_paths", tr_p, "test_paths", te_p),
        ("val_paths", va_p, "test_paths", te_p),
        ("train_groups", tr_g, "val_groups", va_g),
        ("train_groups", tr_g, "test_groups", te_g),
        ("val_groups", va_g, "test_groups", te_g),
    ]:
        overlap = set_a & set_b
        if overlap:
            raise AssertionError(
                f"Data leakage detected between {name_a} and {name_b}: {sorted(overlap)[:5]}"
            )
