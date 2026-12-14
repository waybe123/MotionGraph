"""Dataset validation and class distribution analysis."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from motiongraph.types import VideoRecord
from motiongraph.video.reader import VideoReader


@dataclass(slots=True)
class DatasetReport:
    """Validation and distribution summary for a dataset."""

    num_videos: int
    num_valid: int
    num_corrupted: int
    num_missing: int
    class_distribution: dict[str, int]
    segment_class_distribution: dict[str, int]
    split_distribution: dict[str, int]
    unique_groups: int
    total_duration_sec: float
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_videos": self.num_videos,
            "num_valid": self.num_valid,
            "num_corrupted": self.num_corrupted,
            "num_missing": self.num_missing,
            "class_distribution": self.class_distribution,
            "segment_class_distribution": self.segment_class_distribution,
            "split_distribution": self.split_distribution,
            "unique_groups": self.unique_groups,
            "total_duration_sec": self.total_duration_sec,
            "errors": self.errors,
        }


def validate_and_analyze_dataset(
    records: list[VideoRecord],
    inspect_videos: bool = True,
) -> DatasetReport:
    """Validate file integrity, temporal boundary sanity, and class distributions."""
    reader = VideoReader()
    class_counts: Counter[str] = Counter()
    seg_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    groups: set[str] = set()
    errors: list[str] = []
    num_valid = 0
    num_corrupted = 0
    num_missing = 0
    total_duration = 0.0

    for rec in records:
        groups.add(rec.resolved_group())
        if rec.label:
            class_counts[rec.label] += 1
        split_counts[rec.split or "unassigned"] += 1

        p = Path(rec.video_path)
        if not p.exists():
            num_missing += 1
            errors.append(f"Missing video: {rec.video_path}")
            continue

        duration = rec.duration or 0.0
        if inspect_videos:
            meta = reader.inspect(p)
            if meta.is_corrupted or meta.frame_count <= 0:
                num_corrupted += 1
                errors.append(f"Corrupted video {rec.video_path}: {'; '.join(meta.warnings)}")
                continue
            duration = meta.duration
            rec.duration = duration

        total_duration += duration
        num_valid += 1

        for seg in rec.segments:
            seg_counts[seg.label] += 1
            if seg.start < 0 or seg.end <= seg.start:
                errors.append(
                    f"Invalid segment [{seg.start}, {seg.end}] in {rec.video_path}"
                )
            if duration > 0 and seg.end > duration + 0.5:
                errors.append(
                    f"Segment end {seg.end:.2f}s exceeds duration {duration:.2f}s in {rec.video_path}"
                )

    return DatasetReport(
        num_videos=len(records),
        num_valid=num_valid,
        num_corrupted=num_corrupted,
        num_missing=num_missing,
        class_distribution=dict(sorted(class_counts.items())),
        segment_class_distribution=dict(sorted(seg_counts.items())),
        split_distribution=dict(sorted(split_counts.items())),
        unique_groups=len(groups),
        total_duration_sec=float(total_duration),
        errors=errors,
    )
