"""Dataset manifest loading and saving for folders, CSV, and JSON annotations."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from motiongraph.types import GroundTruthSegment, VideoRecord
from motiongraph.video.reader import SUPPORTED_EXTENSIONS

_UCF_GROUP_RE = re.compile(r"^v_([^_]+)_g(\d+)_c\d+", re.IGNORECASE)
_KTH_GROUP_RE = re.compile(r"^(person\d+)_([a-zA-Z]+)_", re.IGNORECASE)


def infer_source_group(video_path: Path, label: str | None = None) -> str:
    """Infer a source-video or subject group ID to prevent clip-level data leakage."""
    stem = video_path.stem
    ucf_m = _UCF_GROUP_RE.match(stem)
    if ucf_m:
        cls_name, grp = ucf_m.group(1), ucf_m.group(2)
        return f"{cls_name}_g{grp}"
    kth_m = _KTH_GROUP_RE.match(stem)
    if kth_m:
        return kth_m.group(1)
    prefix = f"{label}_" if label else ""
    return f"{prefix}{stem}"


def load_folder_dataset(
    root_dir: str | Path,
    split_subdirs: tuple[str, ...] = ("train", "val", "test"),
) -> list[VideoRecord]:
    """Load a folder-structured video dataset (`root/<class>/*.mp4` or `root/<split>/<class>/*.avi`)."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    records: list[VideoRecord] = []
    subdirs = [d for d in sorted(root.iterdir()) if d.is_dir()]
    has_splits = any(d.name.lower() in split_subdirs for d in subdirs)

    if has_splits:
        for split_dir in subdirs:
            split_name = split_dir.name.lower()
            for class_dir in sorted(split_dir.iterdir()):
                if not class_dir.is_dir():
                    continue
                label = class_dir.name
                for vid in sorted(class_dir.rglob("*")):
                    if vid.is_file() and vid.suffix.lower() in SUPPORTED_EXTENSIONS:
                        grp = infer_source_group(vid, label=label)
                        records.append(
                            VideoRecord(
                                video_path=str(vid),
                                label=label,
                                source_video_id=vid.stem,
                                group_id=grp,
                                split=split_name,
                            )
                        )
    else:
        for class_dir in subdirs:
            label = class_dir.name
            for vid in sorted(class_dir.rglob("*")):
                if vid.is_file() and vid.suffix.lower() in SUPPORTED_EXTENSIONS:
                    grp = infer_source_group(vid, label=label)
                    records.append(
                        VideoRecord(
                            video_path=str(vid),
                            label=label,
                            source_video_id=vid.stem,
                            group_id=grp,
                            split=None,
                        )
                    )
    return records


def load_json_manifest(manifest_path: str | Path) -> list[VideoRecord]:
    """Load dataset records and optional temporal segments from a JSON manifest."""
    p = Path(manifest_path)
    base_dir = p.parent
    data = json.loads(p.read_text(encoding="utf-8"))
    items = data["videos"] if isinstance(data, dict) and "videos" in data else data
    records: list[VideoRecord] = []
    for item in items:
        raw_path = Path(item["video_path"])
        resolved = raw_path if raw_path.is_absolute() else (base_dir / raw_path)
        segs = [
            GroundTruthSegment(
                label=str(s["label"]),
                start=float(s["start"]),
                end=float(s["end"]),
            )
            for s in item.get("segments", [])
        ]
        records.append(
            VideoRecord(
                video_path=str(resolved),
                label=item.get("label"),
                source_video_id=item.get("source_video_id"),
                group_id=item.get("group_id"),
                split=item.get("split"),
                segments=segs,
                duration=item.get("duration"),
                metadata=dict(item.get("metadata", {})),
            )
        )
    return records


def save_json_manifest(
    records: list[VideoRecord],
    output_path: str | Path,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save `VideoRecord` entries (including temporal annotations) as JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": extra_metadata or {},
        "videos": [
            {
                "video_path": r.video_path,
                "label": r.label,
                "source_video_id": r.source_video_id,
                "group_id": r.group_id,
                "split": r.split,
                "duration": r.duration,
                "segments": [
                    {"label": s.label, "start": s.start, "end": s.end}
                    for s in r.segments
                ],
                "metadata": r.metadata,
            }
            for r in records
        ],
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def load_csv_manifest(manifest_path: str | Path) -> list[VideoRecord]:
    """Load dataset records from CSV (`video_path,label,start,end,group_id,split`)."""
    p = Path(manifest_path)
    base_dir = p.parent
    grouped: dict[str, VideoRecord] = {}
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_path = Path(row["video_path"])
            resolved = str(raw_path if raw_path.is_absolute() else (base_dir / raw_path))
            rec = grouped.get(resolved)
            if rec is None:
                rec = VideoRecord(
                    video_path=resolved,
                    label=row.get("label") or None,
                    source_video_id=row.get("source_video_id") or Path(resolved).stem,
                    group_id=row.get("group_id") or None,
                    split=row.get("split") or None,
                    segments=[],
                )
                grouped[resolved] = rec
            if row.get("start") not in (None, "") and row.get("end") not in (None, ""):
                rec.segments.append(
                    GroundTruthSegment(
                        label=str(row["label"]),
                        start=float(row["start"]),
                        end=float(row["end"]),
                    )
                )
    return list(grouped.values())


def load_dataset(source: str | Path) -> list[VideoRecord]:
    """Auto-detect folder, JSON, or CSV dataset source."""
    p = Path(source)
    if p.is_dir():
        return load_folder_dataset(p)
    if p.suffix.lower() == ".json":
        return load_json_manifest(p)
    if p.suffix.lower() == ".csv":
        return load_csv_manifest(p)
    raise ValueError(f"Unsupported dataset source: {source}")
