"""JSON, CSV, and Markdown reporting + action frequency and duration statistics."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from motiongraph.types import LocalizationResult, TemporalSegment


def compute_segment_statistics(segments: list[TemporalSegment]) -> dict[str, Any]:
    """Compute action frequency counts and duration statistics from localized segments."""
    by_label: dict[str, list[float]] = defaultdict(list)
    for seg in segments:
        by_label[seg.label].append(seg.duration)

    per_action: dict[str, dict[str, float | int]] = {}
    for label, durs in sorted(by_label.items()):
        arr = np.asarray(durs, dtype=np.float64)
        per_action[label] = {
            "count": int(len(arr)),
            "total_duration_sec": float(arr.sum()),
            "mean_duration_sec": float(arr.mean()),
            "min_duration_sec": float(arr.min()),
            "max_duration_sec": float(arr.max()),
        }

    total_action_dur = sum(s.duration for s in segments)
    return {
        "total_segments": len(segments),
        "total_action_duration_sec": float(total_action_dur),
        "per_action": per_action,
    }


def export_localization_json(result: LocalizationResult, output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = result.to_dict()
    payload["statistics"] = compute_segment_statistics(result.segments)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def export_localization_csv(result: LocalizationResult, output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["video_path", "label", "start_sec", "end_sec", "duration_sec", "confidence", "model_id", "is_calibrated"]
        )
        for seg in result.segments:
            writer.writerow(
                [
                    result.video_path,
                    seg.label,
                    f"{seg.start:.4f}",
                    f"{seg.end:.4f}",
                    f"{seg.duration:.4f}",
                    f"{seg.confidence:.6f}",
                    seg.model_id,
                    seg.is_calibrated,
                ]
            )
    return out


def export_localization_markdown(result: LocalizationResult, output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = compute_segment_statistics(result.segments)
    lines = [
        "# MotionGraph Temporal Localization Report",
        "",
        f"- **Video:** `{result.video_path}`",
        f"- **Duration:** `{result.duration:.2f}s`",
        f"- **Model:** `{result.model_id}`",
        f"- **Calibrated Probabilities:** `{result.is_calibrated}` (uncalibrated softmax scores)",
        f"- **Detected Segments:** `{stats['total_segments']}`",
        "",
        "## Timestamped Action Timeline",
        "",
        "| # | Action | Start (s) | End (s) | Duration (s) | Score |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for i, seg in enumerate(result.segments, 1):
        lines.append(
            f"| {i} | {seg.label} | {seg.start:.2f} | {seg.end:.2f} | {seg.duration:.2f} | {seg.confidence:.3f} |"
        )
    if not result.segments:
        lines.append("| - | *(no action segments above threshold)* | - | - | - | - |")

    lines.extend(["", "## Action Frequency & Duration Summary", ""])
    if stats["per_action"]:
        lines.extend(
            [
                "| Action | Count | Total (s) | Mean (s) | Min (s) | Max (s) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for act, d in stats["per_action"].items():
            lines.append(
                f"| {act} | {d['count']} | {d['total_duration_sec']:.2f} | {d['mean_duration_sec']:.2f} | {d['min_duration_sec']:.2f} | {d['max_duration_sec']:.2f} |"
            )
    else:
        lines.append("No action segments detected.")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
