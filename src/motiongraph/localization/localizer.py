"""Temporal action localization: sliding-window scoring, smoothing, tIoU, and Temporal NMS."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from motiongraph.types import LocalizationResult, TemporalSegment, WindowScore
from motiongraph.video.reader import VideoReader
from motiongraph.video.sampler import ClipSampler

if TYPE_CHECKING:
    from motiongraph.inference.recognizer import ActionRecognizer


def temporal_iou(seg_a: tuple[float, float], seg_b: tuple[float, float]) -> float:
    """Compute 1D Temporal Intersection over Union (tIoU) between two `[start, end]` intervals."""
    start_a, end_a = seg_a
    start_b, end_b = seg_b
    inter = max(0.0, min(end_a, end_b) - max(start_a, start_b))
    union = max(0.0, max(end_a, end_b) - min(start_a, start_b))
    if union <= 1e-9:
        return 0.0
    return float(inter / union)


def temporal_nms(
    segments: list[TemporalSegment],
    iou_threshold: float = 0.4,
    class_agnostic: bool = False,
) -> list[TemporalSegment]:
    """Apply Temporal Non-Maximum Suppression sorted by descending confidence."""
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: s.confidence, reverse=True)
    kept: list[TemporalSegment] = []
    for cand in ordered:
        suppress = False
        for prev in kept:
            if not class_agnostic and prev.label != cand.label:
                continue
            if temporal_iou((cand.start, cand.end), (prev.start, prev.end)) > iou_threshold:
                suppress = True
                break
        if not suppress:
            kept.append(cand)
    return sorted(kept, key=lambda s: (s.start, s.end))


def smooth_probability_matrix(probs: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Apply temporal box/triangular smoothing along axis 0 of `(W, C)` window probabilities."""
    if len(probs) <= 1 or kernel_size <= 1:
        return probs
    k = min(kernel_size, len(probs))
    if k % 2 == 0:
        k = max(1, k - 1)
    if k <= 1:
        return probs
    half = k // 2
    weights = np.array([half + 1 - abs(i - half) for i in range(k)], dtype=np.float32)
    weights /= weights.sum()

    padded = np.pad(probs, ((half, half), (0, 0)), mode="edge")
    out = np.zeros_like(probs, dtype=np.float32)
    for i in range(len(probs)):
        out[i] = (padded[i : i + k] * weights[:, None]).sum(axis=0)
    return out


class TemporalLocalizer:
    """Sliding-window temporal action localizer with smoothing, merging, and tNMS."""

    def __init__(
        self,
        recognizer: ActionRecognizer,
        clip_duration: float = 2.0,
        overlap: float = 0.5,
        confidence_threshold: float = 0.45,
        min_duration: float = 0.5,
        merge_gap: float = 0.35,
        smoothing_window: int = 3,
        nms_iou_threshold: float = 0.45,
        background_labels: tuple[str, ...] = ("background", "bg", "idle", "none"),
        unknown_label: str = "unknown",
        unknown_confidence_floor: float = 0.25,
        allow_overlapping: bool = False,
        top_k_per_window: int = 1,
        batch_size: int = 8,
    ) -> None:
        if clip_duration <= 0:
            raise ValueError("clip_duration must be > 0")
        if not (0.0 <= overlap < 1.0):
            raise ValueError("overlap must be in [0.0, 1.0)")
        self.recognizer = recognizer
        self.clip_duration = clip_duration
        self.overlap = overlap
        self.confidence_threshold = confidence_threshold
        self.min_duration = min_duration
        self.merge_gap = merge_gap
        self.smoothing_window = smoothing_window
        self.nms_iou_threshold = nms_iou_threshold
        self.background_labels = {b.lower() for b in background_labels}
        self.unknown_label = unknown_label
        self.unknown_confidence_floor = unknown_confidence_floor
        self.allow_overlapping = allow_overlapping
        self.top_k_per_window = max(1, top_k_per_window)
        self.batch_size = max(1, batch_size)

    def localize(self, video_path: str | Path) -> LocalizationResult:
        """Stream video windows, estimate action probabilities, and return temporal segments."""
        reader = VideoReader()
        meta = reader.inspect(video_path)
        model = self.recognizer.model
        sampler = ClipSampler(
            clip_length=model.clip_length,
            image_size=model.image_size,
            sampling_mode=self.recognizer.sampling_mode,
        )

        clips_buf: list[torch.Tensor] = []
        spans_buf: list[tuple[float, float]] = []
        raw_probs: list[np.ndarray] = []
        raw_offsets: list[np.ndarray] = []
        spans: list[tuple[float, float]] = []

        def _flush() -> None:
            if not clips_buf:
                return
            batch = torch.stack(clips_buf, dim=0).to(self.recognizer.device)
            with torch.inference_mode():
                out = model.forward_dict(batch)
                probs = torch.softmax(out["logits"], dim=-1).cpu().numpy()
                offsets = (
                    out["boundary_offsets"].cpu().numpy()
                    if "boundary_offsets" in out
                    else None
                )
            for idx in range(len(probs)):
                raw_probs.append(probs[idx])
                spans.append(spans_buf[idx])
                if offsets is not None:
                    raw_offsets.append(offsets[idx])
            clips_buf.clear()
            spans_buf.clear()

        for clip in sampler.iter_sliding_clips(
            video_path,
            clip_duration=self.clip_duration,
            overlap=self.overlap,
            reader=reader,
            device="cpu",
        ):
            clips_buf.append(clip.tensor)
            spans_buf.append((clip.start_time, clip.end_time))
            if len(clips_buf) >= self.batch_size:
                _flush()
        _flush()

        if not raw_probs:
            return LocalizationResult(
                video_path=str(video_path),
                duration=meta.duration,
                model_id=self.recognizer.model_id,
                segments=[],
                window_scores=[],
                class_names=list(model.class_names),
                is_calibrated=False,
                metadata={"fps": meta.fps, "clip_duration": self.clip_duration, "overlap": self.overlap},
            )

        prob_mat = np.stack(raw_probs, axis=0)
        smoothed = smooth_probability_matrix(prob_mat, kernel_size=self.smoothing_window)

        window_scores: list[WindowScore] = []
        candidates: list[TemporalSegment] = []
        class_names = list(model.class_names)

        for i, ((start, end), probs) in enumerate(zip(spans, smoothed, strict=True)):
            top_indices = np.argsort(probs)[::-1]
            best_idx = int(top_indices[0])
            best_prob = float(probs[best_idx])
            best_label = class_names[best_idx]

            # Optional boundary offset refinement when trained with predict_boundaries=True
            adj_start, adj_end = start, end
            if raw_offsets:
                s_off, e_off = float(raw_offsets[i][0]), float(raw_offsets[i][1])
                span = max(end - start, 1e-3)
                # Offsets centered around 0.5 refine within +-25% of window span
                adj_start = max(0.0, start + (s_off - 0.5) * 0.5 * span)
                adj_end = min(meta.duration if meta.duration > 0 else end, end + (e_off - 0.5) * 0.5 * span)
                if adj_end <= adj_start:
                    adj_start, adj_end = start, end

            window_scores.append(
                WindowScore(
                    start=float(start),
                    end=float(end),
                    center_time=float(0.5 * (start + end)),
                    probabilities=[float(x) for x in probs],
                    predicted_index=best_idx,
                    predicted_label=best_label,
                    confidence=best_prob,
                )
            )

            k_limit = self.top_k_per_window if self.allow_overlapping else 1
            for rank in range(min(k_limit, len(top_indices))):
                c_idx = int(top_indices[rank])
                c_prob = float(probs[c_idx])
                c_label = class_names[c_idx]
                if c_label.lower() in self.background_labels:
                    continue

                if c_prob >= self.confidence_threshold:
                    candidates.append(
                        TemporalSegment(
                            label=c_label,
                            start=float(adj_start),
                            end=float(adj_end),
                            duration=float(max(0.0, adj_end - adj_start)),
                            confidence=c_prob,
                            model_id=self.recognizer.model_id,
                            class_index=c_idx,
                            is_calibrated=False,
                            is_unknown=False,
                            probabilities={class_names[j]: float(probs[j]) for j in range(len(class_names))},
                        )
                    )
                elif rank == 0 and c_prob >= self.unknown_confidence_floor and self.unknown_label:
                    # Emit unknown only when non-background activity exists below class confidence threshold
                    pass

        merged = self._merge_adjacent_segments(candidates)
        filtered = [s for s in merged if s.duration >= self.min_duration]
        final_segments = temporal_nms(
            filtered,
            iou_threshold=self.nms_iou_threshold,
            class_agnostic=not self.allow_overlapping,
        )

        return LocalizationResult(
            video_path=str(video_path),
            duration=meta.duration,
            model_id=self.recognizer.model_id,
            segments=final_segments,
            window_scores=window_scores,
            class_names=class_names,
            is_calibrated=False,
            metadata={
                "fps": meta.fps,
                "clip_duration": self.clip_duration,
                "overlap": self.overlap,
                "confidence_threshold": self.confidence_threshold,
                "note": "Confidence scores are uncalibrated softmax scores.",
            },
        )

    def predict(self, video_path: str | Path) -> list[TemporalSegment]:
        """Convenience method matching the SDK target API: returns `list[TemporalSegment]`."""
        return self.localize(video_path).segments

    def _merge_adjacent_segments(self, segments: list[TemporalSegment]) -> list[TemporalSegment]:
        if not segments:
            return []
        by_label: dict[str, list[TemporalSegment]] = {}
        for seg in segments:
            by_label.setdefault(seg.label, []).append(seg)

        merged_all: list[TemporalSegment] = []
        for label, group in by_label.items():
            group_sorted = sorted(group, key=lambda s: s.start)
            cur = group_sorted[0]
            confs = [cur.confidence]
            for nxt in group_sorted[1:]:
                if nxt.start <= cur.end + self.merge_gap:
                    new_end = max(cur.end, nxt.end)
                    confs.append(nxt.confidence)
                    cur = TemporalSegment(
                        label=label,
                        start=cur.start,
                        end=new_end,
                        duration=max(0.0, new_end - cur.start),
                        confidence=float(np.mean(confs)),
                        model_id=cur.model_id,
                        class_index=cur.class_index,
                        is_calibrated=cur.is_calibrated,
                        is_unknown=cur.is_unknown,
                        probabilities=cur.probabilities,
                    )
                else:
                    merged_all.append(cur)
                    cur = nxt
                    confs = [cur.confidence]
            merged_all.append(cur)
        return sorted(merged_all, key=lambda s: (s.start, s.end))
