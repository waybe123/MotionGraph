"""Action recognition and temporal action localization evaluation metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from motiongraph.localization.localizer import temporal_iou
from motiongraph.types import GroundTruthSegment, TemporalSegment


@dataclass(slots=True)
class RecognitionEvalMetrics:
    """Classification metrics computed strictly against ground-truth labels."""

    num_samples: int
    top1_accuracy: float
    top5_accuracy: float | None
    balanced_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    per_class_accuracy: dict[str, float]
    confusion_matrix: list[list[int]]
    class_names: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class LocalizationEvalMetrics:
    """Temporal action localization metrics computed strictly against ground-truth segments."""

    num_videos: int
    num_gt_segments: int
    num_pred_segments: int
    tiou_threshold: float
    mean_matched_tiou: float
    segment_precision: float
    segment_recall: float
    segment_f1: float
    boundary_start_mae_sec: float
    boundary_end_mae_sec: float
    false_positive_segment_rate: float
    missed_action_rate: float
    map_by_tiou: dict[str, float]
    mean_ap: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_recognition_metrics(
    y_true: list[int],
    prob_matrix: np.ndarray,
    class_names: list[str],
) -> RecognitionEvalMetrics:
    """Compute top-1, top-5, macro P/R/F1, balanced accuracy, per-class accuracy, confusion matrix."""
    if len(y_true) == 0:
        raise ValueError("Cannot evaluate recognition metrics on empty ground-truth list.")

    y_arr = np.asarray(y_true, dtype=np.int64)
    y_pred = np.argmax(prob_matrix, axis=-1)

    top1 = float(accuracy_score(y_arr, y_pred))
    bal_acc = float(balanced_accuracy_score(y_arr, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_arr, y_pred, average="macro", zero_division=0
    )

    top5: float | None = None
    if prob_matrix.shape[1] >= 5:
        top5_preds = np.argsort(prob_matrix, axis=-1)[:, -5:]
        hits = [int(y_arr[i] in top5_preds[i]) for i in range(len(y_arr))]
        top5 = float(np.mean(hits))

    labels_idx = list(range(len(class_names)))
    cm = confusion_matrix(y_arr, y_pred, labels=labels_idx)
    per_class: dict[str, float] = {}
    for idx, name in enumerate(class_names):
        denom = int(cm[idx].sum())
        per_class[name] = float(cm[idx, idx] / denom) if denom > 0 else 0.0

    return RecognitionEvalMetrics(
        num_samples=len(y_true),
        top1_accuracy=top1,
        top5_accuracy=top5,
        balanced_accuracy=bal_acc,
        macro_precision=float(prec),
        macro_recall=float(rec),
        macro_f1=float(f1),
        per_class_accuracy=per_class,
        confusion_matrix=cm.astype(int).tolist(),
        class_names=list(class_names),
    )


def _compute_ap_at_tiou(
    predictions: list[tuple[str, TemporalSegment]],
    ground_truths: dict[str, list[GroundTruthSegment]],
    class_name: str,
    tiou_thresh: float,
) -> float:
    """Compute VOC-style interpolated temporal AP for a single action class."""
    cls_preds = [(vid, seg) for vid, seg in predictions if seg.label == class_name]
    cls_preds.sort(key=lambda x: x[1].confidence, reverse=True)

    total_gt = sum(
        sum(1 for g in gts if g.label == class_name) for gts in ground_truths.values()
    )
    if total_gt == 0:
        return 0.0
    if not cls_preds:
        return 0.0

    matched: dict[str, set[int]] = {vid: set() for vid in ground_truths}
    tp = np.zeros(len(cls_preds), dtype=np.float64)
    fp = np.zeros(len(cls_preds), dtype=np.float64)

    for i, (vid, pred) in enumerate(cls_preds):
        gts = ground_truths.get(vid, [])
        best_iou = -1.0
        best_idx = -1
        for g_idx, gt in enumerate(gts):
            if gt.label != class_name or g_idx in matched[vid]:
                continue
            iou = temporal_iou((pred.start, pred.end), (gt.start, gt.end))
            if iou > best_iou:
                best_iou = iou
                best_idx = g_idx
        if best_iou >= tiou_thresh and best_idx >= 0:
            tp[i] = 1.0
            matched[vid].add(best_idx)
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / total_gt
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for idx in range(len(mpre) - 2, -1, -1):
        mpre[idx] = max(mpre[idx], mpre[idx + 1])
    changing = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changing + 1] - mrec[changing]) * mpre[changing + 1]))


def compute_localization_metrics(
    predictions_by_video: dict[str, list[TemporalSegment]],
    ground_truths_by_video: dict[str, list[GroundTruthSegment]],
    tiou_threshold: float = 0.5,
    tiou_grid: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> LocalizationEvalMetrics:
    """Evaluate predicted temporal segments against ground-truth boundaries."""
    total_gt = sum(len(v) for v in ground_truths_by_video.values())
    total_pred = sum(len(v) for v in predictions_by_video.values())
    if total_gt == 0:
        raise ValueError("Cannot evaluate temporal localization without ground-truth segments.")

    tp = 0
    matched_ious: list[float] = []
    start_errors: list[float] = []
    end_errors: list[float] = []

    flat_preds: list[tuple[str, TemporalSegment]] = []
    gt_classes: set[str] = set()

    for vid, gts in ground_truths_by_video.items():
        for g in gts:
            gt_classes.add(g.label)
        preds = sorted(predictions_by_video.get(vid, []), key=lambda s: s.confidence, reverse=True)
        for p in preds:
            flat_preds.append((vid, p))

        used_gt: set[int] = set()
        for pred in preds:
            best_iou = -1.0
            best_idx = -1
            for g_idx, gt in enumerate(gts):
                if g_idx in used_gt or gt.label != pred.label:
                    continue
                iou = temporal_iou((pred.start, pred.end), (gt.start, gt.end))
                if iou > best_iou:
                    best_iou = iou
                    best_idx = g_idx
            if best_iou >= tiou_threshold and best_idx >= 0:
                used_gt.add(best_idx)
                tp += 1
                matched_ious.append(best_iou)
                gt_seg = gts[best_idx]
                start_errors.append(abs(pred.start - gt_seg.start))
                end_errors.append(abs(pred.end - gt_seg.end))

    precision = float(tp / total_pred) if total_pred > 0 else 0.0
    recall = float(tp / total_gt) if total_gt > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fp_rate = float((total_pred - tp) / total_pred) if total_pred > 0 else 0.0
    missed_rate = float((total_gt - tp) / total_gt) if total_gt > 0 else 0.0

    map_by_tiou: dict[str, float] = {}
    for thr in tiou_grid:
        aps = [
            _compute_ap_at_tiou(flat_preds, ground_truths_by_video, cls_name, thr)
            for cls_name in sorted(gt_classes)
        ]
        map_by_tiou[f"mAP@{thr:.1f}"] = float(np.mean(aps)) if aps else 0.0

    return LocalizationEvalMetrics(
        num_videos=len(ground_truths_by_video),
        num_gt_segments=total_gt,
        num_pred_segments=total_pred,
        tiou_threshold=tiou_threshold,
        mean_matched_tiou=float(np.mean(matched_ious)) if matched_ious else 0.0,
        segment_precision=precision,
        segment_recall=recall,
        segment_f1=f1,
        boundary_start_mae_sec=float(np.mean(start_errors)) if start_errors else 0.0,
        boundary_end_mae_sec=float(np.mean(end_errors)) if end_errors else 0.0,
        false_positive_segment_rate=fp_rate,
        missed_action_rate=missed_rate,
        map_by_tiou=map_by_tiou,
        mean_ap=float(np.mean(list(map_by_tiou.values()))) if map_by_tiou else 0.0,
    )
