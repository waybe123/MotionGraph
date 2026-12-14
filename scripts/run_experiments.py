"""Reproducible experiment suite covering all 10 mandatory MotionGraph benchmarks."""

from __future__ import annotations

import json
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch

from motiongraph.datasets import (
    SyntheticActionGenerator,
    assert_no_source_leakage,
    load_folder_dataset,
    split_records_group_disjoint,
    validate_and_analyze_dataset,
)
from motiongraph.datasets.dataset import _render_synthetic_segment
from motiongraph.evaluation import (
    benchmark_model_inference,
    benchmark_streaming_localization,
    compute_localization_metrics,
    compute_recognition_metrics,
)
from motiongraph.export import (
    annotate_video,
    export_localization_csv,
    export_localization_json,
    export_localization_markdown,
    plot_action_timeline_and_curves,
    plot_confusion_matrix,
    plot_temporal_feature_curve,
    plot_training_histories,
)
from motiongraph.features import extract_heuristic_motion_bundle
from motiongraph.inference import ActionRecognizer
from motiongraph.localization import TemporalLocalizer
from motiongraph.models import load_model_checkpoint
from motiongraph.training import Trainer
from motiongraph.types import GroundTruthSegment, TemporalSegment, TrainingConfig, VideoRecord
from motiongraph.video import VideoReader, write_synthetic_video

UCF101_SUBSET_URL = (
    "https://huggingface.co/datasets/sayakpaul/ucf101-subset/resolve/main/UCF101_subset.tar.gz"
)

# Explicit semantic mapping from UCF101-subset class names to Kinetics-400 categories (when present)
UCF_TO_KINETICS_CANDIDATES: dict[str, tuple[str, ...]] = {
    "ApplyEyeMakeup": ("applying cream",),
    "ApplyLipstick": ("applying cream",),
    "Archery": ("archery",),
    "BabyCrawling": ("crawling baby",),
    "BalanceBeam": ("gymnastics tumbling",),
    "BandMarching": ("marching",),
    "BaseballPitch": ("throwing ball", "catching or throwing baseball"),
    "Basketball": ("playing basketball", "shooting basketball", "dunking basketball"),
    "BasketballDunk": ("dunking basketball", "playing basketball"),
    "BenchPress": ("bench pressing",),
    "Biking": ("riding a bike", "mountain biking"),
    "Billiards": ("playing pool",),
    "BlowDryHair": ("blowdrying hair",),
    "BlowingCandles": ("blowing out candles",),
    "BodyWeightSquats": ("squat",),
    "Bowling": ("bowling",),
    "BoxingPunchingBag": ("punching bag", "boxing"),
    "BoxingSpeedBag": ("punching bag", "boxing"),
    "BreastStroke": ("swimming breast stroke",),
    "BrushingTeeth": ("brushing teeth",),
}


def download_ucf101_subset(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    extracted = data_dir / "UCF101_subset"
    if extracted.exists() and any(extracted.rglob("*.avi")):
        return extracted

    archive = data_dir / "UCF101_subset.tar.gz"
    if not archive.exists():
        print(f"Downloading {UCF101_SUBSET_URL} -> {archive}")
        urllib.request.urlretrieve(UCF101_SUBSET_URL, archive)

    with tarfile.open(archive, "r:*") as tar:
        safe_members = []
        base = data_dir.resolve()
        for member in tar.getmembers():
            target = (data_dir / member.name).resolve()
            if not str(target).startswith(str(base)):
                raise RuntimeError(f"Unsafe tar path detected: {member.name}")
            safe_members.append(member)
        tar.extractall(data_dir, members=safe_members)

    if extracted.exists():
        return extracted
    # Fallback if archive extracted directly into data_dir
    return data_dir


def eval_recognition(
    checkpoint_path: str | Path,
    records: list[VideoRecord],
    device: str = "auto",
) -> dict[str, Any]:
    rec = ActionRecognizer.from_checkpoint(checkpoint_path, device=device)
    class_names = rec.model.class_names
    c2i = {c: i for i, c in enumerate(class_names)}
    valid = [r for r in records if r.label in c2i]
    preds = rec.predict_batch([r.video_path for r in valid], batch_size=8)
    probs = np.asarray(
        [[p.probabilities[c] for c in class_names] for p in preds], dtype=np.float32
    )
    y_true = [c2i[str(r.label)] for r in valid]
    metrics = compute_recognition_metrics(y_true, probs, class_names)
    return metrics.to_dict()


def run_all_experiments(work_dir: Path, reports_dir: Path, assets_dir: Path) -> dict[str, Any]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = work_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "hardware": {
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }
    }

    # ------------------------------------------------------------------
    # 1. REAL-WORLD DATASET: UCF101-subset (source/group-disjoint splits)
    # ------------------------------------------------------------------
    ucf_root = download_ucf101_subset(work_dir / "data")
    all_ucf = load_folder_dataset(ucf_root)
    # Re-split using group IDs (`<Class>_g<Group>`) ignoring pre-folder train/val/test if needed,
    # or check if pre-folder splits have group overlap and enforce strict group-disjoint split!
    for r in all_ucf:
        r.split = None
    train_ucf, val_ucf, test_ucf = split_records_group_disjoint(
        all_ucf, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
    )
    assert_no_source_leakage(train_ucf, val_ucf, test_ucf)
    ds_report = validate_and_analyze_dataset(all_ucf, inspect_videos=True)
    summary["real_dataset"] = {
        "name": "sayakpaul/ucf101-subset",
        "license": "Apache-2.0 wrapper / UCF101 academic non-commercial research subset",
        "total_videos": ds_report.num_videos,
        "valid_videos": ds_report.num_valid,
        "corrupted_videos": ds_report.num_corrupted,
        "unique_source_groups": ds_report.unique_groups,
        "splits": {"train": len(train_ucf), "val": len(val_ucf), "test": len(test_ucf)},
        "class_distribution": ds_report.class_distribution,
    }

    # Train 4 architectures under identical data split and training budget
    architectures = ["frame_only", "cnn_lstm", "cnn_3d", "temporal_transformer"]
    real_models: dict[str, Any] = {}
    histories: dict[str, list[dict[str, float]]] = {}

    for arch in architectures:
        print(f"\n=== Training {arch} on UCF101-subset ===")
        cfg = TrainingConfig(
            arch=arch,
            epochs=10,
            batch_size=8,
            clip_length=12,
            image_size=112,
            hidden_dim=128,
            num_layers=2,
            num_heads=4,
            lr=8e-4,
            dropout=0.25,
            early_stopping_patience=5,
            seed=42,
            device="auto",
        )
        tr = Trainer(cfg).fit(train_ucf, val_ucf, output_dir=ckpt_dir / f"real_{arch}")
        eval_res = eval_recognition(tr.checkpoint_path, test_ucf, device="auto")
        histories[arch] = tr.history
        real_models[arch] = {
            "checkpoint": tr.checkpoint_path,
            "best_epoch": tr.best_epoch,
            "best_val_acc": tr.best_val_acc,
            "training_time_sec": tr.training_time_sec,
            "parameter_count": tr.parameter_count,
            "peak_ram_mb": tr.peak_ram_mb,
            "peak_vram_mb": tr.peak_vram_mb,
            "test_metrics": eval_res,
        }

    summary["real_model_comparison"] = real_models
    plot_training_histories(
        histories,
        reports_dir / "real_ucf101_training_curves.png",
        title="UCF101-Subset Training & Validation Curves (Source-Group-Disjoint)",
    )
    # Confusion matrix for best temporal model (pick highest test top1 among temporal models)
    best_temporal_arch = max(
        ["cnn_lstm", "cnn_3d", "temporal_transformer"],
        key=lambda a: real_models[a]["test_metrics"]["top1_accuracy"],
    )
    best_cm = real_models[best_temporal_arch]["test_metrics"]["confusion_matrix"]
    best_classes = real_models[best_temporal_arch]["test_metrics"]["class_names"]
    plot_confusion_matrix(
        best_cm,
        best_classes,
        reports_dir / "real_ucf101_confusion_matrix.png",
        title=f"UCF101-Subset Confusion Matrix ({best_temporal_arch})",
    )

    # ------------------------------------------------------------------
    # 2. ABLATIONS: Sampling Mode & Clip Length on real UCF101-subset
    # ------------------------------------------------------------------
    ablation_results: dict[str, Any] = {}
    for tag, samp_mode, clip_len in [
        ("uniform_8f", "uniform", 8),
        ("uniform_16f", "uniform", 16),
        ("adaptive_12f", "adaptive_motion", 12),
    ]:
        print(f"\n=== Ablation {tag} (cnn_3d) ===")
        cfg = TrainingConfig(
            arch="cnn_3d",
            epochs=8,
            batch_size=8,
            clip_length=clip_len,
            image_size=112,
            hidden_dim=128,
            lr=8e-4,
            sampling_mode=samp_mode,
            early_stopping_patience=4,
            seed=42,
            device="auto",
        )
        tr = Trainer(cfg).fit(train_ucf, val_ucf, output_dir=ckpt_dir / f"abl_{tag}")
        ev = eval_recognition(tr.checkpoint_path, test_ucf, device="auto")
        ablation_results[tag] = {
            "sampling_mode": samp_mode,
            "clip_length": clip_len,
            "best_val_acc": tr.best_val_acc,
            "test_top1": ev["top1_accuracy"],
            "test_macro_f1": ev["macro_f1"],
            "training_time_sec": tr.training_time_sec,
        }
    summary["real_ablations"] = ablation_results

    # ------------------------------------------------------------------
    # 3. PRETRAINED VIDEO MODEL (Kinetics-400 R3D-18, kept separate!)
    # ------------------------------------------------------------------
    print("\n=== Evaluating Pretrained Kinetics-400 R3D-18 (separate zero-shot subset) ===")
    try:
        pre_rec = ActionRecognizer.from_pretrained("r3d_18", device="auto", clip_length=16, image_size=112)
        k_names = pre_rec.model.class_names
        k_lower = {name.lower(): idx for idx, name in enumerate(k_names)}

        matched_records: list[tuple[VideoRecord, str]] = []
        for r in test_ucf:
            cands = UCF_TO_KINETICS_CANDIDATES.get(str(r.label), ())
            matched_k = next((c for c in cands if c.lower() in k_lower), None)
            if matched_k is not None:
                matched_records.append((r, matched_k.lower()))

        if matched_records:
            preds = pre_rec.predict_batch([r.video_path for r, _ in matched_records], batch_size=4)
            top1_hits = 0
            top5_hits = 0
            for pred, (rec, _expected_k) in zip(preds, matched_records, strict=True):
                cands_lower = {c.lower() for c in UCF_TO_KINETICS_CANDIDATES.get(str(rec.label), ())}
                sorted_labels = [
                    lbl.lower()
                    for lbl, _ in sorted(pred.probabilities.items(), key=lambda x: x[1], reverse=True)
                ]
                if sorted_labels[0] in cands_lower:
                    top1_hits += 1
                if any(lbl in cands_lower for lbl in sorted_labels[:5]):
                    top5_hits += 1
            summary["pretrained_kinetics_separate"] = {
                "model": "torchvision.models.video.r3d_18 (Kinetics-400)",
                "is_pretrained": True,
                "evaluated_ucf_classes": sorted({str(r.label) for r, _ in matched_records}),
                "num_test_videos": len(matched_records),
                "zero_shot_top1_on_mapped_classes": top1_hits / len(matched_records),
                "zero_shot_top5_on_mapped_classes": top5_hits / len(matched_records),
                "note": "Evaluated strictly on held-out UCF101-subset videos whose classes map to Kinetics-400 labels; kept separate from scratch-trained models.",
            }
        else:
            summary["pretrained_kinetics_separate"] = {"note": "No overlapping Kinetics-400 classes matched."}
    except Exception as exc:
        summary["pretrained_kinetics_separate"] = {"error": str(exc)}

    # ------------------------------------------------------------------
    # 4. SYNTHETIC CONTROLLED TEMPORAL LOCALIZATION & ORDER SENSITIVITY
    # ------------------------------------------------------------------
    print("\n=== Synthetic Motion Classification & Temporal Localization ===")
    synth_dir = work_dir / "synth_data"
    gen = SyntheticActionGenerator(width=96, height=96, fps=15.0, seed=101)
    synth_classes = ("slide_right", "slide_left", "oscillate_vertical", "expand_pulse", "background")
    synth_cls = gen.generate_classification_dataset(
        synth_dir / "cls",
        videos_per_class=12,
        clip_seconds=2.0,
        classes=synth_classes,
    )
    tr_s, va_s, te_s = split_records_group_disjoint(synth_cls, seed=101)

    synth_results: dict[str, Any] = {}
    for arch in ("frame_only", "cnn_lstm", "cnn_3d"):
        cfg = TrainingConfig(
            arch=arch,
            epochs=10,
            batch_size=8,
            clip_length=12,
            image_size=96,
            hidden_dim=64,
            lr=1e-3,
            seed=101,
            device="auto",
        )
        tr = Trainer(cfg).fit(tr_s, va_s, output_dir=ckpt_dir / f"synth_{arch}")
        ev = eval_recognition(tr.checkpoint_path, te_s, device="auto")
        synth_results[arch] = {
            "checkpoint": tr.checkpoint_path,
            "test_top1": ev["top1_accuracy"],
            "test_macro_f1": ev["macro_f1"],
            "per_class_accuracy": ev["per_class_accuracy"],
        }

    # Temporal localization on multi-action synthetic timelines
    loc_records, loc_manifest = gen.generate_temporal_localization_dataset(
        synth_dir / "loc",
        num_videos=6,
        classes=("slide_right", "slide_left", "oscillate_vertical", "expand_pulse"),
    )
    best_synth_arch = max(["cnn_lstm", "cnn_3d"], key=lambda a: synth_results[a]["test_top1"])
    loc_rec = ActionRecognizer.from_checkpoint(synth_results[best_synth_arch]["checkpoint"], device="auto")
    localizer = TemporalLocalizer(
        recognizer=loc_rec,
        clip_duration=1.5,
        overlap=0.6,
        confidence_threshold=0.38,
        min_duration=0.6,
        merge_gap=0.45,
        smoothing_window=3,
    )

    preds_by_vid: dict[str, list[TemporalSegment]] = {}
    gts_by_vid: dict[str, list[GroundTruthSegment]] = {}
    demo_result = None
    for idx, r in enumerate(loc_records):
        res = localizer.localize(r.video_path)
        preds_by_vid[r.video_path] = res.segments
        gts_by_vid[r.video_path] = r.segments
        if idx == 0:
            demo_result = res

    loc_metrics = compute_localization_metrics(preds_by_vid, gts_by_vid, tiou_threshold=0.5)
    summary["synthetic_experiments"] = {
        "disclosure": "Synthetic videos evaluate temporal ordering and exact start/end boundary localization; they are NOT evidence of real-world human action recognition.",
        "classification": synth_results,
        "localization_model": best_synth_arch,
        "localization_metrics": loc_metrics.to_dict(),
        "manifest": str(loc_manifest),
    }

    # Export demonstration artifacts (reports + PNGs + annotated demo MP4 + small checkpoint)
    if demo_result is not None:
        demo_vid = Path(demo_result.video_path)
        export_localization_json(demo_result, reports_dir / "synthetic_demo_localization.json")
        export_localization_csv(demo_result, reports_dir / "synthetic_demo_localization.csv")
        export_localization_markdown(demo_result, reports_dir / "synthetic_demo_localization.md")
        plot_action_timeline_and_curves(demo_result, reports_dir / "synthetic_demo_timeline.png")
        annotate_video(demo_vid, demo_result, assets_dir / "demo_localized_annotated.mp4")

        # Heuristic motion profile PNG on demo video
        reader = VideoReader()
        batch = reader.read_range(demo_vid, max_frames=250)
        m_bundle = extract_heuristic_motion_bundle(batch.frames, batch.timestamps, include_optical_flow=True)
        plot_temporal_feature_curve(
            m_bundle,
            reports_dir / "synthetic_demo_motion_profile.png",
            title="Heuristic Frame-Diff & Optical Flow Magnitude (Synthetic Multi-Action Timeline)",
        )

    # ------------------------------------------------------------------
    # 5. CPU & CUDA BENCHMARKS + STREAMING LONG-VIDEO BENCHMARK
    # ------------------------------------------------------------------
    print("\n=== Running CPU & CUDA Inference & Streaming Benchmarks ===")
    bench_rows = []
    for arch in architectures:
        ckpt = real_models[arch]["checkpoint"]
        for dev in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            mdl, _ = load_model_checkpoint(ckpt, device=dev)
            b = benchmark_model_inference(mdl, device=dev, batch_size=1, checkpoint_path=ckpt)
            bench_rows.append(b.to_dict())

    # Longer ~33.5s streaming benchmark video (8 action segments + 9 background segments)
    long_chunks = [_render_synthetic_segment("background", 22, 96, 96, np.random.default_rng(77))]
    for idx_l, act in enumerate(
        ("slide_right", "slide_left", "oscillate_vertical", "expand_pulse", "slide_right", "slide_left", "oscillate_vertical", "expand_pulse")
    ):
        long_chunks.append(_render_synthetic_segment(act, 38, 96, 96, np.random.default_rng(100 + idx_l)))
        long_chunks.append(_render_synthetic_segment("background", 22, 96, 96, np.random.default_rng(200 + idx_l)))
    long_vid = write_synthetic_video(synth_dir / "long" / "long_stream_33s.mp4", np.concatenate(long_chunks, axis=0), fps=15.0)
    stream_bench: dict[str, Any] = {}
    for dev in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        s_rec = ActionRecognizer.from_checkpoint(real_models[best_temporal_arch]["checkpoint"], device=dev)
        stream_bench[dev] = benchmark_streaming_localization(
            s_rec, long_vid, clip_duration=2.0, overlap=0.5
        )

    summary["benchmarks"] = {
        "clip_inference": bench_rows,
        "streaming_long_video": stream_bench,
    }

    summary_path = reports_dir / "experiment_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved complete experiment summary to {summary_path}")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    run_all_experiments(
        work_dir=root / "tmp_experiments",
        reports_dir=root / "reports",
        assets_dir=root / "examples" / "assets",
    )
