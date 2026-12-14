"""Command-line interface for MotionGraph."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import typer
from rich.console import Console
from rich.table import Table

from motiongraph.datasets.analysis import validate_and_analyze_dataset
from motiongraph.datasets.manifest import load_dataset
from motiongraph.datasets.splitting import split_records_group_disjoint
from motiongraph.evaluation.benchmark import (
    benchmark_architecture_suite,
    benchmark_model_inference,
    benchmark_streaming_localization,
)
from motiongraph.evaluation.metrics import (
    compute_localization_metrics,
    compute_recognition_metrics,
)
from motiongraph.export.reporting import (
    export_localization_csv,
    export_localization_json,
    export_localization_markdown,
)
from motiongraph.export.video_export import annotate_video, extract_segments
from motiongraph.export.visualize import plot_action_timeline_and_curves
from motiongraph.inference.recognizer import ActionRecognizer
from motiongraph.localization.localizer import TemporalLocalizer
from motiongraph.models.factory import load_model_checkpoint
from motiongraph.training.trainer import Trainer
from motiongraph.types import GroundTruthSegment, TemporalSegment, TrainingConfig
from motiongraph.video.reader import SUPPORTED_EXTENSIONS, VideoReader

app = typer.Typer(
    name="motiongraph",
    help="MotionGraph: Video Action Recognition & Temporal Action Localization CLI.",
    no_args_is_help=True,
)
console = Console()


@app.command("inspect")
def inspect_cmd(
    source: Path = typer.Argument(..., help="Video file or dataset folder/manifest to inspect."),
    json_out: Path | None = typer.Option(None, "--json", help="Save inspection output as JSON."),
) -> None:
    """Inspect a video file or validate/analyze a video dataset."""
    if source.is_file() and source.suffix.lower() in SUPPORTED_EXTENSIONS:
        reader = VideoReader()
        meta = reader.inspect(source)
        table = Table(title=f"Video Metadata: {source.name}")
        table.add_column("Field")
        table.add_column("Value")
        for k, v in meta.to_dict().items():
            table.add_row(str(k), str(v))
        console.print(table)
        if json_out:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps(meta.to_dict(), indent=2), encoding="utf-8")
        return

    records = load_dataset(source)
    report = validate_and_analyze_dataset(records, inspect_videos=True)
    table = Table(title=f"Dataset Inspection: {source}")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Total Videos", str(report.num_videos))
    table.add_row("Valid Videos", str(report.num_valid))
    table.add_row("Corrupted / Missing", f"{report.num_corrupted} / {report.num_missing}")
    table.add_row("Unique Source Groups", str(report.unique_groups))
    table.add_row("Total Duration (s)", f"{report.total_duration_sec:.2f}")
    table.add_row("Classes", json.dumps(report.class_distribution))
    console.print(table)
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")


@app.command("train")
def train_cmd(
    dataset: Path = typer.Argument(..., help="Dataset directory, JSON manifest, or CSV manifest."),
    arch: str = typer.Option("cnn_lstm", help="Model arch: cnn_lstm, cnn_3d, temporal_transformer, frame_only."),
    out_dir: Path = typer.Option(Path("outputs/train"), help="Directory for checkpoints and logs."),
    epochs: int = typer.Option(12, help="Number of training epochs."),
    batch_size: int = typer.Option(8, help="Batch size."),
    clip_length: int = typer.Option(16, help="Frames per clip."),
    image_size: int = typer.Option(112, help="Spatial frame size (H=W)."),
    hidden_dim: int = typer.Option(128, help="Model hidden dimension."),
    lr: float = typer.Option(1e-3, help="Learning rate."),
    sampling_mode: str = typer.Option("uniform", help="Sampling mode: uniform or adaptive_motion."),
    device: str = typer.Option("auto", help="Device: auto, cpu, or cuda."),
    seed: int = typer.Option(42, help="Random seed."),
    resume: Path | None = typer.Option(None, help="Optional safetensors checkpoint to resume from."),
) -> None:
    """Train an action recognition architecture with source-video-disjoint splits."""
    records = load_dataset(dataset)
    train_r, val_r, test_r = split_records_group_disjoint(records, seed=seed)
    console.print(
        f"Split (source-disjoint): train={len(train_r)}, val={len(val_r)}, test={len(test_r)}"
    )
    cfg = TrainingConfig(
        arch=arch,
        epochs=epochs,
        batch_size=batch_size,
        clip_length=clip_length,
        image_size=image_size,
        hidden_dim=hidden_dim,
        lr=lr,
        sampling_mode=sampling_mode,
        device=device,
        seed=seed,
    )
    trainer = Trainer(cfg)
    result = trainer.fit(train_r, val_r, output_dir=out_dir, resume_from=resume)
    console.print(
        f"[green]Training complete[/green]: arch={result.arch}, best_val_acc={result.best_val_acc:.3f}, "
        f"checkpoint={result.checkpoint_path}"
    )


@app.command("recognize")
def recognize_cmd(
    video: Path = typer.Argument(..., help="Video file to classify."),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", "-c", help="Path to .safetensors checkpoint."),
    pretrained: str | None = typer.Option(None, "--pretrained", help="Optional pretrained torchvision backbone (r3d_18, mc3_18, r2plus1d_18)."),
    device: str = typer.Option("auto", help="Device: auto, cpu, cuda."),
    json_out: Path | None = typer.Option(None, "--json", help="Optional JSON output path."),
) -> None:
    """Recognize the primary action in a video clip."""
    if checkpoint is not None:
        recognizer = ActionRecognizer.from_checkpoint(checkpoint, device=device)
    elif pretrained is not None:
        recognizer = ActionRecognizer.from_pretrained(backbone=pretrained, device=device)
    else:
        raise typer.BadParameter("Provide either --checkpoint or --pretrained.")

    pred = recognizer.predict(video)
    console.print(
        f"[bold]{pred.label}[/bold] (uncalibrated score={pred.confidence:.4f}, model={pred.model_id}, "
        f"pretrained={pred.is_pretrained})"
    )
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(pred.to_dict(), indent=2), encoding="utf-8")


@app.command("localize")
def localize_cmd(
    video: Path = typer.Argument(..., help="Video file to localize temporal actions in."),
    checkpoint: Path = typer.Option(..., "--checkpoint", "-c", help="Trained .safetensors checkpoint."),
    clip_duration: float = typer.Option(2.0, help="Sliding window duration in seconds."),
    overlap: float = typer.Option(0.5, help="Window overlap ratio in [0, 1)."),
    threshold: float = typer.Option(0.45, help="Minimum confidence score threshold."),
    min_duration: float = typer.Option(0.5, help="Minimum segment duration in seconds."),
    device: str = typer.Option("auto", help="Device: auto, cpu, cuda."),
    json_out: Path | None = typer.Option(None, "--json", help="Save JSON report."),
    csv_out: Path | None = typer.Option(None, "--csv", help="Save CSV report."),
    md_out: Path | None = typer.Option(None, "--markdown", help="Save Markdown report."),
    plot_out: Path | None = typer.Option(None, "--plot", help="Save PNG probability & timeline chart."),
) -> None:
    """Detect start and end timestamps of actions in a video."""
    recognizer = ActionRecognizer.from_checkpoint(checkpoint, device=device)
    localizer = TemporalLocalizer(
        recognizer=recognizer,
        clip_duration=clip_duration,
        overlap=overlap,
        confidence_threshold=threshold,
        min_duration=min_duration,
    )
    result = localizer.localize(video)
    table = Table(title=f"Temporal Action Localization: {video.name}")
    table.add_column("#")
    table.add_column("Label")
    table.add_column("Start (s)")
    table.add_column("End (s)")
    table.add_column("Duration (s)")
    table.add_column("Score (uncal.)")
    for idx, seg in enumerate(result.segments, 1):
        table.add_row(
            str(idx), seg.label, f"{seg.start:.2f}", f"{seg.end:.2f}", f"{seg.duration:.2f}", f"{seg.confidence:.3f}"
        )
    console.print(table)

    if json_out:
        export_localization_json(result, json_out)
    if csv_out:
        export_localization_csv(result, csv_out)
    if md_out:
        export_localization_markdown(result, md_out)
    if plot_out:
        plot_action_timeline_and_curves(result, plot_out)


@app.command("evaluate")
def evaluate_cmd(
    dataset: Path = typer.Argument(..., help="Dataset directory or manifest with ground-truth labels/segments."),
    checkpoint: Path = typer.Option(..., "--checkpoint", "-c", help="Trained .safetensors checkpoint."),
    split: str = typer.Option("test", help="Split to evaluate (train, val, test, or all)."),
    mode: str = typer.Option("auto", help="Evaluation mode: recognition, localization, or auto."),
    clip_duration: float = typer.Option(2.0, help="Window duration for localization evaluation."),
    overlap: float = typer.Option(0.5, help="Overlap for localization evaluation."),
    device: str = typer.Option("auto", help="Device: auto, cpu, cuda."),
    json_out: Path | None = typer.Option(None, "--json", help="Save evaluation JSON report."),
) -> None:
    """Evaluate a trained model on held-out ground-truth videos."""
    records = load_dataset(dataset)
    if split != "all":
        train_r, val_r, test_r = split_records_group_disjoint(records)
        records = {"train": train_r, "val": val_r, "test": test_r}.get(split, test_r)

    recognizer = ActionRecognizer.from_checkpoint(checkpoint, device=device)
    has_segments = any(len(r.segments) > 0 for r in records)
    resolved_mode = ("localization" if has_segments else "recognition") if mode == "auto" else mode

    if resolved_mode == "localization":
        localizer = TemporalLocalizer(
            recognizer=recognizer, clip_duration=clip_duration, overlap=overlap
        )
        preds_by_vid: dict[str, list[TemporalSegment]] = {}
        gts_by_vid: dict[str, list[GroundTruthSegment]] = {}
        for r in records:
            if not r.segments:
                continue
            res = localizer.localize(r.video_path)
            preds_by_vid[r.video_path] = res.segments
            gts_by_vid[r.video_path] = r.segments
        loc_metrics = compute_localization_metrics(preds_by_vid, gts_by_vid)
        console.print_json(data=loc_metrics.to_dict())
        if json_out:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps(loc_metrics.to_dict(), indent=2), encoding="utf-8")
    else:
        class_to_idx = {name: i for i, name in enumerate(recognizer.model.class_names)}
        eval_recs = [r for r in records if r.label in class_to_idx]
        preds = recognizer.predict_batch([r.video_path for r in eval_recs])
        prob_mat = np.asarray(
            [[p.probabilities[c] for c in recognizer.model.class_names] for p in preds],
            dtype=np.float32,
        )
        y_true = [class_to_idx[str(r.label)] for r in eval_recs]
        rec_metrics = compute_recognition_metrics(y_true, prob_mat, recognizer.model.class_names)
        console.print_json(data=rec_metrics.to_dict())
        if json_out:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps(rec_metrics.to_dict(), indent=2), encoding="utf-8")


@app.command("extract")
def extract_cmd(
    video: Path = typer.Argument(..., help="Input video path."),
    checkpoint: Path = typer.Option(..., "--checkpoint", "-c", help="Trained checkpoint."),
    out_dir: Path = typer.Option(Path("outputs/segments"), help="Directory for extracted MP4 clips."),
    clip_duration: float = typer.Option(2.0),
    overlap: float = typer.Option(0.5),
    threshold: float = typer.Option(0.45),
    device: str = typer.Option("auto"),
) -> None:
    """Extract localized temporal action segments into standalone MP4 clips."""
    recognizer = ActionRecognizer.from_checkpoint(checkpoint, device=device)
    localizer = TemporalLocalizer(
        recognizer=recognizer,
        clip_duration=clip_duration,
        overlap=overlap,
        confidence_threshold=threshold,
    )
    result = localizer.localize(video)
    paths = extract_segments(video, result, out_dir)
    console.print(f"Extracted {len(paths)} segment clip(s) to {out_dir}")


@app.command("annotate")
def annotate_cmd(
    video: Path = typer.Argument(..., help="Input video path."),
    checkpoint: Path = typer.Option(..., "--checkpoint", "-c", help="Trained checkpoint."),
    out_video: Path = typer.Option(Path("outputs/annotated.mp4"), "--out", "-o", help="Output MP4 path."),
    clip_duration: float = typer.Option(2.0),
    overlap: float = typer.Option(0.5),
    threshold: float = typer.Option(0.45),
    device: str = typer.Option("auto"),
) -> None:
    """Render an annotated MP4 video displaying predicted action labels and timestamps."""
    recognizer = ActionRecognizer.from_checkpoint(checkpoint, device=device)
    localizer = TemporalLocalizer(
        recognizer=recognizer,
        clip_duration=clip_duration,
        overlap=overlap,
        confidence_threshold=threshold,
    )
    result = localizer.localize(video)
    written = annotate_video(video, result, out_video)
    console.print(f"Annotated video written to {written} ({len(result.segments)} segment(s))")


@app.command("batch")
def batch_cmd(
    input_dir: Path = typer.Argument(..., help="Directory of video files."),
    checkpoint: Path = typer.Option(..., "--checkpoint", "-c", help="Trained checkpoint."),
    json_out: Path = typer.Option(Path("outputs/batch_predictions.json"), "--json", help="Output JSON."),
    batch_size: int = typer.Option(8, help="Inference batch size."),
    device: str = typer.Option("auto"),
) -> None:
    """Run batch action recognition across all supported videos in a directory."""
    videos = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not videos:
        raise typer.BadParameter(f"No video files found in {input_dir}")
    recognizer = ActionRecognizer.from_checkpoint(checkpoint, device=device)
    preds = recognizer.predict_batch(videos, batch_size=batch_size)
    rows = [{"video_path": str(v), **p.to_dict()} for v, p in zip(videos, preds, strict=True)]
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    console.print(f"Processed {len(rows)} videos -> {json_out}")


@app.command("benchmark")
def benchmark_cmd(
    checkpoint: Path | None = typer.Option(None, "--checkpoint", "-c", help="Optional checkpoint to benchmark."),
    video: Path | None = typer.Option(None, "--video", help="Optional video for streaming localization benchmark."),
    num_classes: int = typer.Option(10, help="Class count if benchmarking default suite."),
    clip_length: int = typer.Option(16),
    image_size: int = typer.Option(112),
    json_out: Path | None = typer.Option(None, "--json", help="Save benchmark results to JSON."),
) -> None:
    """Benchmark CPU and CUDA inference latency, throughput, RAM, and VRAM."""
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    results = []
    if checkpoint is not None:
        for dev in devices:
            model, _ = load_model_checkpoint(checkpoint, device=dev)
            rep = benchmark_model_inference(model, device=dev, checkpoint_path=checkpoint)
            if video is not None:
                rec = ActionRecognizer(model=model, device=dev, model_id=model.arch_name)
                s_stats = benchmark_streaming_localization(rec, video)
                rep.streaming_video_sec = s_stats["video_duration_sec"]
                rep.streaming_elapsed_sec = s_stats["elapsed_sec"]
                rep.streaming_realtime_factor = s_stats["realtime_factor"]
            results.append(rep)
    else:
        results = benchmark_architecture_suite(
            num_classes=num_classes,
            clip_length=clip_length,
            image_size=image_size,
            devices=tuple(devices),
        )

    table = Table(title="MotionGraph CPU / CUDA Benchmark")
    table.add_column("Arch")
    table.add_column("Device")
    table.add_column("Params")
    table.add_column("Median (ms)")
    table.add_column("p95 (ms)")
    table.add_column("Clips/s")
    table.add_column("Approx FPS")
    table.add_column("Peak VRAM (MB)")
    for r in results:
        table.add_row(
            r.arch,
            r.device,
            f"{r.parameter_count:,}",
            f"{r.median_latency_ms:.2f}",
            f"{r.p95_latency_ms:.2f}",
            f"{r.clips_per_sec:.1f}",
            f"{r.approx_video_fps:.1f}",
            f"{r.peak_vram_mb:.1f}",
        )
    console.print(table)
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps([r.to_dict() for r in results], indent=2), encoding="utf-8")


@app.command("compare")
def compare_cmd(
    reports: list[Path] = typer.Argument(..., help="Evaluation/training/benchmark JSON files to compare."),
) -> None:
    """Compare multiple saved JSON evaluation or training summary files side by side."""
    table = Table(title="MotionGraph Model Comparison")
    table.add_column("File")
    table.add_column("Arch / Key")
    table.add_column("Top-1 / Val Acc")
    table.add_column("Macro F1")
    table.add_column("Params")
    for p in reports:
        data = json.loads(p.read_text(encoding="utf-8"))
        arch = data.get("arch") or data.get("model_id") or p.stem
        acc = data.get("top1_accuracy", data.get("best_val_acc", "-"))
        f1 = data.get("macro_f1", "-")
        params = data.get("parameter_count", "-")
        acc_str = f"{acc:.4f}" if isinstance(acc, (int, float)) else str(acc)
        f1_str = f"{f1:.4f}" if isinstance(f1, (int, float)) else str(f1)
        table.add_row(p.name, str(arch), acc_str, f1_str, str(params))
    console.print(table)


if __name__ == "__main__":
    app()
