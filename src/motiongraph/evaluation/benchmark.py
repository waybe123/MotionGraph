"""CPU and CUDA inference, streaming, and resource benchmarking."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from motiongraph.inference.recognizer import ActionRecognizer
from motiongraph.localization.localizer import TemporalLocalizer
from motiongraph.models.base import BaseActionModel
from motiongraph.models.factory import build_model
from motiongraph.video.reader import VideoReader


@dataclass(slots=True)
class BenchmarkReport:
    """Measured latency, throughput, parameter count, RAM, and VRAM metrics."""

    arch: str
    device: str
    clip_length: int
    image_size: int
    batch_size: int
    parameter_count: int
    estimated_size_mb: float
    mean_latency_ms: float
    median_latency_ms: float
    p95_latency_ms: float
    clips_per_sec: float
    approx_video_fps: float
    peak_ram_mb: float
    peak_vram_mb: float
    streaming_video_sec: float | None = None
    streaming_elapsed_sec: float | None = None
    streaming_realtime_factor: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def benchmark_model_inference(
    model: BaseActionModel,
    device: str = "cpu",
    batch_size: int = 1,
    warmup_iters: int = 5,
    measure_iters: int = 30,
    checkpoint_path: str | Path | None = None,
) -> BenchmarkReport:
    """Measure clip inference latency, throughput, RAM, and VRAM on CPU or CUDA."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for benchmark but torch.cuda.is_available() is False.")
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()

    x = torch.randn(
        batch_size, 3, model.clip_length, model.image_size, model.image_size, device=dev
    )
    proc = psutil.Process()
    peak_ram = proc.memory_info().rss / (1024**2)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)

    with torch.inference_mode():
        for _ in range(warmup_iters):
            _ = model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        latencies_ms: list[float] = []
        for _ in range(measure_iters):
            t0 = time.perf_counter()
            _ = model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            peak_ram = max(peak_ram, proc.memory_info().rss / (1024**2))

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    median_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))
    clips_per_sec = float((batch_size * 1000.0) / max(mean_ms, 1e-6))
    approx_fps = float(clips_per_sec * model.clip_length)

    if checkpoint_path and Path(checkpoint_path).exists():
        size_mb = Path(checkpoint_path).stat().st_size / (1024**2)
    else:
        size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**2)

    peak_vram = (
        torch.cuda.max_memory_allocated(dev) / (1024**2) if dev.type == "cuda" else 0.0
    )

    return BenchmarkReport(
        arch=model.arch_name,
        device=str(dev),
        clip_length=model.clip_length,
        image_size=model.image_size,
        batch_size=batch_size,
        parameter_count=model.parameter_count(),
        estimated_size_mb=float(size_mb),
        mean_latency_ms=mean_ms,
        median_latency_ms=median_ms,
        p95_latency_ms=p95_ms,
        clips_per_sec=clips_per_sec,
        approx_video_fps=approx_fps,
        peak_ram_mb=float(peak_ram),
        peak_vram_mb=float(peak_vram),
    )


def benchmark_streaming_localization(
    recognizer: ActionRecognizer,
    video_path: str | Path,
    clip_duration: float = 2.0,
    overlap: float = 0.5,
) -> dict[str, float]:
    """Benchmark end-to-end streaming decode + localization on a video."""
    reader = VideoReader()
    meta = reader.inspect(video_path)
    localizer = TemporalLocalizer(
        recognizer=recognizer,
        clip_duration=clip_duration,
        overlap=overlap,
    )
    proc = psutil.Process()
    if recognizer.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(recognizer.device)

    t0 = time.perf_counter()
    res = localizer.localize(video_path)
    if recognizer.device.type == "cuda":
        torch.cuda.synchronize(recognizer.device)
    elapsed = time.perf_counter() - t0

    peak_ram = proc.memory_info().rss / (1024**2)
    peak_vram = (
        torch.cuda.max_memory_allocated(recognizer.device) / (1024**2)
        if recognizer.device.type == "cuda"
        else 0.0
    )
    return {
        "video_duration_sec": float(meta.duration),
        "frame_count": float(meta.frame_count),
        "elapsed_sec": float(elapsed),
        "processing_fps": float(meta.frame_count / max(elapsed, 1e-6)),
        "windows_evaluated": float(len(res.window_scores)),
        "realtime_factor": float(meta.duration / max(elapsed, 1e-6)),
        "peak_ram_mb": float(peak_ram),
        "peak_vram_mb": float(peak_vram),
    }


def benchmark_architecture_suite(
    architectures: tuple[str, ...] = ("frame_only", "cnn_lstm", "cnn_3d", "temporal_transformer"),
    num_classes: int = 10,
    clip_length: int = 16,
    image_size: int = 112,
    devices: tuple[str, ...] = ("cpu", "cuda"),
) -> list[BenchmarkReport]:
    """Benchmark multiple architectures across CPU and CUDA."""
    reports: list[BenchmarkReport] = []
    for arch in architectures:
        for dev in devices:
            if dev == "cuda" and not torch.cuda.is_available():
                continue
            model = build_model(
                arch=arch,
                num_classes=num_classes,
                clip_length=clip_length,
                image_size=image_size,
            )
            reports.append(benchmark_model_inference(model, device=dev, batch_size=1))
    return reports
