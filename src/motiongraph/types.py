"""Core data structures and typed records for MotionGraph."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class VideoMetadata:
    """Metadata extracted from a video source."""

    path: str
    container_format: str
    codec: str | None
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    pixel_format: str | None = None
    is_corrupted: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class FrameBatch:
    """A decoded sequence of RGB frames with exact source timestamps."""

    frames: Any  # numpy.ndarray (T, H, W, 3) uint8
    timestamps: list[float]
    frame_indices: list[int]
    metadata: VideoMetadata
    padded_count: int = 0

    @property
    def num_frames(self) -> int:
        return len(self.timestamps)

    @property
    def start_time(self) -> float:
        return float(self.timestamps[0]) if self.timestamps else 0.0

    @property
    def end_time(self) -> float:
        if not self.timestamps:
            return 0.0
        dt = 1.0 / max(self.metadata.fps, 1e-6)
        return float(self.timestamps[-1] + dt)


@dataclass(slots=True)
class ClipSample:
    """A sampled spatiotemporal clip with tensor-ready shape and exact time span."""

    tensor: Any  # torch.Tensor (C, T, H, W) or (T, C, H, W)
    start_time: float
    end_time: float
    timestamps: list[float]
    frame_indices: list[int]
    source_path: str
    padded_frames: int = 0
    sampling_mode: str = "uniform"


@dataclass(slots=True)
class FeatureBundle:
    """Extracted features clearly distinguishing learned visual vs heuristic motion."""

    features: Any  # torch.Tensor or np.ndarray
    feature_kind: str  # "learned_visual" | "heuristic_motion" | "fused"
    feature_dim: int
    timestamps: list[float]
    cache_key: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ActionPrediction:
    """Single-clip or whole-video action recognition output."""

    label: str
    class_index: int
    confidence: float
    probabilities: dict[str, float]
    model_id: str
    is_calibrated: bool = False
    is_pretrained: bool = False
    start_time: float = 0.0
    end_time: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TemporalSegment:
    """Predicted temporal action segment with source timestamps."""

    label: str
    start: float
    end: float
    duration: float
    confidence: float
    model_id: str
    class_index: int = -1
    is_calibrated: bool = False
    is_unknown: bool = False
    probabilities: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class WindowScore:
    """Raw sliding-window score emitted before temporal smoothing and NMS."""

    start: float
    end: float
    center_time: float
    probabilities: list[float]
    predicted_index: int
    predicted_label: str
    confidence: float


@dataclass(slots=True)
class LocalizationResult:
    """Complete temporal action localization result for a video."""

    video_path: str
    duration: float
    model_id: str
    segments: list[TemporalSegment]
    window_scores: list[WindowScore] = field(default_factory=list)
    class_names: list[str] = field(default_factory=list)
    is_calibrated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_path": self.video_path,
            "duration": self.duration,
            "model_id": self.model_id,
            "is_calibrated": self.is_calibrated,
            "class_names": self.class_names,
            "segments": [s.to_dict() for s in self.segments],
            "window_scores": [asdict(w) for w in self.window_scores],
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class GroundTruthSegment:
    """Ground-truth temporal action segment annotation."""

    label: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, float(self.end - self.start))


@dataclass(slots=True)
class VideoRecord:
    """Dataset entry describing a video, source group, clip label, and/or temporal segments."""

    video_path: str
    label: str | None = None
    source_video_id: str | None = None
    group_id: str | None = None
    split: str | None = None
    segments: list[GroundTruthSegment] = field(default_factory=list)
    duration: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolved_group(self) -> str:
        if self.group_id:
            return self.group_id
        if self.source_video_id:
            return self.source_video_id
        return str(Path(self.video_path).stem)


@dataclass(slots=True)
class TrainingConfig:
    """Configuration for model training."""

    arch: str = "cnn_lstm"
    epochs: int = 12
    batch_size: int = 8
    grad_accum_steps: int = 1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    clip_length: int = 16
    image_size: int = 112
    hidden_dim: int = 128
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.2
    grad_clip_norm: float = 1.0
    use_amp: bool = True
    use_class_weights: bool = False
    early_stopping_patience: int = 5
    seed: int = 42
    device: str = "auto"
    num_workers: int = 0
    max_vram_gb: float = 5.5
    sampling_mode: str = "uniform"
    predict_boundaries: bool = False
