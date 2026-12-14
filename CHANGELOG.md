# Changelog

All notable changes to MotionGraph are documented in this file.

## [1.0.0] - 2026-12-14

### Added
- Timestamp-aware multi-format video decoding (`av` + OpenCV fallback) with bounded streaming and corrupted-file handling.
- Uniform and adaptive temporal clip sampling, overlapping sliding windows, temporal padding, and CPU/CUDA tensor preprocessing.
- Learned lightweight CNN frame encoders, optional pretrained backbones, heuristic optical-flow/frame-difference motion analysis, and hash-keyed feature caching.
- Trainable action recognition architectures: Frame-Only Baseline, CNN-LSTM, Lightweight 3D CNN, and Temporal Transformer, plus optional torchvision pretrained video backbones.
- Temporal Action Localization engine with sliding-window scoring, temporal smoothing, threshold/duration gating, adjacent segment merging, Temporal IoU, Temporal NMS, and optional boundary offset head.
- Dataset engine supporting folder datasets, CSV/JSON manifests, source-video-disjoint splitting, leakage detection, and deterministic synthetic action video generation.
- PyTorch training engine with AdamW, cosine LR scheduling, mixed precision (CUDA AMP), gradient accumulation/clipping, early stopping, and `.safetensors` checkpoints.
- Evaluation and benchmarking suite (recognition, temporal localization, CPU/CUDA latency, RAM/VRAM).
- Export pipeline (JSON, CSV, Markdown reports, Matplotlib PNG charts, annotated MP4 video export, segment extraction).
- Python SDK (`ActionRecognizer`, `TemporalLocalizer`, etc.) and 10-command `motiongraph` CLI.
