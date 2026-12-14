# MotionGraph

**Video Action Recognition and Temporal Action Localization Framework**

MotionGraph is a PyTorch-based Python library and CLI for genuine spatiotemporal video understanding—analyzing spatial and temporal dynamics across video frames to recognize actions and localize their start and end timestamps.

---

## Core Capabilities

- **Timestamp-Aware Video Processing (`motiongraph.video`)**
  - Multi-container decoding (`MP4`, `AVI`, `MOV`, `MKV`, `WEBM`) via PyAV with OpenCV fallback.
  - Exact source timestamp preservation (`pts * time_base`), bounded-memory streaming sliding windows (`max_frames_in_memory`), uniform and motion-adaptive temporal sampling, temporal padding (`repeat_last`, `zero`, `reflect`), corrupted-file diagnostics, and CPU/CUDA tensor preprocessing.
- **Spatiotemporal Feature Extraction (`motiongraph.features`)**
  - Clearly distinguishes **learned visual features** (`LightweightCNNFrameEncoder`, optional pretrained `resnet18` / `mobilenet_v3_small` backbones, sinusoidal/learned `TemporalPositionalEmbedding`, `TemporalFeatureAggregator`) from **heuristic motion measurements** (frame differences and Farneback dense optical flow magnitude/orientation descriptors).
  - Hash-keyed `.safetensors` + JSON disk caching (`FeatureCache`).
- **Trainable Neural Architectures (`motiongraph.models`)**
  - `cnn_lstm`: 2D CNN frame encoder + bidirectional LSTM + temporal attention pooling.
  - `cnn_3d`: Lightweight 3D residual CNN with spatiotemporal downsampling.
  - `temporal_transformer`: Frame CNN embeddings + sinusoidal positional encoding + multi-head self-attention with temporal masks.
  - `frame_only`: Frame-independent 2D CNN baseline (ignores frame order) for ablation comparison.
  - Optional pretrained Kinetics-400 wrappers (`r3d_18`, `mc3_18`, `r2plus1d_18`), kept strictly separate from scratch-trained results.
  - Safe `.safetensors` weight serialization with JSON architecture sidecars.
- **Temporal Action Localization (`motiongraph.localization`)**
  - Streaming sliding-window scoring, temporal probability smoothing, confidence & minimum-duration gating, background/unknown handling, adjacent segment merging, Temporal IoU (`temporal_iou`), Temporal NMS (`temporal_nms`), overlapping multi-class support, and optional trainable boundary offset heads.
  - Confidence scores are explicitly marked `is_calibrated=False` (uncalibrated softmax scores).
- **Dataset & Training Engine (`motiongraph.datasets`, `motiongraph.training`)**
  - Video folder datasets, CSV/JSON manifests (including multi-action temporal boundary annotations), validation, class distribution analysis, deterministic synthetic multi-action video generation, and **source-video-disjoint / group-aware splitting** with strict leakage assertions (`assert_no_source_leakage`).
  - PyTorch `Trainer` with AdamW, cosine LR scheduling, class-weighted cross-entropy option, gradient accumulation/clipping, CUDA AMP mixed precision, early stopping, and CPU fallback.
- **Evaluation, Benchmarking & Export (`motiongraph.evaluation`, `motiongraph.export`)**
  - Recognition metrics (Top-1, Top-5, balanced accuracy, macro P/R/F1, per-class accuracy, confusion matrix) and temporal localization metrics (tIoU, segment P/R/F1, boundary MAE, `mAP@[0.3, 0.5, 0.7]`).
  - JSON, CSV, Markdown reports, PNG charts (probability curves, timelines, motion profiles, confusion matrices, training curves), annotated MP4 export (no facial recognition or identity tracking), and segment clip extraction.

---

## Installation

```bash
pip install motiongraph-*.whl
# Or editable development install:
pip install -e ".[dev]"
```

> Note: Tested on Windows 11 with Python 3.12.9, PyTorch 2.14.1+cu126 (NVIDIA RTX 3060 Laptop GPU, 6 GB VRAM) and Intel Core i7-12700H CPU.

---

## Python SDK Quickstart

```python
from motiongraph import ActionRecognizer, TemporalLocalizer

recognizer = ActionRecognizer.from_checkpoint(
    "examples/assets/synthetic_cnn_lstm_demo.safetensors",
    device="auto",
)

localizer = TemporalLocalizer(
    recognizer=recognizer,
    clip_duration=1.5,
    overlap=0.6,
    confidence_threshold=0.38,
)

segments = localizer.predict("examples/assets/demo_synthetic_timeline.mp4")

for segment in segments:
    print(f"{segment.label}: {segment.start:.2f}s -> {segment.end:.2f}s (score={segment.confidence:.3f})")
```

See [examples/quickstart_sdk.py](examples/quickstart_sdk.py) and [docs/API.md](docs/API.md).

---

## CLI Usage

```bash
motiongraph inspect video.mp4
motiongraph train ./dataset_dir --arch cnn_3d --epochs 10 --out-dir outputs/train
motiongraph recognize video.mp4 --checkpoint outputs/train/cnn_3d_best.safetensors
motiongraph localize video.mp4 --checkpoint outputs/train/cnn_3d_best.safetensors --json out.json --plot timeline.png
motiongraph evaluate ./dataset_dir --checkpoint outputs/train/cnn_3d_best.safetensors --split test
motiongraph extract video.mp4 --checkpoint outputs/train/cnn_3d_best.safetensors --out-dir outputs/segments
motiongraph annotate video.mp4 --checkpoint outputs/train/cnn_3d_best.safetensors --out outputs/annotated.mp4
motiongraph batch ./videos_dir --checkpoint outputs/train/cnn_3d_best.safetensors --json outputs/batch.json
motiongraph benchmark --checkpoint outputs/train/cnn_3d_best.safetensors --video video.mp4
motiongraph compare reports/eval_a.json reports/eval_b.json
```

---

## Experimental Results (Local Hardware)

All experiments were executed locally on **Intel Core i7-12700H / NVIDIA RTX 3060 Laptop GPU (6 GB VRAM) / 16 GB RAM / Windows 11**. Raw logs and metrics are saved in [reports/experiment_summary.json](reports/experiment_summary.json).

### 1. Real-World Action Recognition (`sayakpaul/ucf101-subset`)

- **Dataset:** `sayakpaul/ucf101-subset` (405 AVI clips across 10 UCF101 classes, 250 unique `v_<Class>_g<Group>` source groups; Apache-2.0 wrapper / UCF101 academic non-commercial research subset).
- **Split:** Strict source-group-disjoint split (`train=287`, `val=69`, `test=49`) verified with `assert_no_source_leakage`.
- **Budget:** 10 epochs, `clip_length=12`, `image_size=112`, `hidden_dim=128`, `lr=8e-4`, AdamW + CUDA AMP, seed `42`.

| Architecture | Params | Val Acc | Test Top-1 | Test Top-5 | Balanced Acc | Macro F1 | Train Time (s) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `frame_only` (baseline) | 620,970 | 60.9% | **65.3%** | 95.9% | **69.4%** | **67.5%** | 55.2 | 329.3 |
| `cnn_3d` | 1,806,954 | **66.7%** | 63.3% | **98.0%** | 63.6% | 62.1% | 59.0 | 302.7 |
| `temporal_transformer` | 894,507 | 58.0% | 59.2% | **98.0%** | 59.5% | 57.0% | 63.2 | 335.1 |
| `cnn_lstm` | 1,315,243 | 55.1% | 57.1% | **98.0%** | 60.8% | 56.8% | 61.8 | 365.8 |

> Note: On small 287-clip training subsets with strong single-frame scene cues (e.g., makeup, crawling, marching), the lower-parameter `frame_only` baseline overfits slightly less within 10 epochs on Top-1, while all three spatiotemporal models achieve higher Top-5 recall (98.0%). As shown in Section 3 below, `frame_only` fails completely when temporal ordering defines the action.

#### Sampling Mode & Clip Length Ablations (`cnn_3d`, 8 epochs, `ucf101-subset`)

| Configuration | Sampling Mode | Clip Length | Best Val Acc | Test Top-1 | Test Macro F1 |
|---|---|---:|---:|---:|---:|
| `uniform_8f` | `uniform` | 8 | 62.3% | **63.3%** | **60.8%** |
| `uniform_16f` | `uniform` | 16 | 55.1% | 51.0% | 49.2% |
| `adaptive_12f` | `adaptive_motion` | 12 | **69.6%** | 57.1% | 54.6% |

### 2. Separate Pretrained Video Evaluation (`torchvision.models.video.r3d_18`)

Evaluated zero-shot (without fine-tuning) on the 49 held-out `ucf101-subset` test videos mapped to semantically corresponding Kinetics-400 classes, kept strictly separate from scratch-trained results:

- **Zero-Shot Top-1 (mapped classes):** `46.9%` (`23 / 49`)
- **Zero-Shot Top-5 (mapped classes):** `81.6%` (`40 / 49`)

### 3. Controlled Synthetic Temporal Ordering & Localization Experiments

> **Explicit Disclosure:** `sayakpaul/ucf101-subset` contains clip-level labels without multi-action temporal boundary annotations. Therefore, temporal boundary localization and directional-order sensitivity were evaluated on controlled synthetic videos generated by `SyntheticActionGenerator` and are reported strictly separately from real-world human action recognition.

#### Motion Direction Sensitivity (`slide_right` vs `slide_left` with identical spatial appearance)

| Architecture | Synthetic Test Top-1 | Macro F1 | `slide_right` Acc | `slide_left` Acc |
|---|---:|---:|---:|---:|
| `frame_only` | 70.0% | 68.0% | **0.0%** | 50.0% |
| `cnn_lstm` | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| `cnn_3d` | **100.0%** | **100.0%** | **100.0%** | **100.0%** |

#### Multi-Action Temporal Boundary Localization (6 Synthetic Timelines, 15 GT Segments)

- **Localizer:** `cnn_lstm`, `clip_duration=1.5s`, `overlap=0.6`, `confidence_threshold=0.38`, `smoothing_window=3`
- **Mean Matched tIoU (@0.5):** `0.698`
- **Segment Precision / Recall / F1 (@0.5):** `0.611` / `0.733` / `0.667`
- **Boundary Start / End MAE:** `0.515s` / `0.533s`
- **mAP@[0.3, 0.5, 0.7]:** `0.815` / `0.715` / `0.344` (mean AP: `0.624`)

### 4. CPU vs. CUDA Benchmarks (`clip_length=12`, `image_size=112`, `batch_size=1`)

| Architecture | Device | Median (ms) | p95 (ms) | Clips/s | Approx FPS | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|
| `frame_only` | CPU | 22.91 | 26.66 | 44.1 | 529.0 | 0.0 |
| `frame_only` | CUDA | 3.85 | 4.83 | 248.9 | 2,986.4 | 174.0 |
| `cnn_lstm` | CPU | 24.47 | 27.80 | 40.6 | 486.9 | 0.0 |
| `cnn_lstm` | CUDA | 4.79 | 5.24 | 207.5 | 2,489.4 | 192.8 |
| `cnn_3d` | CPU | 38.23 | 45.42 | 25.6 | 307.1 | 0.0 |
| `cnn_3d` | CUDA | 11.25 | 11.59 | 139.0 | 1,667.6 | 183.0 |
| `temporal_transformer` | CPU | 23.57 | 28.56 | 41.6 | 499.3 | 0.0 |
| `temporal_transformer` | CUDA | 5.89 | 6.96 | 169.7 | 2,036.0 | 175.1 |

**Streaming Localization on a 33.47s (502-frame, 33-window) Video (`cnn_3d`):**
- **CPU:** `1.172s` total (`428.3 FPS`, `28.55x` real-time)
- **CUDA (RTX 3060):** `0.281s` total (`1,783.9 FPS`, `118.93x` real-time, `216.4 MB` peak VRAM)

---

## Reproducing Experiments & Artifacts

To re-run the complete experiment suite (downloads `sayakpaul/ucf101-subset` and `r3d_18` weights locally):

```bash
python scripts/run_experiments.py
```

---

## Known Limitations

- Real-world temporal boundary localization metrics could not be computed on `ucf101-subset` because the dataset only provides clip-level class labels; boundary localization metrics are reported on controlled synthetic multi-action videos.
- Confidence scores emitted by `ActionRecognizer` and `TemporalLocalizer` are uncalibrated softmax probabilities (`is_calibrated=False`).
- Real-world training used a compact 10-class UCF101 subset (405 videos) tailored to local 6 GB VRAM training budgets; larger multi-thousand-video datasets (e.g., full Kinetics-400) were intentionally excluded to respect local compute and storage constraints.

---

## License

MIT License — see [LICENSE](LICENSE).
