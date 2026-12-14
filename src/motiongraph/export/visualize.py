"""PNG visualizations: probability curves, timelines, motion plots, confusion matrices."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from motiongraph.types import FeatureBundle, LocalizationResult


def plot_action_timeline_and_curves(
    result: LocalizationResult,
    output_path: str | Path,
    top_k_classes: int = 5,
) -> Path:
    """Render sliding-window action probability curves and detected segment timeline to PNG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_prob, ax_tl) = plt.subplots(
        2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    if result.window_scores and result.class_names:
        times = [w.center_time for w in result.window_scores]
        mat = np.asarray([w.probabilities for w in result.window_scores], dtype=np.float32)
        mean_scores = mat.mean(axis=0)
        top_idx = np.argsort(mean_scores)[::-1][:top_k_classes]
        for idx in top_idx:
            ax_prob.plot(times, mat[:, idx], marker="o", markersize=3, linewidth=1.8, label=result.class_names[idx])
        ax_prob.legend(loc="upper right", fontsize=8)
    ax_prob.set_ylabel("Window Score (uncalibrated)")
    ax_prob.set_ylim(-0.03, 1.05)
    ax_prob.grid(alpha=0.25)
    ax_prob.set_title(f"MotionGraph Temporal Action Localization — {Path(result.video_path).name}")

    unique_labels = sorted({s.label for s in result.segments})
    color_map = plt.get_cmap("tab10")
    for seg in result.segments:
        y_pos = unique_labels.index(seg.label)
        color = color_map(y_pos % 10)
        ax_tl.barh(
            y=y_pos,
            width=max(seg.duration, 0.05),
            left=seg.start,
            height=0.55,
            color=color,
            alpha=0.88,
            edgecolor="black",
            linewidth=0.6,
        )
        ax_tl.text(
            seg.start + seg.duration * 0.5,
            y_pos,
            f"{seg.label} ({seg.confidence:.2f})",
            ha="center",
            va="center",
            fontsize=8,
            color="white",
            fontweight="bold",
        )

    ax_tl.set_yticks(range(len(unique_labels)))
    ax_tl.set_yticklabels(unique_labels if unique_labels else ["(none)"])
    ax_tl.set_xlabel("Time (seconds)")
    ax_tl.set_xlim(0.0, max(result.duration, 1.0))
    ax_tl.grid(alpha=0.25, axis="x")

    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_temporal_feature_curve(
    bundle: FeatureBundle,
    output_path: str | Path,
    title: str = "Temporal Feature / Motion Profile",
) -> Path:
    """Plot temporal motion magnitude or feature L2 norm curve over timestamps."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(bundle.features, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1) if arr.ndim == 2 else arr

    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    ax.plot(bundle.timestamps, norms, color="#1f77b4", linewidth=2.0, label=f"{bundle.feature_kind} L2 norm")
    if "motion_curve" in bundle.extra:
        mc = bundle.extra["motion_curve"]
        if len(mc) == len(bundle.timestamps):
            ax.plot(bundle.timestamps, mc, color="#d62728", linestyle="--", linewidth=1.6, label="Optical flow magnitude")
    ax.set_title(title)
    ax.set_xlabel("Timestamp (s)")
    ax.set_ylabel("Magnitude")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    class_names: list[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Plot confusion matrix heatmap as a PNG file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mat = np.asarray(cm, dtype=np.int64)

    fig, ax = plt.subplots(figsize=(max(5.5, len(class_names) * 0.7), max(4.8, len(class_names) * 0.6)))
    im = ax.imshow(mat, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=38, ha="right", fontsize=8)
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title(title)

    thresh = mat.max() / 2.0 if mat.size else 0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j,
                i,
                str(mat[i, j]),
                ha="center",
                va="center",
                color="white" if mat[i, j] > thresh else "black",
                fontsize=8,
            )

    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_training_histories(
    histories: dict[str, list[dict[str, float]]],
    output_path: str | Path,
    title: str = "Model Training Comparison",
) -> Path:
    """Plot validation accuracy and training loss curves across architectures."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, hist in histories.items():
        if not hist:
            continue
        epochs = [h["epoch"] for h in hist]
        ax1.plot(epochs, [h["train_loss"] for h in hist], marker="o", markersize=3, label=f"{name} train")
        ax1.plot(epochs, [h["val_loss"] for h in hist], linestyle="--", label=f"{name} val")
        ax2.plot(epochs, [h["val_acc"] * 100.0 for h in hist], marker="o", markersize=3, label=name)

    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7)

    ax2.set_title("Validation Accuracy (%)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
