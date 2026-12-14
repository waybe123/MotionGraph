"""Heuristic motion feature extraction (frame differences, optical flow, magnitude)."""

from __future__ import annotations

import cv2
import numpy as np

from motiongraph.types import FeatureBundle


def compute_frame_difference_features(
    frames: np.ndarray,
    grid_size: tuple[int, int] = (4, 4),
) -> np.ndarray:
    """Compute heuristic inter-frame difference descriptors of shape `(T, 2 + grid_h * grid_w)`.

    Clearly represents pixel-level heuristic difference measurements, not learned semantics.
    """
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected (T, H, W, 3) frames, got {frames.shape}")
    t = frames.shape[0]
    gh, gw = grid_size
    feat_dim = 2 + gh * gw
    if t <= 1:
        return np.zeros((t, feat_dim), dtype=np.float32)

    gray = frames.astype(np.float32).mean(axis=-1) / 255.0
    diffs = np.abs(np.diff(gray, axis=0))  # (T-1, H, W)
    # Pad t=0 with zero motion
    diffs_full = np.concatenate([np.zeros_like(diffs[:1]), diffs], axis=0)

    out = np.zeros((t, feat_dim), dtype=np.float32)
    out[:, 0] = diffs_full.mean(axis=(1, 2))
    out[:, 1] = diffs_full.std(axis=(1, 2))

    for i in range(t):
        pooled = cv2.resize(diffs_full[i], (gw, gh), interpolation=cv2.INTER_AREA)
        out[i, 2:] = pooled.reshape(-1)
    return out


def compute_optical_flow_features(
    frames: np.ndarray,
    num_angle_bins: int = 8,
    grid_size: tuple[int, int] = (2, 2),
    resize_to: tuple[int, int] = (64, 64),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Farneback dense optical flow descriptors and per-frame motion magnitudes.

    Returns:
        features: `(T, 4 + num_angle_bins + grid_h * grid_w)` float32 array.
        magnitudes: `(T,)` float32 mean optical flow magnitudes.
    """
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected (T, H, W, 3) frames, got {frames.shape}")
    t = frames.shape[0]
    gh, gw = grid_size
    feat_dim = 4 + num_angle_bins + gh * gw
    if t <= 1:
        return np.zeros((t, feat_dim), dtype=np.float32), np.zeros((t,), dtype=np.float32)

    rh, rw = resize_to
    grays = [
        cv2.cvtColor(cv2.resize(frames[i], (rw, rh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        for i in range(t)
    ]

    features = np.zeros((t, feat_dim), dtype=np.float32)
    magnitudes = np.zeros((t,), dtype=np.float32)

    for i in range(1, t):
        flow = cv2.calcOpticalFlowFarneback(
            grays[i - 1],
            grays[i],
            None,
            pyr_scale=0.5,
            levels=2,
            winsize=11,
            iterations=2,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        dx = flow[..., 0]
        dy = flow[..., 1]
        mag, ang = cv2.cartToPolar(dx, dy, angleInDegrees=False)

        mean_mag = float(mag.mean())
        magnitudes[i] = mean_mag
        features[i, 0] = mean_mag
        features[i, 1] = float(mag.std())
        features[i, 2] = float(np.percentile(mag, 95))
        features[i, 3] = float(dx.mean())

        hist, _ = np.histogram(
            ang.ravel(),
            bins=num_angle_bins,
            range=(0.0, 2.0 * np.pi),
            weights=mag.ravel(),
        )
        hist_sum = float(hist.sum())
        if hist_sum > 1e-6:
            hist = hist / hist_sum
        features[i, 4 : 4 + num_angle_bins] = hist.astype(np.float32)

        pooled_mag = cv2.resize(mag, (gw, gh), interpolation=cv2.INTER_AREA)
        features[i, 4 + num_angle_bins :] = pooled_mag.reshape(-1)

    return features, magnitudes


def extract_heuristic_motion_bundle(
    frames: np.ndarray,
    timestamps: list[float],
    include_optical_flow: bool = True,
) -> FeatureBundle:
    """Bundle heuristic frame-difference and optical-flow motion features."""
    diff_feats = compute_frame_difference_features(frames)
    if include_optical_flow:
        flow_feats, magnitudes = compute_optical_flow_features(frames)
        combined = np.concatenate([diff_feats, flow_feats], axis=-1)
    else:
        magnitudes = diff_feats[:, 0]
        combined = diff_feats

    return FeatureBundle(
        features=combined,
        feature_kind="heuristic_motion",
        feature_dim=int(combined.shape[-1]),
        timestamps=list(timestamps),
        extra={
            "mean_motion_magnitude": float(magnitudes.mean()) if len(magnitudes) else 0.0,
            "max_motion_magnitude": float(magnitudes.max()) if len(magnitudes) else 0.0,
            "motion_curve": magnitudes.tolist(),
            "includes_optical_flow": include_optical_flow,
        },
    )
