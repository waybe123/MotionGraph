"""Example: evaluate pretrained Kinetics-400 model or export timeline visualizations."""

from pathlib import Path

from motiongraph import (
    VideoReader,
    extract_heuristic_motion_bundle,
    plot_temporal_feature_curve,
)


def inspect_motion_profile(video_path: str | Path, out_png: str | Path) -> None:
    reader = VideoReader()
    batch = reader.read_range(video_path, max_frames=120)
    bundle = extract_heuristic_motion_bundle(batch.frames, batch.timestamps, include_optical_flow=True)
    plot_temporal_feature_curve(bundle, out_png, title=f"Heuristic Motion Profile: {Path(video_path).name}")
    print(f"Saved motion profile plot to {out_png} (mean flow mag={bundle.extra['mean_motion_magnitude']:.3f})")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python examples/temporal_localization_demo.py <video_path>")
    else:
        inspect_motion_profile(sys.argv[1], "motion_profile.png")
