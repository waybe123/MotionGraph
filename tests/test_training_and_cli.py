"""End-to-end training smoke test, inference, export, and CLI tests."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from motiongraph.cli.main import app
from motiongraph.datasets import SyntheticActionGenerator, split_records_group_disjoint
from motiongraph.export import (
    annotate_video,
    export_localization_csv,
    export_localization_json,
    export_localization_markdown,
    extract_segments,
    plot_action_timeline_and_curves,
)
from motiongraph.inference import ActionRecognizer
from motiongraph.localization import TemporalLocalizer
from motiongraph.training import Trainer
from motiongraph.types import TrainingConfig


def test_training_localization_export_and_cli_smoke(tmp_path: Path) -> None:
    gen = SyntheticActionGenerator(width=64, height=64, fps=12.0, seed=123)
    cls_records = gen.generate_classification_dataset(
        tmp_path / "cls_data",
        videos_per_class=4,
        clip_seconds=1.0,
        classes=("slide_right", "slide_left"),
    )
    train_r, val_r, _ = split_records_group_disjoint(cls_records, seed=42)

    cfg = TrainingConfig(
        arch="cnn_lstm",
        epochs=2,
        batch_size=4,
        clip_length=8,
        image_size=64,
        hidden_dim=32,
        num_layers=1,
        use_amp=False,
        device="cpu",
        seed=42,
    )
    trainer = Trainer(cfg)
    res = trainer.fit(train_r, val_r, output_dir=tmp_path / "ckpt")
    assert Path(res.checkpoint_path).exists()

    rec = ActionRecognizer.from_checkpoint(res.checkpoint_path, device="cpu")
    pred = rec.predict(cls_records[0].video_path)
    assert pred.label in {"slide_right", "slide_left"}
    assert pred.is_calibrated is False

    _, loc_manifest = gen.generate_temporal_localization_dataset(
        tmp_path / "loc_data",
        num_videos=1,
        classes=("slide_right", "slide_left"),
    )
    timeline_vid = tmp_path / "loc_data" / "timeline_000.mp4"
    localizer = TemporalLocalizer(
        recognizer=rec,
        clip_duration=1.5,
        overlap=0.5,
        confidence_threshold=0.35,
        min_duration=0.5,
    )
    loc_res = localizer.localize(timeline_vid)
    assert loc_res.duration > 3.0

    # Exports
    assert export_localization_json(loc_res, tmp_path / "out" / "loc.json").exists()
    assert export_localization_csv(loc_res, tmp_path / "out" / "loc.csv").exists()
    assert export_localization_markdown(loc_res, tmp_path / "out" / "loc.md").exists()
    assert plot_action_timeline_and_curves(loc_res, tmp_path / "out" / "loc.png").exists()
    assert annotate_video(timeline_vid, loc_res, tmp_path / "out" / "annotated.mp4").exists()
    extract_segments(timeline_vid, loc_res, tmp_path / "out" / "segs")

    # CLI smoke checks across all commands
    runner = CliRunner()
    assert runner.invoke(app, ["--help"]).exit_code == 0
    assert runner.invoke(app, ["inspect", str(timeline_vid)]).exit_code == 0
    assert runner.invoke(app, ["inspect", str(loc_manifest)]).exit_code == 0
    assert runner.invoke(app, ["recognize", str(cls_records[0].video_path), "-c", res.checkpoint_path]).exit_code == 0
    assert (
        runner.invoke(
            app,
            [
                "localize",
                str(timeline_vid),
                "-c",
                res.checkpoint_path,
                "--clip-duration",
                "1.5",
                "--threshold",
                "0.35",
                "--json",
                str(tmp_path / "cli" / "loc.json"),
            ],
        ).exit_code
        == 0
    )
    assert runner.invoke(app, ["evaluate", str(loc_manifest), "-c", res.checkpoint_path, "--split", "all"]).exit_code == 0
    assert runner.invoke(app, ["extract", str(timeline_vid), "-c", res.checkpoint_path, "--out-dir", str(tmp_path / "cli" / "segs")]).exit_code == 0
    assert runner.invoke(app, ["annotate", str(timeline_vid), "-c", res.checkpoint_path, "--out", str(tmp_path / "cli" / "ann.mp4")]).exit_code == 0
    assert runner.invoke(app, ["batch", str(tmp_path / "cls_data"), "-c", res.checkpoint_path, "--json", str(tmp_path / "cli" / "batch.json")]).exit_code == 0
    assert runner.invoke(app, ["benchmark", "-c", res.checkpoint_path, "--json", str(tmp_path / "cli" / "bench.json")]).exit_code == 0
    assert runner.invoke(app, ["compare", res.history_path]).exit_code == 0
