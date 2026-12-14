"""Quickstart SDK example for MotionGraph."""

from pathlib import Path

from motiongraph import ActionRecognizer, TemporalLocalizer
from motiongraph.datasets import SyntheticActionGenerator, split_records_group_disjoint
from motiongraph.training import Trainer
from motiongraph.types import TrainingConfig


def main() -> None:
    work = Path("tmp_quickstart")
    gen = SyntheticActionGenerator(width=96, height=96, fps=12.0, seed=42)
    records = gen.generate_classification_dataset(
        work / "cls",
        videos_per_class=6,
        clip_seconds=1.5,
        classes=("slide_right", "slide_left", "oscillate_vertical"),
    )
    train_r, val_r, _ = split_records_group_disjoint(records, seed=42)

    trainer = Trainer(
        TrainingConfig(
            arch="cnn_lstm",
            epochs=4,
            batch_size=4,
            clip_length=12,
            image_size=96,
            hidden_dim=64,
            device="auto",
        )
    )
    train_res = trainer.fit(train_r, val_r, output_dir=work / "ckpt")

    recognizer = ActionRecognizer.from_checkpoint(train_res.checkpoint_path, device="auto")
    localizer = TemporalLocalizer(recognizer=recognizer, clip_duration=1.5, overlap=0.5)

    _, manifest = gen.generate_temporal_localization_dataset(
        work / "loc",
        num_videos=1,
        classes=("slide_right", "slide_left", "oscillate_vertical"),
    )
    print(f"Generated localization manifest: {manifest}")
    segments = localizer.predict(work / "loc" / "timeline_000.mp4")
    for seg in segments:
        print(f"{seg.label}: {seg.start:.2f}s -> {seg.end:.2f}s (score={seg.confidence:.3f})")


if __name__ == "__main__":
    main()
