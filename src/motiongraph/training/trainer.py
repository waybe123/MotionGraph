"""PyTorch training engine with AMP, class weighting, early stopping, and safetensors checkpoints."""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from motiongraph.datasets.dataset import VideoClipDataset
from motiongraph.models.base import BaseActionModel
from motiongraph.models.factory import build_model, load_model_checkpoint
from motiongraph.types import TrainingConfig, VideoRecord


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


@dataclass(slots=True)
class TrainingResult:
    """Summary returned after a training run."""

    checkpoint_path: str
    history_path: str
    arch: str
    class_names: list[str]
    best_epoch: int
    best_val_acc: float
    best_val_loss: float
    training_time_sec: float
    device_used: str
    parameter_count: int
    peak_ram_mb: float
    peak_vram_mb: float
    history: list[dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Trainer:
    """Gradient-based PyTorch trainer tailored for local CPU/6 GB VRAM execution."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        self.device = resolve_device(config.device)

    def _effective_batch_size(self) -> int:
        bs = max(1, self.config.batch_size)
        if self.device.type == "cuda":
            props = torch.cuda.get_device_properties(self.device)
            vram_gb = props.total_memory / (1024**3)
            # Heuristic cap for 6 GB VRAM laptops when resolution/clip length is higher
            pixel_load = self.config.clip_length * (self.config.image_size / 112.0) ** 2
            if vram_gb <= 6.5 and pixel_load > 24 and bs > 8:
                bs = 8
        return bs

    def fit(
        self,
        train_records: list[VideoRecord],
        val_records: list[VideoRecord],
        output_dir: str | Path,
        resume_from: str | Path | None = None,
    ) -> TrainingResult:
        seed_everything(self.config.seed)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        labels = sorted(
            {
                r.label
                for r in (train_records + val_records)
                if r.label is not None
            }
            | {
                s.label
                for r in (train_records + val_records)
                for s in r.segments
            }
        )
        if not labels:
            raise ValueError("No class labels found in training/validation records.")
        class_to_idx = {name: i for i, name in enumerate(labels)}

        train_ds = VideoClipDataset(
            train_records,
            class_to_idx=class_to_idx,
            clip_length=self.config.clip_length,
            image_size=self.config.image_size,
            sampling_mode=self.config.sampling_mode,
            augment=True,
            seed=self.config.seed,
        )
        val_ds = VideoClipDataset(
            val_records if val_records else train_records,
            class_to_idx=class_to_idx,
            clip_length=self.config.clip_length,
            image_size=self.config.image_size,
            sampling_mode=self.config.sampling_mode,
            augment=False,
            seed=self.config.seed + 1000,
        )

        eff_bs = min(self._effective_batch_size(), max(1, len(train_ds)))
        train_loader = DataLoader(
            train_ds,
            batch_size=eff_bs,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=(self.device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=eff_bs,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=(self.device.type == "cuda"),
        )

        start_epoch = 1
        history: list[dict[str, float]] = []
        best_val_acc = -1.0
        best_val_loss = float("inf")
        best_epoch = 0

        if resume_from is not None:
            model, meta = load_model_checkpoint(resume_from, device=str(self.device))
            extra = meta.get("extra", {})
            history = list(extra.get("history", []))
            start_epoch = int(extra.get("epoch", 0)) + 1
            best_val_acc = float(extra.get("best_val_acc", -1.0))
            best_val_loss = float(extra.get("best_val_loss", float("inf")))
            best_epoch = int(extra.get("best_epoch", 0))
        else:
            model = build_model(
                arch=self.config.arch,
                num_classes=len(labels),
                class_names=labels,
                clip_length=self.config.clip_length,
                image_size=self.config.image_size,
                hidden_dim=self.config.hidden_dim,
                num_layers=self.config.num_layers,
                num_heads=self.config.num_heads,
                dropout=self.config.dropout,
                predict_boundaries=self.config.predict_boundaries,
            ).to(self.device)

        weight_tensor: torch.Tensor | None = None
        if self.config.use_class_weights:
            counts: Counter[int] = Counter()
            for r in train_records:
                lbl = r.label or (r.segments[0].label if r.segments else None)
                if lbl is not None and lbl in class_to_idx:
                    counts[class_to_idx[lbl]] += 1
            total_c = sum(counts.values())
            weights = [
                total_c / max(len(labels) * counts.get(i, 1), 1)
                for i in range(len(labels))
            ]
            weight_tensor = torch.tensor(weights, dtype=torch.float32, device=self.device)

        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        boundary_criterion = nn.SmoothL1Loss()
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        total_epochs = start_epoch + self.config.epochs - 1
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.config.epochs), eta_min=self.config.lr * 0.05
        )
        use_amp = self.config.use_amp and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        proc = psutil.Process()
        peak_ram_mb = proc.memory_info().rss / (1024**2)
        t0 = time.perf_counter()

        best_ckpt = out_dir / f"{self.config.arch}_best.safetensors"
        last_ckpt = out_dir / f"{self.config.arch}_last.safetensors"
        no_improve = 0

        for epoch in range(start_epoch, total_epochs + 1):
            train_loss, train_acc = self._run_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                boundary_criterion=boundary_criterion,
                optimizer=optimizer,
                scaler=scaler,
                use_amp=use_amp,
                train=True,
            )
            scheduler.step()
            val_loss, val_acc = self._run_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                boundary_criterion=boundary_criterion,
                optimizer=None,
                scaler=None,
                use_amp=use_amp,
                train=False,
            )

            peak_ram_mb = max(peak_ram_mb, proc.memory_info().rss / (1024**2))
            row = {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "train_acc": float(train_acc),
                "val_loss": float(val_loss),
                "val_acc": float(val_acc),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            history.append(row)

            improved = (val_acc > best_val_acc + 1e-4) or (
                abs(val_acc - best_val_acc) <= 1e-4 and val_loss < best_val_loss
            )
            if improved:
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_epoch = epoch
                no_improve = 0
                model.save_checkpoint(
                    best_ckpt,
                    extra_metadata={
                        "epoch": epoch,
                        "best_val_acc": best_val_acc,
                        "best_val_loss": best_val_loss,
                        "best_epoch": best_epoch,
                        "sampling_mode": self.config.sampling_mode,
                        "history": history,
                    },
                )
            else:
                no_improve += 1

            model.save_checkpoint(
                last_ckpt,
                extra_metadata={
                    "epoch": epoch,
                    "best_val_acc": best_val_acc,
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                    "sampling_mode": self.config.sampling_mode,
                    "history": history,
                },
            )

            if no_improve >= self.config.early_stopping_patience:
                break

        elapsed = time.perf_counter() - t0
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024**2)
            if self.device.type == "cuda"
            else 0.0
        )

        history_path = out_dir / f"{self.config.arch}_history.json"
        summary_payload = {
            "arch": self.config.arch,
            "class_names": labels,
            "best_epoch": best_epoch,
            "best_val_acc": best_val_acc,
            "best_val_loss": best_val_loss,
            "training_time_sec": elapsed,
            "device_used": str(self.device),
            "parameter_count": model.parameter_count(),
            "peak_ram_mb": peak_ram_mb,
            "peak_vram_mb": peak_vram_mb,
            "history": history,
        }
        history_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

        return TrainingResult(
            checkpoint_path=str(best_ckpt if best_ckpt.exists() else last_ckpt),
            history_path=str(history_path),
            arch=self.config.arch,
            class_names=labels,
            best_epoch=best_epoch,
            best_val_acc=float(best_val_acc),
            best_val_loss=float(best_val_loss),
            training_time_sec=float(elapsed),
            device_used=str(self.device),
            parameter_count=model.parameter_count(),
            peak_ram_mb=float(peak_ram_mb),
            peak_vram_mb=float(peak_vram_mb),
            history=history,
        )

    def _run_epoch(
        self,
        model: BaseActionModel,
        loader: DataLoader[dict[str, torch.Tensor | str | int]],
        criterion: nn.Module,
        boundary_criterion: nn.Module,
        optimizer: torch.optim.Optimizer | None,
        scaler: torch.amp.GradScaler | None,
        use_amp: bool,
        train: bool,
    ) -> tuple[float, float]:
        model.train(train)
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        accum = max(1, self.config.grad_accum_steps)

        if train and optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        ctx = torch.enable_grad() if train else torch.inference_mode()
        with ctx:
            for step, batch in enumerate(loader):
                clips = batch["clip"].to(self.device, non_blocking=True)  # type: ignore[union-attr]
                targets = batch["label"].to(self.device, non_blocking=True)  # type: ignore[union-attr]
                b_targets = batch["boundary_target"].to(self.device, non_blocking=True)  # type: ignore[union-attr]

                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model.forward_dict(clips)
                    logits = out["logits"]
                    loss = criterion(logits, targets)
                    if "boundary_offsets" in out:
                        loss = loss + 0.25 * boundary_criterion(out["boundary_offsets"], b_targets)

                if train and optimizer is not None:
                    scaled_loss = loss / accum
                    if scaler is not None and use_amp:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                    if (step + 1) % accum == 0 or (step + 1) == len(loader):
                        if scaler is not None and use_amp:
                            scaler.unscale_(optimizer)
                        if self.config.grad_clip_norm > 0:
                            nn.utils.clip_grad_norm_(model.parameters(), self.config.grad_clip_norm)
                        if scaler is not None and use_amp:
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                bs = targets.shape[0]
                total_loss += float(loss.item()) * bs
                preds = logits.argmax(dim=-1)
                total_correct += int((preds == targets).sum().item())
                total_samples += bs

        if total_samples == 0:
            return 0.0, 0.0
        return total_loss / total_samples, total_correct / total_samples
