"""Tests for neural architectures and safetensors checkpoint roundtrips."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from motiongraph.models import build_model, load_model_checkpoint


@pytest.mark.parametrize(
    "arch",
    ["frame_only", "cnn_lstm", "cnn_3d", "temporal_transformer"],
)
def test_model_forward_and_safetensors_roundtrip(arch: str, tmp_path: Path) -> None:
    model = build_model(
        arch=arch,
        num_classes=4,
        class_names=["a", "b", "c", "d"],
        clip_length=8,
        image_size=64,
        hidden_dim=64,
        num_layers=1,
        num_heads=4,
        predict_boundaries=True,
    )
    x = torch.randn(2, 3, 8, 64, 64)
    mask = torch.ones(2, 8)
    mask[1, 6:] = 0

    out = model.forward_dict(x, mask=mask)
    assert tuple(out["logits"].shape) == (2, 4)
    assert tuple(out["boundary_offsets"].shape) == (2, 2)

    ckpt = model.save_checkpoint(tmp_path / f"{arch}.safetensors")
    assert ckpt.exists()
    assert ckpt.with_suffix(".json").exists()

    reloaded, meta = load_model_checkpoint(ckpt, device="cpu")
    assert meta["model_config"]["arch"] == arch
    model.eval()
    with torch.inference_mode():
        y1 = model(x, mask=mask)
        y2 = reloaded(x, mask=mask)
    assert torch.allclose(y1, y2, atol=1e-5)
