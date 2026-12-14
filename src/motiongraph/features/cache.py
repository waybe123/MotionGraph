"""Hash-keyed feature caching using safe safetensors + JSON metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from motiongraph.types import FeatureBundle


class FeatureCache:
    """Disk cache for extracted features keyed by source video and configuration hashes."""

    def __init__(self, cache_dir: str | Path = ".motiongraph_cache/features") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_source_hash(video_path: str | Path) -> str:
        p = Path(video_path)
        stat = p.stat()
        h = hashlib.sha256()
        h.update(str(p.resolve()).encode("utf-8"))
        h.update(str(stat.st_size).encode("utf-8"))
        h.update(str(stat.st_mtime_ns).encode("utf-8"))
        with p.open("rb") as f:
            h.update(f.read(65536))
        return h.hexdigest()[:24]

    @staticmethod
    def compute_config_hash(config: dict[str, Any]) -> str:
        payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def make_key(self, video_path: str | Path, config: dict[str, Any]) -> str:
        return f"{self.compute_source_hash(video_path)}_{self.compute_config_hash(config)}"

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.cache_dir / f"{key}.safetensors", self.cache_dir / f"{key}.json"

    def get(self, key: str) -> FeatureBundle | None:
        tensor_path, meta_path = self._paths(key)
        if not tensor_path.exists() or not meta_path.exists():
            return None
        tensors = load_file(str(tensor_path))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arr = tensors["features"].numpy()
        return FeatureBundle(
            features=arr,
            feature_kind=meta["feature_kind"],
            feature_dim=int(meta["feature_dim"]),
            timestamps=list(meta["timestamps"]),
            cache_key=key,
            extra=dict(meta.get("extra", {})),
        )

    def put(self, key: str, bundle: FeatureBundle) -> FeatureBundle:
        tensor_path, meta_path = self._paths(key)
        feats = bundle.features
        tensor = (
            feats.detach().cpu().contiguous()
            if isinstance(feats, torch.Tensor)
            else torch.from_numpy(np.ascontiguousarray(feats)).float()
        )
        save_file({"features": tensor}, str(tensor_path))
        meta = {
            "feature_kind": bundle.feature_kind,
            "feature_dim": bundle.feature_dim,
            "timestamps": bundle.timestamps,
            "extra": bundle.extra,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        bundle.cache_key = key
        return bundle
