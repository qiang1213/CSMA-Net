import hashlib
import os
import warnings
from pathlib import Path
from typing import Callable, Dict, Optional

import torch


class FeatureCache:
    """Small torch-file cache for frozen CLIP video features."""

    def __init__(self, cache_dir: Optional[str]):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.readonly = os.environ.get("HIGHWAY_FEATURE_CACHE_READONLY") == "1"
        self._last_key = None
        self._last_features = None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_or_compute(self, key_parts: Dict[str, object], compute_fn: Callable[[], Dict[str, object]]) -> Dict[str, object]:
        if self.cache_dir is None:
            return compute_fn()
        cache_path = self.cache_dir / f"{self._key(key_parts)}.pt"
        if self.readonly and cache_path == self._last_key:
            return self._last_features
        if cache_path.exists():
            try:
                features = torch.load(cache_path, map_location="cpu")
            except Exception as error:
                if not self.readonly:
                    raise
                warnings.warn(f"Ignoring unreadable cache entry {cache_path}: {error}")
            else:
                if self.readonly:
                    self._last_key, self._last_features = cache_path, features
                return features
        features = compute_fn()
        if self.readonly:
            self._last_key, self._last_features = cache_path, features
        else:
            torch.save(features, cache_path)
        return features

    @staticmethod
    def _key(key_parts: Dict[str, object]) -> str:
        text = "|".join(f"{name}={key_parts[name]}" for name in sorted(key_parts))
        return hashlib.sha1(text.encode("utf-8")).hexdigest()
