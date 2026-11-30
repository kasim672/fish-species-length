"""Small I/O helpers: JSON, YAML, feature archives."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _jsonable(o: Any):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def save_json(obj: Any, path) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_jsonable)
        f.write("\n")


def load_json(path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_yaml(path) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_features(path, feats: np.ndarray, labels: np.ndarray, meta: Dict[str, np.ndarray]) -> None:
    """Save a feature archive (.npz). Meta values are arrays of equal length to feats."""
    p = Path(path)
    ensure_dir(p.parent)
    np.savez(p, feats=feats.astype(np.float32), labels=np.asarray(labels, dtype=np.int64),
             **{f"meta_{k}": np.asarray(v) for k, v in meta.items()})


def load_features(path):
    """Return (feats, labels, meta dict)."""
    with np.load(path, allow_pickle=False) as z:
        meta = {k[5:]: z[k] for k in z.files if k.startswith("meta_")}
        return z["feats"], z["labels"], meta
