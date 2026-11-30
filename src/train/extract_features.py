"""Extract frozen features once per backbone and dataset split.

    python -m src.train.extract_features --config configs/species.yaml --backbone bioclip \
        --split train [--perturb gaussian_blur 3]

Run on the GPU under the lock, for example:
    flock -w 1200 /tmp/s2_gpu.lock -c '.venv/bin/python -m src.train.extract_features ...'
Output: <features_dir>/<backbone>/<dataset>_<split>[_<perturbation>_s<severity>].npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.common.io import load_yaml, save_features
from src.common.seeding import set_seed
from src.species.backbones import extract_batch, load_backbone


def feature_path(features_dir, backbone, dataset, split, perturb=None) -> Path:
    tag = f"_{perturb[0]}_s{perturb[1]}" if perturb else ""
    return Path(features_dir) / backbone / f"{dataset}_{split}{tag}.npz"


def extract_dataset(bb, ds, batch_size=64, amp=False, perturb=None, seed=0):
    """Return (features, labels, meta arrays) for a dataset of (PIL image, label, meta)."""
    feats, labels, ids, settings = [], [], [], []
    batch = []

    def flush():
        if batch:
            feats.append(extract_batch(bb, torch.stack(batch), amp=amp).numpy())
            batch.clear()

    for i in range(len(ds)):
        img, label, meta = ds[i]
        if perturb is not None:
            from src.robustness import apply_perturbation

            img = apply_perturbation(img, perturb[0], int(perturb[1]), seed)
        batch.append(bb.transform(img))
        labels.append(int(label))
        ids.append(str(meta.get("image_id", i)))
        settings.append(str(meta.get("setting", "")))
        if len(batch) == batch_size:
            flush()
    flush()
    return np.concatenate(feats), np.asarray(labels), {"image_id": np.asarray(ids), "setting": np.asarray(settings)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/species.yaml")
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--perturb", nargs=2, metavar=("NAME", "SEVERITY"), default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    set_seed(cfg.get("seed", 0))
    from src.data.registry import get_dataset

    ds = get_dataset(cfg["dataset"], a.split, root=cfg.get("root", "data"))
    bb = load_backbone(a.backbone, a.device, cfg["resize_mode"])
    perturb = (a.perturb[0], int(a.perturb[1])) if a.perturb else None
    X, y, meta = extract_dataset(bb, ds, cfg["batch_size"], cfg["amp"], perturb, cfg["perturbation"]["seed"])
    out = feature_path(cfg["features_dir"], a.backbone, cfg["dataset"], a.split, perturb)
    save_features(out, X, y, meta)
    print(f"saved {out} {X.shape}")


if __name__ == "__main__":
    main()
