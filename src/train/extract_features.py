"""Extract frozen features once per backbone and dataset split.

    python -m src.train.extract_features --config configs/species.yaml --backbone bioclip \\
        --split train test [--perturb gaussian_blur 3 | --perturb-all] [--overwrite] [--no-cache]

Run on the GPU under the lock, for example:
    flock -w 1200 /tmp/s2_gpu.lock -c '.venv/bin/python -m src.train.extract_features ...'
Output: <features_dir>/<backbone>/<dataset>_<split>[_<perturbation>_s<severity>].npz

Crops come from the decode-once crop cache when it is complete for the split (build it with
``python -m src.data.crop_cache build``), otherwise from the tray pictures. An output file that exists and is
complete (row count equal to the split size, no NaN) is skipped unless ``--overwrite`` is given.
``--perturb-all`` computes every perturbation family and severity of the configuration for the test split
in one process, loading the model once and the clean crops once.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from src.common.io import load_features, load_yaml, save_features
from src.common.seeding import set_seed
from src.species.backbones import extract_batch, load_backbone


def feature_path(features_dir, backbone, dataset, split, perturb=None) -> Path:
    tag = f"_{perturb[0]}_s{perturb[1]}" if perturb else ""
    return Path(features_dir) / backbone / f"{dataset}_{split}{tag}.npz"


def features_complete(path, expected_rows: int | None = None) -> bool:
    """True when ``path`` is a readable feature file with the expected number of rows and only finite values."""
    p = Path(path)
    if not p.is_file():
        return False
    try:
        X, y, meta = load_features(p)
    except Exception:  # truncated or corrupt archive
        return False
    n = len(X)
    if X.ndim != 2 or n == 0 or len(y) != n or any(len(v) != n for v in meta.values()):
        return False
    if expected_rows is not None and n != expected_rows:
        return False
    return bool(np.isfinite(X).all())


def save_features_atomic(path, X, y, meta) -> None:
    """Write to a temporary file in the same folder and rename, so an interrupted run leaves no partial file."""
    p = Path(path)
    tmp = p.with_name(p.stem + ".partial.npz")
    save_features(tmp, X, y, meta)
    os.replace(tmp, p)


def _featurize(bb, images, batch_size=64, amp=False):
    """Features of an iterable of PIL images, in batches of ``batch_size`` in the given order."""
    feats, batch = [], []
    for img in images:
        batch.append(bb.transform(img))
        if len(batch) == batch_size:
            feats.append(extract_batch(bb, torch.stack(batch), amp=amp).numpy())
            batch.clear()
    if batch:
        feats.append(extract_batch(bb, torch.stack(batch), amp=amp).numpy())
    return np.concatenate(feats)


def _perturbed(images, perturb, seed):
    from src.robustness import apply_perturbation

    for img in images:
        yield apply_perturbation(img, perturb[0], int(perturb[1]), seed) if perturb is not None else img


def extract_dataset(bb, ds, batch_size=64, amp=False, perturb=None, seed=0):
    """Return (features, labels, meta arrays) for a dataset of (PIL image, label, meta)."""
    labels, ids, settings = [], [], []

    def images():
        for i in range(len(ds)):
            img, label, meta = ds[i]
            labels.append(int(label))
            ids.append(str(meta.get("image_id", i)))
            settings.append(str(meta.get("setting", "")))
            yield img

    X = _featurize(bb, _perturbed(images(), perturb, seed), batch_size, amp)
    return X, np.asarray(labels), {"image_id": np.asarray(ids), "setting": np.asarray(settings)}


def load_clean(ds):
    """Clean crops of a dataset held in memory, with labels and metadata arrays."""
    images, labels, ids, settings = [], [], [], []
    for i in range(len(ds)):
        img, label, meta = ds[i]
        images.append(img)
        labels.append(int(label))
        ids.append(str(meta.get("image_id", i)))
        settings.append(str(meta.get("setting", "")))
    return images, np.asarray(labels), {"image_id": np.asarray(ids), "setting": np.asarray(settings)}


def extract_perturbation_grid(bb, images, labels, meta, runs, out_path, batch_size=64, amp=False, seed=0,
                              overwrite=False, expected_rows=None, log=print):
    """Features of the same clean crops under each (family, severity) in ``runs``; model and crops are reused.

    ``out_path(run)`` gives the output file of a run. Complete files are skipped unless ``overwrite``.
    Returns the list of files written.
    """
    written = []
    for run in runs:
        out = out_path(run)
        if not overwrite and features_complete(out, expected_rows):
            log(f"skip {out} (complete)")
            continue
        X = _featurize(bb, _perturbed(images, run, seed), batch_size, amp)
        save_features_atomic(out, X, labels, meta)
        written.append(out)
        log(f"saved {out} {X.shape}")
    return written


def _dataset(cfg, split, use_cache):
    from src.data.crop_cache import cache_dir, is_complete
    from src.data.registry import _root, get_dataset

    root = cfg.get("root", "data")
    plain = get_dataset(cfg["dataset"], split, root=root)
    if use_cache and is_complete(cache_dir(_root(root), cfg["dataset"], plain.margin, split),
                                 [r["annotation_id"] for r in plain.records]):
        return get_dataset(cfg["dataset"], split, root=root, crop_cache=True), True
    return plain, False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/species.yaml")
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--split", nargs="+", required=True)
    ap.add_argument("--perturb", nargs=2, metavar=("NAME", "SEVERITY"), default=None)
    ap.add_argument("--perturb-all", action="store_true", help="every family and severity of the config, one process")
    ap.add_argument("--overwrite", action="store_true", help="recompute files that already exist and are complete")
    ap.add_argument("--no-cache", action="store_true", help="read the tray pictures instead of the crop cache")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    if a.perturb and a.perturb_all:
        ap.error("use either --perturb or --perturb-all")
    cfg = load_yaml(a.config)
    set_seed(cfg.get("seed", 0))
    from src.data.registry import split_size

    root, name = cfg.get("root", "data"), cfg["dataset"]
    todo = []  # (split, perturb or None)
    pcfg = cfg["perturbation"]
    for split in a.split:
        if a.perturb_all:
            todo += [(split, (n, int(s))) for n in pcfg["names"] for s in pcfg["severities"]]
        else:
            todo.append((split, (a.perturb[0], int(a.perturb[1])) if a.perturb else None))
    pending = [(s, p) for s, p in todo
               if a.overwrite or not features_complete(feature_path(cfg["features_dir"], a.backbone, name, s, p),
                                                       split_size(name, s, root))]
    for s, p in todo:
        if (s, p) not in pending:
            print(f"skip {feature_path(cfg['features_dir'], a.backbone, name, s, p)} (complete)")
    if not pending:
        return 0
    bb = load_backbone(a.backbone, a.device, cfg["resize_mode"])
    for split in dict.fromkeys(s for s, _ in pending):
        ds, cached = _dataset(cfg, split, not a.no_cache)
        print(f"{name} {split}: {len(ds)} crops, {'crop cache' if cached else 'tray pictures (no complete cache)'}")
        runs = [p for s, p in pending if s == split]
        if len(runs) > 1 or (runs and runs[0] is not None and a.perturb_all):
            images, labels, meta = load_clean(ds)
            extract_perturbation_grid(bb, images, labels, meta, runs,
                                      lambda r, s=split: feature_path(cfg["features_dir"], a.backbone, name, s, r),
                                      cfg["batch_size"], cfg["amp"], pcfg["seed"], True, len(ds))
            continue
        for p in runs:
            X, y, meta = extract_dataset(bb, ds, cfg["batch_size"], cfg["amp"], p, pcfg["seed"])
            out = feature_path(cfg["features_dir"], a.backbone, name, split, p)
            save_features_atomic(out, X, y, meta)
            print(f"saved {out} {X.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
