"""Measure the CPU-side input cost: read and crop N tray instances from the zip archives (no GPU, no model).

Usage: python scripts/measure_input_cost.py --n 200 --out results/benchmarks/input_cost.json
Times (a) opening the tray picture from the archive and cropping the fish box, and (b) the same plus the
224 px pad-to-square resize and normalisation used by the backbones. One process, no worker pool.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.registry import get_dataset  # noqa: E402
from src.species.backbones import build_transform  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ds = get_dataset("deepfish_market", a.split, "data")
    idx = np.random.default_rng(a.seed).choice(len(ds), size=min(a.n, len(ds)), replace=False)
    tf = build_transform((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), 224, "pad")
    t0 = time.perf_counter()
    crops = [ds[int(i)][0] for i in idx]
    t_read = time.perf_counter() - t0
    t0 = time.perf_counter()
    for c in crops:
        tf(c)
    t_tf = time.perf_counter() - t0
    n = len(idx)
    res = {"n": n, "split": a.split, "seed": a.seed, "read_crop_s_total": round(t_read, 3),
           "read_crop_ms_per_instance": round(1000 * t_read / n, 2),
           "resize_normalise_ms_per_instance": round(1000 * t_tf / n, 2),
           "total_ms_per_instance": round(1000 * (t_read + t_tf) / n, 2),
           "workers": 1, "python": platform.python_version(),
           "note": "single process; archive pages may be in the OS page cache; no GPU"}
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
