"""Render synthetic fish images with known length and an ArUco marker.

Usage: python scripts/render_synthetic_fish.py --out data/synthetic_fish --n 50 --seed0 0
Writes <out>/img_XXXX.png, <out>/mask_XXXX.png and <out>/annotations.csv
(columns: image_id, length_cm, px_per_cm, angle_deg, marker_side_px).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.size.synthetic import render_fish  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_fish")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--no-marker", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "annotations.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "length_cm", "px_per_cm", "angle_deg", "marker_side_px"])
        for i in range(a.seed0, a.seed0 + a.n):
            r = render_fish(i, with_marker=not a.no_marker)
            iid = f"img_{i:04d}"
            r["image"].save(out / f"{iid}.png")
            Image.fromarray(r["mask"].astype(np.uint8) * 255).save(out / f"mask_{iid[4:]}.png")
            w.writerow([iid, f"{r['length_cm']:.3f}", f"{r['px_per_cm']:.4f}", f"{r['angle_deg']:.2f}", r["marker_side_px"]])
    print(f"wrote {a.n} images to {out}")


if __name__ == "__main__":
    main()
