#!/usr/bin/env python
"""Figures from the data and from deterministic code only. Writes PNG files to figures/.

    python scripts/make_figures.py [--only species_counts crop_grid tray_boxes length_distribution perturbation_grid synthetic_length]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.data import deepfish_market as dm  # noqa: E402
from src.data.registry import get_dataset  # noqa: E402
from src.data.zipstore import ZipImageStore  # noqa: E402

OUT = REPO / "figures"
RAW = REPO / "data" / "raw" / "deepfish_market"
SPLIT = json.loads((REPO / "data" / "splits" / "deepfish_market_split.json").read_text()) if (REPO / "data" / "splits" / "deepfish_market_split.json").exists() else None
COLOURS = {"train": "#1b6ca8", "val": "#e08a1e", "test": "#3a9d5d", "not used": "#9a9a9a"}
DPI = 150


def _present_records():
    names = ZipImageStore(RAW).names()
    return [r for r in dm.load_records(RAW) if r["file_name"] in names]


def _short(name: str) -> str:
    g, s = name.split(" ", 1) if " " in name else (name, "")
    return f"{g[0]}. {s}"


def species_counts():
    recs = [r for r in _present_records() if r["species"] != "Sepia officinalis"]
    split_of = {a: p for p, ids in SPLIT["annotation_ids"].items() for a in ids}
    total = Counter(r["species"] for r in recs)
    order = [s for s, _ in total.most_common()]
    per = {p: [sum(1 for r in recs if r["species"] == s and split_of.get(r["annotation_id"]) == p) for s in order]
           for p in ("train", "val", "test")}
    per["not used"] = [total[s] if s not in SPLIT["classes"] else 0 for s in order]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(order))
    w = 0.27
    for k, p in enumerate(("train", "val", "test")):
        ax.bar(x + (k - 1) * w, per[p], w, color=COLOURS[p], label=p)
    ax.bar(x, per["not used"], 0.8, color=COLOURS["not used"], label="not used (filtered out)")
    ax.set_yscale("log")
    ax.set_xticks(x, [_short(s) for s in order], rotation=70, ha="right", fontsize=8, style="italic")
    ax.set_ylabel("fish instances (log scale)")
    ax.axhline(30, color="k", lw=0.6, ls=":")
    ax.set_title(f"Fish instances per species in the downloaded picture archives ({len(recs)} instances, {len(order)} species; "
                 "Sepia officinalis excluded)", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "species_counts.png", dpi=DPI)
    plt.close(fig)


def crop_grid(n_species: int = 12):
    ds = get_dataset("deepfish_market", "all")
    recs = [r for r in _present_records() if r["species"] != "Sepia officinalis"]
    total = Counter(r["species"] for r in recs)
    species = [s for s, _ in total.most_common(n_species)]
    store = ZipImageStore(RAW)
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.2))
    for ax, s in zip(axes.ravel(), species):
        cand = sorted((r for r in recs if r["species"] == s), key=lambda r: (r["occlusion_frac"], r["annotation_id"]))
        r = cand[0]
        x, y, w, h = r["bbox"]
        img = store.open(r["file_name"]).crop((int(x), int(y), int(x + w), int(y + h)))
        ax.imshow(img)
        ax.set_title(f"{s} (n={total[s]})", fontsize=8, style="italic")
        ax.axis("off")
    fig.suptitle("One crop per species (least occluded instance of the 12 most frequent species)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "crop_grid.png", dpi=DPI)
    plt.close(fig)


def tray_boxes():
    recs = _present_records()
    by = defaultdict(list)
    for r in recs:
        by[r["file_name"]].append(r)
    pick = sorted(by, key=lambda f: (-len({r["species"] for r in by[f]}), -len(by[f]), f))[0]
    img = ZipImageStore(RAW).open(pick)
    scale = 1600 / img.width
    img = img.resize((1600, int(img.height * scale)))
    fig, ax = plt.subplots(figsize=(11, 8.3))
    ax.imshow(img)
    cmap = plt.get_cmap("tab10")
    sp = sorted({r["species"] for r in by[pick]})
    for r in by[pick]:
        x, y, w, h = [v * scale for v in r["bbox"]]
        c = cmap(sp.index(r["species"]) % 10)
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=c, lw=2))
        lab = r["species"] + (f", {r['length_cm']:.1f} cm" if r["length_cm"] is not None else "")
        ax.text(x, y - 4, lab, color="white", fontsize=7, bbox=dict(fc=c, ec="none", pad=1.0))
    ax.set_title(f"Tray picture {pick}: {len(by[pick])} annotated fish, {len(sp)} species. Length labels in cm where present.", fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "tray_boxes.png", dpi=DPI)
    plt.close(fig)


def length_distribution():
    recs = [r for r in _present_records() if r["length_cm"] is not None and r["species"] in SPLIT["classes"]]
    data = defaultdict(list)
    for r in recs:
        data[r["species"]].append(r["length_cm"])
    order = sorted(data, key=lambda s: np.median(data[s]))
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.boxplot([data[s] for s in order], vert=True, showfliers=True, flierprops=dict(ms=3))
    ax.set_xticks(range(1, len(order) + 1), [f"{_short(s)}\n(n={len(data[s])})" for s in order], rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("length label (cm)")
    ax.set_title(f"Length labels from the tray homography, per species ({len(recs)} labelled instances of the {len(SPLIT['classes'])} classes)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "length_distribution.png", dpi=DPI)
    plt.close(fig)


def perturbation_grid():
    from src.robustness import PERTURBATIONS, apply_perturbation
    recs = [r for r in _present_records() if r["species"] == "Pagrus pagrus"]
    r = sorted(recs, key=lambda r: (r["occlusion_frac"], -r["bbox"][2] * r["bbox"][3], r["annotation_id"]))[0]
    x, y, w, h = r["bbox"]
    img = ZipImageStore(RAW).open(r["file_name"]).crop((int(x), int(y), int(x + w), int(y + h)))
    img.thumbnail((256, 256))
    W, H = img.size
    yy, xx = np.mgrid[:H, :W]
    mask = ((xx - W / 2) / (W * 0.45)) ** 2 + ((yy - H / 2) / (H * 0.45)) ** 2 <= 1.0  # elliptical stand-in mask
    sev = (1, 3, 5)
    fig, axes = plt.subplots(len(PERTURBATIONS), len(sev) + 1, figsize=(7.2, 1.9 * len(PERTURBATIONS)))
    for i, p in enumerate(PERTURBATIONS):
        axes[i, 0].imshow(img)
        axes[i, 0].set_ylabel(p, fontsize=7)
        for j, s in enumerate(sev):
            axes[i, j + 1].imshow(apply_perturbation(img, p, s, 0, mask=mask))
            if i == 0:
                axes[i, j + 1].set_title(f"severity {s}", fontsize=8)
        axes[i, 0].set_xticks([]); axes[i, 0].set_yticks([])
        for a in axes[i, 1:]:
            a.axis("off")
    axes[0, 0].set_title("original", fontsize=8)
    fig.suptitle("Perturbation suite on one crop (seed 0; elliptical stand-in mask for occlusion and background replacement)", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "perturbation_grid.png", dpi=DPI)
    plt.close(fig)


def synthetic_length(n: int = 40):
    from src.size.length import estimate_length
    from src.size.synthetic import render_fish
    true, est, failed = [], [], 0
    for seed in range(n):
        r = render_fish(seed)
        try:
            out = estimate_length(r["image"], length_method="feret")
        except ValueError:
            failed += 1
            continue
        true.append(r["length_cm"]); est.append(out["length_cm"])
    true, est = np.array(true), np.array(est)
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.scatter(true, est, s=14, color=COLOURS["train"])
    lim = [true.min() * 0.95, true.max() * 1.05]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlabel("true length of the render (cm)")
    ax.set_ylabel("estimated length (cm), ArUco scale + classical mask")
    ax.set_title(f"Synthetic renders, not catch images\n{len(true)} of {n} renders measured, {failed} without a detected marker", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "synthetic_length_check.png", dpi=DPI)
    plt.close(fig)


FIGS = {"species_counts": species_counts, "crop_grid": crop_grid, "tray_boxes": tray_boxes,
        "length_distribution": length_distribution, "perturbation_grid": perturbation_grid, "synthetic_length": synthetic_length}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(FIGS))
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for k in a.only:
        FIGS[k]()
        print("wrote", k)
