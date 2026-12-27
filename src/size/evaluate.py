"""Evaluation of the length estimate in three modes.

    python -m src.size.evaluate synthetic --n 50 --out results/length/synthetic.json
    python -m src.size.evaluate tray --split test --out results/length/tray_test.json
    python -m src.size.evaluate field --metadata field/metadata.csv --images field/images --out results/length/field.json

synthetic  Renders with known scale and length. Reports MAE in cm and MAPE of the full pipeline, and the mask step
           (true scale given) and the scale step (marker against true scale) separately.
tray       DeepFish market pictures. They carry a length label in cm but no pixel scale, so cm error against truth is
           not computable. The measurement step is scored independently of absolute scale: for each labelled fish the
           scale of its picture is fitted on the other labelled fish of the same picture (leave one fish out) and the
           fish is predicted with it. The rank correlation between mask length (px) and label (cm) is reported
           pooled and within pictures.
field      A folder of pictures with a metadata.csv in the field-protocol schema (docs/field_protocol.md), ArUco marker
           in the picture, ground-truth total length in mm.

All error functions work on plain arrays and are tested without images.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
from scipy.stats import spearmanr

from src.common.io import save_json

# ---------------------------------------------------------------- error metrics


def length_errors(pred_cm: Sequence[float], true_cm: Sequence[float]) -> dict:
    """MAE (cm), MAPE, maximum relative error, signed bias (cm) and RMSE (cm). Relative errors use the true length."""
    p, t = np.asarray(pred_cm, float), np.asarray(true_cm, float)
    if p.shape != t.shape:
        raise ValueError("pred and true must have the same shape")
    if p.size == 0:
        return {"n": 0, "mae_cm": None, "mape": None, "max_rel_error": None, "bias_cm": None, "rmse_cm": None}
    if np.any(t <= 0):
        raise ValueError("true lengths must be positive")
    e = p - t
    rel = np.abs(e) / t
    return {"n": int(p.size), "mae_cm": float(np.abs(e).mean()), "mape": float(rel.mean()),
            "max_rel_error": float(rel.max()), "bias_cm": float(e.mean()), "rmse_cm": float(np.sqrt((e ** 2).mean()))}


def loo_scale_predictions(rows: Iterable[dict]) -> list[dict]:
    """Leave-one-fish-out prediction inside each picture.

    ``rows`` need ``picture``, ``length_px`` and ``length_cm_label``. For fish i of a picture with at least two
    labelled fish, the scale is the median of ``length_px / length_cm_label`` over the other fish of that picture,
    and the prediction is ``length_px_i / scale``. Pictures with one labelled fish give no prediction.
    """
    by_pic: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("length_px") and r.get("length_cm_label"):
            by_pic[r["picture"]].append(r)
    out = []
    for pic, items in by_pic.items():
        if len(items) < 2:
            continue
        ratios = np.array([it["length_px"] / it["length_cm_label"] for it in items])
        for i, it in enumerate(items):
            scale = float(np.median(np.delete(ratios, i)))
            out.append({"picture": pic, "length_px": it["length_px"], "length_cm_label": it["length_cm_label"],
                        "scale_px_per_cm": scale, "length_cm_pred": it["length_px"] / scale})
    return out


def _spearman(x, y) -> Optional[float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y)[0])


def rank_correlations(rows: Iterable[dict], min_fish: int = 3) -> dict:
    """Spearman correlation of mask length (px) with the label (cm): pooled over all fish, and within pictures.

    The pooled value mixes pictures with different pixel scales. The within-picture values do not depend on the
    scale and are summarised by their mean and median over pictures with at least ``min_fish`` labelled fish.
    """
    rows = [r for r in rows if r.get("length_px") and r.get("length_cm_label")]
    by_pic: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_pic[r["picture"]].append(r)
    within = [v for items in by_pic.values() if len(items) >= min_fish
              for v in [_spearman([i["length_px"] for i in items], [i["length_cm_label"] for i in items])] if v is not None]
    return {"pooled_spearman": _spearman([r["length_px"] for r in rows], [r["length_cm_label"] for r in rows]),
            "within_picture_mean": float(np.mean(within)) if within else None,
            "within_picture_median": float(np.median(within)) if within else None,
            "pictures_used": len(within), "min_fish_per_picture": min_fish}


def cluster_bootstrap_mape(preds: Sequence[dict], n_boot: int = 1000, seed: int = 0) -> Optional[list[float]]:
    """95% percentile interval of the MAPE, resampling pictures (not fish)."""
    pics = sorted({p["picture"] for p in preds})
    if len(pics) < 2:
        return None
    groups = {k: [abs(p["length_cm_pred"] - p["length_cm_label"]) / p["length_cm_label"] for p in preds if p["picture"] == k]
              for k in pics}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(pics), len(pics))
        vals.append(float(np.mean(np.concatenate([groups[pics[i]] for i in pick]))))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


TRAY_MEANING = (
    "Scale-free consistency check. The scale of each picture is fitted on the other labelled fish of the same "
    "picture, so an error of the labels' own scale, or a constant ratio between the label definition and the mask "
    "longest axis, is absorbed and not measured. The labels are homography estimates, not ruler measurements, and "
    "which of the four annotated measurements the label holds is UNVERIFIED. The result shows whether mask length "
    "varies with the label length inside one picture. It is not an error in cm against true length."
)


def evaluate_tray_rows(rows: Sequence[dict], n_boot: int = 1000) -> dict:
    """Scale-free scores from rows of ``src.size.tray.measure_tray`` (each row needs a ``picture`` key)."""
    preds = loo_scale_predictions(rows)
    err = length_errors([p["length_cm_pred"] for p in preds], [p["length_cm_label"] for p in preds])
    return {"mode": "tray", "n_rows": len(rows), "loo": err, "loo_mape_ci95_over_pictures": cluster_bootstrap_mape(preds, n_boot),
            "rank_correlation": rank_correlations(rows), "what_this_measures": TRAY_MEANING}


# ---------------------------------------------------------------- synthetic


def evaluate_synthetic(n: int = 50, seed0: int = 0, segmenter: str = "classical", device: str = "cpu") -> dict:
    """Render ``n`` fish with a marker and run the full pipeline. Failures are counted, not hidden."""
    from src.size.length import estimate_length, mask_length_px
    from src.size.scale import detect_aruco, px_per_cm_from_marker
    from src.size.synthetic import render_fish

    seg = None
    if segmenter == "mobile_sam":
        from src.size.segment_sam import MobileSamSegmenter
        seg = MobileSamSegmenter(device)
    elif segmenter != "classical":
        raise ValueError(f"unknown segmenter {segmenter!r}")
    full_pred, full_true, mask_pred, mask_true, scale_pred, scale_true = [], [], [], [], [], []
    mask_px = []
    failures = {"no_marker": 0, "other": 0}
    for i in range(seed0, seed0 + n):
        r = render_fish(i)
        det = detect_aruco(r["image"])
        if det is None:
            failures["no_marker"] += 1
            continue
        scale_pred.append(px_per_cm_from_marker(det)); scale_true.append(r["px_per_cm"])
        box = None
        if seg is not None:
            ys, xs = np.nonzero(r["mask"])
            box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        try:
            out = estimate_length(r["image"], box=box, segmenter=seg)
            full_pred.append(out["length_cm"]); full_true.append(r["length_cm"])
            mask_pred.append(mask_length_px(out["mask"]) / r["px_per_cm"]); mask_true.append(r["length_cm"])
            mask_px.append(mask_length_px(out["mask"]))
        except (ValueError, RuntimeError):
            failures["other"] += 1
    return {"mode": "synthetic", "segmenter": segmenter, "n_requested": n, "seed0": seed0, "failures": failures,
            "failure_rate": (failures["no_marker"] + failures["other"]) / n,
            "full_pipeline": length_errors(full_pred, full_true),
            # H5 comparison arm without a scale reference: one fixed scale for every render (the median true scale
            # over the evaluated renders, i.e. the best single value; this favours the no-reference arm).
            "no_reference_fixed_scale": (length_errors([m / float(np.median(scale_true)) for m in mask_px], mask_true)
                                         if mask_px else None),
            "no_reference_scale_px_per_cm": float(np.median(scale_true)) if scale_true else None,
            "mask_step_true_scale": length_errors(mask_pred, mask_true),
            "scale_step_px_per_cm": {k.replace("_cm", "_px_per_cm"): v for k, v in length_errors(scale_pred, scale_true).items()},
            "what_this_measures": "Renders with a plain background, a flat marker in the fish plane and known length. "
                                  "They are easy cases and do not predict accuracy on real pictures."}


# ---------------------------------------------------------------- field


def _marker_mm(row: dict) -> Optional[float]:
    v = row.get("marker_side_mm_measured")
    return float(v) if v not in (None, "") else None


def evaluate_field(metadata_csv: str | Path, images_dir: str | Path, group_by: Sequence[str] = ("setting",),
                   segmenter: str = "classical") -> dict:
    """Score images with an ArUco marker against ``length_total_mm`` (field-protocol schema)."""
    from PIL import Image

    from src.size.length import estimate_length

    if segmenter != "classical":
        raise ValueError("field mode without boxes supports the classical segmenter only")
    with open(metadata_csv, newline="", encoding="utf-8") as f:
        meta = list(csv.DictReader(f))
    need = {"image_id", "length_total_mm", "scale_reference", *group_by}
    missing = need - set(meta[0].keys()) if meta else need
    if missing:
        raise ValueError(f"metadata.csv lacks columns: {sorted(missing)}")
    images_dir = Path(images_dir)
    rows, skipped = [], defaultdict(int)
    for m in meta:
        if m["scale_reference"] != "aruco":
            skipped["scale_reference_not_aruco"] += 1
            continue
        path = next((p for ext in (".jpg", ".jpeg", ".png") if (p := images_dir / f"{m['image_id']}{ext}").exists()), None)
        if path is None:
            skipped["image_missing"] += 1
            continue
        try:
            out = estimate_length(Image.open(path).convert("RGB"), segmenter=None, marker_mm=_marker_mm(m))
        except ValueError:
            skipped["no_marker_or_empty_mask"] += 1
            continue
        rows.append({"pred": out["length_cm"], "true": float(m["length_total_mm"]) / 10.0,
                     **{g: m[g] for g in group_by}})
    res = {"mode": "field", "n_metadata_rows": len(meta), "skipped": dict(skipped),
           "overall": length_errors([r["pred"] for r in rows], [r["true"] for r in rows]), "by_group": {}}
    for g in group_by:
        levels = sorted({r[g] for r in rows})
        res["by_group"][g] = {lv: length_errors([r["pred"] for r in rows if r[g] == lv], [r["true"] for r in rows if r[g] == lv])
                              for lv in levels}
    res["what_this_measures"] = ("Error of marker scale plus mask length against the measuring-board total length. "
                                 "Longest mask axis is not total length when the body is curved.")
    return res


# ---------------------------------------------------------------- tray (data access)


def run_tray(split: str, segmenter: str, max_pictures: Optional[int], root: str = "data", device: str = "cpu") -> dict:
    from src.data.registry import get_dataset
    from src.size.tray import measure_tray

    ds = get_dataset("deepfish_market", split, root, crop=False)
    by_pic: dict[str, list[dict]] = defaultdict(list)
    for r in ds.records:
        if r["length_cm"] is not None:
            by_pic[r["file_name"]].append(ds._meta(r))
    pics = sorted(p for p, v in by_pic.items() if len(v) >= 2)
    if max_pictures:
        pics = pics[:max_pictures]
    if segmenter != "mobile_sam":
        raise ValueError("tray mode uses annotated boxes and needs mobile_sam")
    from src.size.segment_sam import MobileSamSegmenter
    seg = MobileSamSegmenter(device)
    rows = []
    for pic in pics:
        for r in measure_tray(ds.store.open(pic), by_pic[pic], seg):
            rows.append({**r, "picture": pic})
    out = evaluate_tray_rows(rows)
    out.update({"split": split, "pictures": len(pics), "segmenter": segmenter})
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("--n", type=int, default=50)
    s.add_argument("--seed0", type=int, default=0)
    s.add_argument("--segmenter", default="classical", choices=["classical", "mobile_sam"])
    s.add_argument("--device", default="cpu", help="device of MobileSAM (cpu or cuda)")
    t = sub.add_parser("tray")
    t.add_argument("--split", default="test", choices=["train", "val", "test"])
    t.add_argument("--max-pictures", type=int, default=None)
    t.add_argument("--root", default="data")
    t.add_argument("--device", default="cpu", help="device of MobileSAM (cpu or cuda)")
    f = sub.add_parser("field")
    f.add_argument("--metadata", required=True)
    f.add_argument("--images", required=True)
    f.add_argument("--group-by", nargs="*", default=["setting"])
    for p in (s, t, f):
        p.add_argument("--out", default=None, help="write the result as JSON")
    a = ap.parse_args(argv)
    if a.mode == "synthetic":
        res = evaluate_synthetic(a.n, a.seed0, a.segmenter, a.device)
    elif a.mode == "tray":
        res = run_tray(a.split, "mobile_sam", a.max_pictures, a.root, a.device)
    else:
        res = evaluate_field(a.metadata, a.images, a.group_by)
    print(json.dumps(res, indent=2, default=str))
    if a.out:
        save_json(res, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
