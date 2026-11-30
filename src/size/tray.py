"""Length measurement on tray pictures from registry metadata.

The tray dataset gives a length label in cm (``length_cm``) for part of the fish, derived by its authors from a
tray homography. It does not give the pixel-to-cm factor, so ``px_per_cm`` is None in the registry metadata.
This module therefore reports, for every fish with a label,

* ``length_px``: longest axis of the segmented mask (box prompt taken from the annotation),
* ``implied_px_per_cm``: ``length_px / length_cm``, the scale the label implies for that fish,
* ``length_cm_est``: ``length_px / px_per_cm`` only when the metadata holds a ``px_per_cm``.

Within one picture the implied scale should be nearly constant (one tray, one homography). Its spread is a
consistency check of segmentation and label together. It is not an accuracy figure.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from src.size.length import mask_length_px


def xywh_to_xyxy(bbox) -> list[float]:
    x, y, w, h = bbox
    return [float(x), float(y), float(x + w), float(y + h)]


def measure_tray(image, metas: Iterable[dict], segmenter, method: str = "minrect", labelled_only: bool = True) -> list[dict]:
    """Measure the fish of one tray picture. ``metas`` are registry metadata dicts of that picture."""
    metas = [m for m in metas if (m.get("length_cm") is not None or not labelled_only)]
    if not metas:
        return []
    masks = segmenter.segment_boxes(image, [xywh_to_xyxy(m["bbox"]) for m in metas])
    rows = []
    for m, mask in zip(metas, masks):
        if not mask.any():
            continue
        px = mask_length_px(mask, method)
        scale: Optional[float] = m.get("px_per_cm")
        cm = m.get("length_cm")
        rows.append({
            "image_id": m.get("image_id"), "species": m.get("species"), "length_cm_label": cm,
            "length_px": px, "px_per_cm": scale,
            "length_cm_est": None if not scale else px / scale,
            "implied_px_per_cm": None if not cm else px / cm,
        })
    return rows


def implied_scale_spread(rows: list[dict]) -> dict:
    """Median and coefficient of variation of the implied px_per_cm over one picture."""
    v = np.array([r["implied_px_per_cm"] for r in rows if r.get("implied_px_per_cm")], float)
    if v.size == 0:
        return {"n": 0, "median": None, "cv": None}
    return {"n": int(v.size), "median": float(np.median(v)), "cv": float(v.std() / v.mean())}
