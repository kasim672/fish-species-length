"""Classical fish segmentation for clean backgrounds.

Fits a plane per colour channel to the image border (marker excluded), takes the colour distance to that
background model, thresholds it with Otsu's method and keeps the connected component with the largest
area inside the optional box. Intended for plain boards or sheets. Fails on cluttered scenes; use MobileSAM there.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from src.size.config import load_size_config


def marker_mask(shape: Tuple[int, int], corners: Optional[np.ndarray], dilate_px: int = 0) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    if corners is not None:
        cv2.fillPoly(m, [np.round(corners).astype(np.int32)], 1)
        if dilate_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
            m = cv2.dilate(m, k)
    return m.astype(bool)


def _background_distance(lab: np.ndarray, border: np.ndarray) -> np.ndarray:
    h, w = lab.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    design = np.stack([np.ones_like(xx), xx / w, yy / h], axis=-1).astype(np.float32)
    a = design[border]
    dist2 = np.zeros((h, w), np.float32)
    for c in range(3):
        coef, *_ = np.linalg.lstsq(a, lab[..., c][border], rcond=None)
        fit = design @ coef
        resid = lab[..., c] - fit
        dist2 += resid ** 2
    return np.sqrt(dist2)


def segment_classical(
    img,
    box: Optional[Sequence[float]] = None,
    exclude: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return a boolean (H, W) fish mask. `exclude` is a boolean array of pixels that are never fish (marker)."""
    cfg = load_size_config()["segmentation"]["classical"]
    rgb = np.asarray(img.convert("RGB") if isinstance(img, Image.Image) else img, np.uint8)
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    band = max(2, int(round(cfg["border_fraction"] * min(h, w))))
    border = np.zeros((h, w), bool)
    border[:band, :] = border[-band:, :] = border[:, :band] = border[:, -band:] = True
    if exclude is None:
        exclude = np.zeros((h, w), bool)
    border &= ~exclude
    if border.sum() < 100:
        raise ValueError("not enough background pixels at the image border to model the background")
    dist = _background_distance(lab, border)
    dist[exclude] = 0.0
    d8 = np.clip(dist * (255.0 / max(float(dist.max()), 1e-6)), 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(cv2.GaussianBlur(d8, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = cv2.GaussianBlur(d8, (5, 5), 0) > thr
    if box is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        keep = np.zeros_like(fg)
        keep[max(y0, 0):max(y1, 0) + 1, max(x0, 0):max(x1, 0) + 1] = True
        fg &= keep
    k = int(cfg["open_close_kernel_px"])
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, kern)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kern).astype(bool)
    fg &= ~exclude
    labels, n = ndi.label(fg)
    if n == 0:
        return np.zeros((h, w), bool)
    sizes = ndi.sum(fg, labels, index=np.arange(1, n + 1))
    best = int(np.argmax(sizes)) + 1
    if sizes[best - 1] < cfg["min_area_fraction"] * h * w:
        return np.zeros((h, w), bool)
    return ndi.binary_fill_holes(labels == best)
