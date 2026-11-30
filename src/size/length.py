"""Fish length from a binary mask and a pixel-to-cm scale."""
from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from src.size.config import load_size_config
from src.size.scale import detect_aruco, px_per_cm_from_marker
from src.size.segment_classical import marker_mask, segment_classical


def _largest_contour_points(mask: np.ndarray) -> np.ndarray:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)


def mask_length_px(mask: np.ndarray, method: str = "minrect") -> float:
    """Longest axis of a mask in pixels, measured between pixel centres.

    minrect: longer side of the minimum-area rotated rectangle around the outline.
    pca: extent of the pixels projected on the first principal axis.
    feret: maximum distance between two convex-hull points.
    """
    mask = np.asarray(mask, bool)
    if not mask.any():
        raise ValueError("mask is empty")
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    if method == "minrect":
        (_, _), (rw, rh), _ = cv2.minAreaRect(_largest_contour_points(mask))
        return float(max(rw, rh))
    if method == "pca":
        c = pts - pts.mean(axis=0)
        _, vecs = np.linalg.eigh(np.cov(c.T)) if len(pts) > 2 else (None, np.eye(2))
        proj = c @ vecs[:, -1]
        return float(proj.max() - proj.min())
    if method == "feret":
        hull = cv2.convexHull(pts).reshape(-1, 2)
        d = np.linalg.norm(hull[:, None, :] - hull[None, :, :], axis=-1)
        return float(d.max())
    raise ValueError(f"unknown length method {method!r}")


def skeleton_length_px(mask: np.ndarray) -> float:
    """Length of the longest path along the morphological skeleton, in pixels.

    It follows body curvature, which the straight longest axis does not. It is not a snout-to-fork-notch
    measurement. On the synthetic renders it is not a bound of the true length.
    """
    sk = skeletonize(np.asarray(mask, bool))
    ys, xs = np.nonzero(sk)
    n = len(ys)
    if n < 2:
        return 0.0
    index = -np.ones(sk.shape, np.int64)
    index[ys, xs] = np.arange(n)
    rows, cols, wts = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 < sk.shape[0]) & (x2 >= 0) & (x2 < sk.shape[1])
        j = np.where(ok, index[np.clip(y2, 0, sk.shape[0] - 1), np.clip(x2, 0, sk.shape[1] - 1)], -1)
        sel = ok & (j >= 0)
        rows.append(np.nonzero(sel)[0]); cols.append(j[sel]); wts.append(np.full(sel.sum(), np.hypot(dy, dx)))
    r, c, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(wts)
    g = coo_matrix((w, (r, c)), shape=(n, n)).tocsr()
    d0 = dijkstra(g, directed=False, indices=0)
    d0[~np.isfinite(d0)] = -1
    a = int(np.argmax(d0))
    d1 = dijkstra(g, directed=False, indices=a)
    d1[~np.isfinite(d1)] = -1
    return float(d1.max())


def estimate_length(
    img,
    box: Optional[Sequence[float]] = None,
    point: Optional[Sequence[float]] = None,
    px_per_cm: Optional[float] = None,
    segmenter=None,
    length_method: Optional[str] = None,
    marker_mm: Optional[float] = None,
) -> dict:
    """Estimate fish length in cm.

    Scale: `px_per_cm` if given, else an ArUco DICT_4X4_50 marker in the image, else ValueError.
    Segmentation: classical (segmenter None or 'classical') or any object with
    segment(img, box=None, point=None) -> bool mask (for example MobileSamSegmenter).
    Returns length_cm, length_px, px_per_cm, scale_source, mask, skeleton_cm, method.
    """
    cfg = load_size_config()
    pil = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
    pil = pil.convert("RGB")
    w, h = pil.size
    det = detect_aruco(pil)
    if px_per_cm is not None:
        scale, source = float(px_per_cm), "given"
    elif det is not None:
        scale, source = px_per_cm_from_marker(det, marker_mm), "aruco"
    else:
        raise ValueError("no scale: pass px_per_cm or include an ArUco DICT_4X4_50 marker in the image")
    if scale <= 0:
        raise ValueError("px_per_cm must be positive")
    excl = marker_mask((h, w), None if det is None else det["corners"], cfg["segmentation"]["classical"]["marker_dilate_px"])
    if segmenter is None or segmenter == "classical":
        mask = segment_classical(pil, box=box, exclude=excl)
        seg_name = "classical"
    else:
        mask = np.asarray(segmenter.segment(pil, box=box, point=point), bool) & ~excl
        seg_name = type(segmenter).__name__
    if not mask.any():
        raise ValueError("segmentation returned an empty mask")
    method = length_method or cfg["length"]["default_method"]
    length_px = mask_length_px(mask, method)
    return {
        "length_cm": length_px / scale,
        "length_px": length_px,
        "px_per_cm": scale,
        "scale_source": source,
        "mask": mask,
        "skeleton_cm": skeleton_length_px(mask) / scale,
        "method": f"{seg_name}+{method}",
    }
