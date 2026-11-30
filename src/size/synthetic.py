"""Synthetic catch images with known fish length and an ArUco marker, for testing the length pipeline.

The fish is a fixed polygon outline scaled to a sampled length. Ground-truth length is the largest distance
between two outline vertices (the Feret diameter), computed in centimetres from the rendering scale.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from src.size.config import load_size_config


def fish_outline(length: float, aspect: float) -> np.ndarray:
    """Closed outline (N, 2), x from 0 (snout) to `length` (tail tips), body height = length / aspect."""
    h = length / aspect
    t = np.linspace(0.0, 0.80, 40)
    hw = 0.5 * h * np.sin(np.pi * np.clip(t / 0.95, 0, 1)) ** 0.75
    top = np.stack([t * length, -hw], axis=1)
    bot = np.stack([t * length, hw], axis=1)[::-1]
    tail_top = np.array([[0.88 * length, -0.10 * h], [length, -0.42 * h]])
    notch = np.array([[0.93 * length, 0.0]])
    tail_bot = np.array([[length, 0.42 * h], [0.88 * length, 0.10 * h]])
    return np.vstack([top, tail_top, notch, tail_bot, bot])


def _feret(points: np.ndarray) -> float:
    hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
    return float(np.linalg.norm(hull[:, None] - hull[None], axis=-1).max())


def _marker_patch(side_px: int, marker_id: int, dictionary_name: str) -> np.ndarray:
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    m = cv2.aruco.generateImageMarker(d, marker_id, side_px)
    pad = max(side_px // 6, 4)
    return cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255), pad


def _rot(center, angle):
    return cv2.getRotationMatrix2D(center, angle, 1.0)


def render_fish(seed: int, with_marker: bool = True) -> dict:
    """Render one image. Returns image (PIL RGB), mask (bool), length_cm, px_per_cm, angle_deg, marker_corners, marker_side_px."""
    cfg = load_size_config()
    sc, scfg = cfg["synthetic"], cfg["scale"]
    W, H = sc["image_size_px"]
    for attempt in range(50):
        rng = np.random.default_rng([seed, attempt])
        length_cm = float(rng.uniform(*sc["fish_length_cm"]))
        aspect = float(rng.uniform(*sc["length_to_height_ratio"]))
        target_px = float(rng.uniform(*sc["fish_length_px"]))
        px_per_cm = target_px / length_cm
        angle = float(rng.uniform(*sc["rotation_deg"]))
        out = _try_render(rng, W, H, length_cm, aspect, px_per_cm, angle, with_marker, sc, scfg)
        if out is not None:
            return out
    raise RuntimeError(f"could not place fish and marker without overlap for seed {seed}")


def _try_render(rng, W, H, length_cm, aspect, px_per_cm, angle, with_marker, sc, scfg):
    bg_base = rng.uniform(150, 235, size=3)
    gx, gy = rng.uniform(-18, 18, size=2)
    xx, yy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
    canvas = bg_base[None, None, :] + (gx * xx + gy * yy)[:, :, None]
    canvas = np.clip(canvas, 0, 255).astype(np.uint8).copy()

    # fish patch in its own frame, then rotated about its centre and placed
    L = length_cm * px_per_cm
    outline = fish_outline(L, aspect)
    pad = int(L * 0.15)
    ph, pw = int(L / aspect) + 2 * pad, int(L) + 2 * pad
    shift = np.array([pad, ph / 2.0])
    poly = outline + shift
    patch = np.zeros((ph, pw, 3), np.uint8)
    pmask = np.zeros((ph, pw), np.uint8)
    cv2.fillPoly(pmask, [np.round(poly).astype(np.int32)], 255)
    dark = np.clip(bg_base - rng.uniform(70, 110, size=3), 0, 255)
    light = np.clip(dark + rng.uniform(25, 60, size=3), 0, 255)
    ramp = np.linspace(0, 1, ph)[:, None, None]
    patch[:] = (dark[None, None] * (1 - ramp) + light[None, None] * ramp).astype(np.uint8)
    cx = rng.uniform(0.40 * W, 0.58 * W)
    cy = rng.uniform(0.40 * H, 0.60 * H)
    M = _rot((pw / 2.0, ph / 2.0), -angle)
    M[:, 2] += (cx - pw / 2.0, cy - ph / 2.0)
    warped = cv2.warpAffine(patch, M, (W, H), flags=cv2.INTER_LINEAR)
    wmask = cv2.warpAffine(pmask, M, (W, H), flags=cv2.INTER_LINEAR)
    fish_mask = wmask > 127
    ys, xs = np.nonzero(fish_mask)
    if len(xs) == 0 or xs.min() < 3 or ys.min() < 3 or xs.max() > W - 4 or ys.max() > H - 4:
        return None
    alpha = (wmask.astype(np.float32) / 255.0)[:, :, None]
    canvas = (warped * alpha + canvas * (1 - alpha)).astype(np.uint8)
    verts = np.hstack([poly, np.ones((len(poly), 1))]) @ M.T
    gt_len_px = _feret(verts)

    corners_out, side_px = None, None
    if with_marker:
        side_px = int(round(scfg["marker_side_mm"] / 10.0 * px_per_cm))
        if side_px < 24:
            return None
        patch_m, mpad = _marker_patch(side_px, scfg["marker_id"], scfg["aruco_dictionary"])
        s = patch_m.shape[0]
        dil = cv2.dilate(fish_mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        m_ = 25
        corners = [(m_, m_), (W - s - m_, m_), (m_, H - s - m_), (W - s - m_, H - s - m_)]
        order = rng.permutation(4)
        placed = False
        for k in order:
            x0, y0 = corners[k]
            if x0 < 0 or y0 < 0 or dil[y0:y0 + s, x0:x0 + s].any():
                continue
            ang = float(rng.uniform(-12, 12))
            Mm = _rot((s / 2.0, s / 2.0), ang)
            Mm[:, 2] += (x0, y0)
            pm = cv2.warpAffine(cv2.cvtColor(patch_m, cv2.COLOR_GRAY2RGB), Mm, (W, H), flags=cv2.INTER_LINEAR,
                                borderValue=(0, 0, 0))
            am = cv2.warpAffine(np.full(patch_m.shape, 255, np.uint8), Mm, (W, H), flags=cv2.INTER_LINEAR)
            a = (am.astype(np.float32) / 255.0)[:, :, None]
            canvas = (pm * a + canvas * (1 - a)).astype(np.uint8)
            inner = np.array([[mpad, mpad], [mpad + side_px, mpad], [mpad + side_px, mpad + side_px], [mpad, mpad + side_px]], float)
            corners_out = np.hstack([inner, np.ones((4, 1))]) @ Mm.T
            placed = True
            break
        if not placed:
            return None

    # photometric changes on the whole image
    img = canvas.astype(np.float32)
    img *= float(rng.uniform(*sc["gain"]))
    sigma = float(rng.uniform(*sc["blur_sigma_px"]))
    if sigma > 0.05:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    img += rng.normal(0, 2.0, size=img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return {
        "image": Image.fromarray(img),
        "mask": fish_mask,
        "length_cm": gt_len_px / px_per_cm,
        "px_per_cm": px_per_cm,
        "angle_deg": angle,
        "marker_corners": corners_out,
        "marker_side_px": side_px,
    }
