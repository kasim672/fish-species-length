"""Deterministic image perturbations with five severity levels.

Parameters are read from configs/robustness.yaml. See that file for units and meaning.
"""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import yaml
from PIL import Image, ImageFilter

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "robustness.yaml"
SEVERITIES = (1, 2, 3, 4, 5)
REFERENCE_WIDTH_PX = 128

ImageLike = Union[Image.Image, np.ndarray]


@lru_cache(maxsize=4)
def load_config(path: str = str(CONFIG_PATH)) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _to_pil(img: ImageLike) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def _param(cfg: dict, name: str, key: str, severity: int):
    return cfg[name][key][severity - 1]


def _illumination(img, severity, rng, cfg, mask):
    arr = np.asarray(img, np.float32)
    f = float(_param(cfg, "illumination", "factor", severity))
    gain = f if rng.random() < 0.5 else 1.0 / f
    g = float(_param(cfg, "illumination", "gradient", severity))
    w = arr.shape[1]
    ramp = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    if rng.random() < 0.5:
        ramp = ramp[::-1]
    shade = (1.0 + g * ramp)[None, :, None]
    out = arr * gain * shade
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _colour_cast(img, severity, rng, cfg, mask):
    arr = np.asarray(img, np.float32)
    s = float(_param(cfg, "colour_cast", "shift", severity))
    up, down = rng.choice(3, size=2, replace=False)
    gains = np.ones(3, np.float32)
    gains[up] += s
    gains[down] -= s
    return Image.fromarray(np.clip(arr * gains, 0, 255).astype(np.uint8))


def _gaussian_blur(img, severity, rng, cfg, mask):
    sigma = float(_param(cfg, "gaussian_blur", "sigma_px", severity)) * img.size[0] / REFERENCE_WIDTH_PX
    return img.filter(ImageFilter.GaussianBlur(radius=sigma))


def _motion_blur(img, severity, rng, cfg, mask):
    import cv2

    k = int(round(float(_param(cfg, "motion_blur", "kernel_px", severity)) * img.size[0] / REFERENCE_WIDTH_PX))
    k = max(k, 1)
    angle = float(rng.uniform(0.0, 180.0))
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k), flags=cv2.INTER_LINEAR)
    total = float(kernel.sum())
    kernel = kernel / total if total > 0 else np.ones((1, 1), np.float32)
    out = cv2.filter2D(np.asarray(img), -1, kernel, borderType=cv2.BORDER_REFLECT)
    return Image.fromarray(out)


def _jpeg(img, severity, rng, cfg, mask):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(_param(cfg, "jpeg", "quality", severity)))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _rotation_angle(severity, rng, cfg) -> float:
    angle = float(_param(cfg, "rotation", "angle_deg", severity))
    return angle if rng.random() < 0.5 else -angle


def _rotate(img: Image.Image, angle: float, fill, resample) -> Image.Image:
    return img.rotate(angle, resample=resample, expand=False, fillcolor=fill)


def _rotation(img, severity, rng, cfg, mask):
    angle = _rotation_angle(severity, rng, cfg)
    fill = tuple(int(v) for v in np.asarray(img).reshape(-1, 3).mean(axis=0))
    return _rotate(img, angle, fill, Image.BILINEAR)


def _value_noise(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Multi-scale value noise in [0, 1], shape (h, w)."""
    out = np.zeros((h, w), np.float32)
    total = 0.0
    for i, cells in enumerate((4, 8, 16)):
        coarse = rng.random((cells, cells)).astype(np.float32)
        layer = np.asarray(
            Image.fromarray((coarse * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32
        ) / 255.0
        weight = 0.5 ** i
        out += weight * layer
        total += weight
    return out / total


def _background(img, severity, rng, cfg, mask):
    if mask is None:
        raise ValueError("background_replacement requires a foreground mask")
    arr = np.asarray(img, np.float32)
    h, w = arr.shape[:2]
    m = np.asarray(mask, bool)
    if m.shape != (h, w):
        raise ValueError(f"mask shape {m.shape} does not match image shape {(h, w)}")
    amp = float(_param(cfg, "background_replacement", "noise_amp", severity))
    contrast = float(_param(cfg, "background_replacement", "contrast", severity))
    old_mean = arr[~m].mean(axis=0) if (~m).any() else arr.reshape(-1, 3).mean(axis=0)
    direction = np.where(old_mean > 127.5, -1.0, 1.0) * rng.uniform(0.6, 1.0, size=3)
    base = np.clip(old_mean + direction * contrast * 255.0, 0, 255)
    noise = _value_noise(h, w, rng)[:, :, None] - 0.5
    tint = rng.uniform(0.7, 1.3, size=3).astype(np.float32)
    new_bg = np.clip(base[None, None, :] + amp * 255.0 * noise * tint, 0, 255)
    out = np.where(m[:, :, None], arr, new_bg)
    return Image.fromarray(out.astype(np.uint8))


def _occlusion(img, severity, rng, cfg, mask):
    arr = np.asarray(img).copy()
    h, w = arr.shape[:2]
    frac = float(_param(cfg, "occlusion", "area_fraction", severity))
    aspect = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
    rw = min(w, max(1, int(round(np.sqrt(frac * h * w * aspect)))))
    rh = min(h, max(1, int(round(frac * h * w / rw))))
    if mask is not None and np.asarray(mask).any():
        ys, xs = np.nonzero(np.asarray(mask))
        cy = int(rng.integers(ys.min(), ys.max() + 1))
        cx = int(rng.integers(xs.min(), xs.max() + 1))
        y0, x0 = cy - rh // 2, cx - rw // 2
    else:
        y0 = int(rng.integers(0, h - rh + 1))
        x0 = int(rng.integers(0, w - rw + 1))
    y0, x0 = max(0, y0), max(0, x0)
    colour = rng.integers(0, 256, size=3, dtype=np.uint8)
    arr[y0:y0 + rh, x0:x0 + rw] = colour
    return Image.fromarray(arr)


_FUNCS = {
    "illumination": _illumination,
    "colour_cast": _colour_cast,
    "gaussian_blur": _gaussian_blur,
    "motion_blur": _motion_blur,
    "jpeg": _jpeg,
    "rotation": _rotation,
    "background_replacement": _background,
    "occlusion": _occlusion,
}
PERTURBATIONS = tuple(_FUNCS)


def _check(name: str, severity: int) -> None:
    if name not in _FUNCS:
        raise ValueError(f"unknown perturbation {name!r}; choose from {sorted(_FUNCS)}")
    if isinstance(severity, bool) or not isinstance(severity, (int, np.integer)) or severity not in SEVERITIES:
        raise ValueError(f"severity must be an integer in {SEVERITIES}, got {severity!r}")


def apply_perturbation(
    img: ImageLike,
    name: str,
    severity: int,
    seed: int = 0,
    mask: Optional[np.ndarray] = None,
) -> Image.Image:
    """Return a perturbed copy of `img` (RGB PIL image). Same inputs and seed give identical output.

    `mask` is a boolean foreground array (H, W). It is required by background_replacement and
    used to place occluders on the fish for occlusion. Other perturbations ignore it.
    Geometric changes (rotation) do not move the mask here; use apply_perturbation_with_mask for that.
    """
    _check(name, severity)
    cfg = load_config()
    rng = np.random.default_rng([int(seed), int(severity), PERTURBATIONS.index(name)])
    return _FUNCS[name](_to_pil(img), int(severity), rng, cfg, mask)


def apply_perturbation_with_mask(
    img: ImageLike,
    mask: np.ndarray,
    name: str,
    severity: int,
    seed: int = 0,
) -> Tuple[Image.Image, np.ndarray]:
    """Like apply_perturbation, and also return the mask transformed consistently (rotation only)."""
    out = apply_perturbation(img, name, severity, seed, mask=mask)
    mask = np.asarray(mask, bool)
    if name != "rotation":
        return out, mask.copy()
    cfg = load_config()
    rng = np.random.default_rng([int(seed), int(severity), PERTURBATIONS.index(name)])
    angle = _rotation_angle(int(severity), rng, cfg)
    rotated = _rotate(Image.fromarray(mask.astype(np.uint8) * 255), angle, 0, Image.NEAREST)
    return out, np.asarray(rotated) > 127
