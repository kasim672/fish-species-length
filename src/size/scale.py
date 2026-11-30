"""Pixel-to-centimetre conversion from an ArUco marker (DICT_4X4_50).

cv2.aruco is part of opencv-contrib-python-headless (cv2.aruco is absent from the plain opencv-python-headless wheel).
The marker side is the side of the black square, not including the white quiet zone.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from PIL import Image

from src.size.config import load_size_config


def _gray(img) -> np.ndarray:
    arr = np.asarray(img.convert("RGB") if isinstance(img, Image.Image) else img)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr


def detect_aruco(img, marker_id: Optional[int] = None) -> Optional[dict]:
    """Return {'corners': (4, 2) float array in pixel xy, 'id': int} for the first matching marker, or None."""
    cfg = load_size_config()["scale"]
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["aruco_dictionary"]))
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(_gray(img))
    if ids is None:
        return None
    for c, i in zip(corners, ids.flatten()):
        if marker_id is None or int(i) == marker_id:
            return {"corners": c.reshape(4, 2).astype(np.float64), "id": int(i)}
    return None


def marker_side_px(det: dict) -> float:
    c = det["corners"]
    return float(np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)]))


def px_per_cm_from_marker(det: dict, marker_side_mm: Optional[float] = None) -> float:
    side_mm = load_size_config()["scale"]["marker_side_mm"] if marker_side_mm is None else marker_side_mm
    return marker_side_px(det) / (side_mm / 10.0)
