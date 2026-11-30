"""MobileSAM (ViT-Tiny) promptable segmentation by box or point.

MobileSAM code and weights are Apache-2.0 (github.com/ChaoningZhang/MobileSAM). The package is not on PyPI.
Fetch it with `python scripts/download_data.py fetch-vendor`; files go to data/vendor/mobile_sam and data/weights/mobile_sam.pt
(both git-ignored). Weights file is 40.7 MB.
"""
from __future__ import annotations

import sys
from typing import Optional, Sequence

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from src.size.config import REPO_ROOT, load_size_config


def _paths():
    cfg = load_size_config()["segmentation"]["mobile_sam"]
    return REPO_ROOT / cfg["checkpoint"], REPO_ROOT / cfg["source_dir"], cfg


def sam_available() -> bool:
    ckpt, src, _ = _paths()
    return ckpt.is_file() and (src / "mobile_sam" / "build_sam.py").is_file()


def _largest_component(mask: np.ndarray) -> np.ndarray:
    labels, n = ndi.label(mask)
    if n <= 1:
        return mask
    sizes = ndi.sum(mask, labels, index=np.arange(1, n + 1))
    return labels == (int(np.argmax(sizes)) + 1)


class MobileSamSegmenter:
    def __init__(self, device: str = "cpu"):
        ckpt, src, cfg = _paths()
        if not sam_available():
            raise FileNotFoundError("MobileSAM files missing; see scripts/download_data.py fetch-vendor")
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        from mobile_sam import SamPredictor, sam_model_registry  # type: ignore

        model = sam_model_registry[cfg["model_type"]](checkpoint=str(ckpt))
        model.to(device).eval()
        self.predictor = SamPredictor(model)
        self.multimask = bool(cfg["multimask"])

    def segment(self, img, box: Optional[Sequence[float]] = None, point: Optional[Sequence[float]] = None) -> np.ndarray:
        if box is None and point is None:
            raise ValueError("MobileSamSegmenter needs a box (x0, y0, x1, y1) or a point (x, y)")
        arr = np.asarray(img.convert("RGB") if isinstance(img, Image.Image) else img, np.uint8)
        self.predictor.set_image(arr)
        kw = {}
        if box is not None:
            kw["box"] = np.asarray(box, np.float32)
        if point is not None:
            kw["point_coords"] = np.asarray([point], np.float32)
            kw["point_labels"] = np.asarray([1])
        masks, scores, _ = self.predictor.predict(multimask_output=self.multimask, **kw)
        return _largest_component(masks[int(np.argmax(scores))].astype(bool))

    def segment_boxes(self, img, boxes: Sequence[Sequence[float]]) -> list:
        """Masks for several boxes (x0, y0, x1, y1) of one picture; the image embedding is computed once."""
        arr = np.asarray(img.convert("RGB") if isinstance(img, Image.Image) else img, np.uint8)
        self.predictor.set_image(arr)
        out = []
        for box in boxes:
            masks, scores, _ = self.predictor.predict(box=np.asarray(box, np.float32), multimask_output=self.multimask)
            out.append(_largest_component(masks[int(np.argmax(scores))].astype(bool)))
        return out
