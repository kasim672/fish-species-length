"""Frozen backbones and their exact preprocessing.

Weights are loaded from the Hugging Face cache (set HF_HUB_OFFLINE=1 after download).

Backbones
---------
bioclip   open_clip, hf-hub:imageomics/bioclip (ViT-B/16, 512-d image embedding, MIT licence)
dinov2_s  timm vit_small_patch14_dinov2.lvd142m (384-d, Apache-2.0), run at 224x224 (timm default is 518)
vit_s16   timm vit_small_patch16_224.augreg_in21k_ft_in1k (384-d, Apache-2.0)
resnet50  timm resnet50.a1_in1k (2048-d, Apache-2.0)

Resize modes
------------
native  the model's own resize and centre crop (exact pretrained preprocessing)
pad     resize the longer side to the input size and pad to a square with the mean colour, so
        that the head and tail of an elongated fish are not cropped
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import torch
from PIL import Image

BACKBONES: Dict[str, Dict] = {
    "bioclip": {"kind": "open_clip", "id": "hf-hub:imageomics/bioclip", "dim": 512, "input_size": 224},
    "dinov2_s": {"kind": "timm", "id": "vit_small_patch14_dinov2.lvd142m", "dim": 384, "input_size": 224},
    "vit_s16": {"kind": "timm", "id": "vit_small_patch16_224.augreg_in21k_ft_in1k", "dim": 384, "input_size": 224},
    "resnet50": {"kind": "timm", "id": "resnet50.a1_in1k", "dim": 2048, "input_size": 224},
}


@dataclass
class Backbone:
    name: str
    model: torch.nn.Module
    encode: Callable[[torch.Tensor], torch.Tensor]  # (B,3,H,W) normalised -> (B,D)
    transform: Callable[[Image.Image], torch.Tensor]
    dim: int
    mean: Tuple[float, ...]
    std: Tuple[float, ...]
    input_size: int


def pad_to_square(img: Image.Image, size: int, fill: Tuple[int, int, int]) -> Image.Image:
    """Resize so the longer side equals ``size`` (bicubic), then centre on a square canvas."""
    img = img.convert("RGB")
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    img = img.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(img, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def build_transform(mean, std, input_size: int, resize_mode: str, native: Callable = None):
    import torchvision.transforms as T

    if resize_mode == "native":
        if native is None:
            raise ValueError("native transform not available")
        return native
    if resize_mode != "pad":
        raise ValueError(f"unknown resize_mode {resize_mode!r}")
    fill = tuple(int(round(m * 255)) for m in mean)
    norm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    return lambda im: norm(pad_to_square(im, input_size, fill))


def load_backbone(name: str, device: str = "cpu", resize_mode: str = "pad") -> Backbone:
    if name not in BACKBONES:
        raise KeyError(f"unknown backbone {name!r}; choose from {sorted(BACKBONES)}")
    spec = BACKBONES[name]
    if spec["kind"] == "open_clip":
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(spec["id"])
        model = model.to(device).eval()
        mean, std = tuple(model.visual.preprocess_cfg["mean"]), tuple(model.visual.preprocess_cfg["std"])
        encode = model.encode_image
        native = preprocess
    else:
        import timm

        model = timm.create_model(spec["id"], pretrained=True, num_classes=0, img_size=spec["input_size"]) \
            if "vit" in spec["id"] else timm.create_model(spec["id"], pretrained=True, num_classes=0)
        model = model.to(device).eval()
        cfg = timm.data.resolve_data_config({"input_size": (3, spec["input_size"], spec["input_size"])}, model=model)
        mean, std = tuple(cfg["mean"]), tuple(cfg["std"])
        native = timm.data.create_transform(**cfg, is_training=False)
        encode = model
    for p in model.parameters():
        p.requires_grad_(False)
    tf = build_transform(mean, std, spec["input_size"], resize_mode, native)
    return Backbone(name, model, encode, tf, spec["dim"], mean, std, spec["input_size"])


@torch.no_grad()
def extract_batch(bb: Backbone, batch: torch.Tensor, amp: bool = False) -> torch.Tensor:
    """Features for an already preprocessed batch; returns float32 on CPU."""
    device = next(bb.model.parameters()).device
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
        out = bb.encode(batch.to(device, non_blocking=True))
    return out.float().cpu()
