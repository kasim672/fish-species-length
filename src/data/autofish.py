"""Parser for the AutoFish conveyor-belt dataset (Bengtson et al., 2025, arXiv:2501.03767).

Instances come from ``annotations.json`` (COCO layout with extra fields ``fish_id``, ``length`` in cm
and ``side_up``). Only the picture folders that are present on disk are used. ``split_group`` is the
specimen identifier, so that every picture of one fish falls into one partition.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from src.data.deepfish_market import _overlap_fraction

SETTING = "lab_conveyor_belt"

# Category name in the annotation file -> scientific name. The five names are given in section 3.1
# of the paper. 'saithe' and 'other' are not named in the paper's text, so they are kept as labels.
SPECIES_NAMES = {
    "horse_mackerel": "Trachurus trachurus",
    "whiting": "Merlangius merlangus",
    "haddock": "Melanogrammus aeglefinus",
    "cod": "Gadus morhua",
    "hake": "Merluccius merluccius",
    "saithe": "saithe",
    "other": "other",
}
SUBSET_RANGES = (("Set1", 1, 20), ("Set2", 21, 40), ("All", 41, 60))  # picture number within a group


def subset_of(file_name: str) -> str:
    """'group_01/00023.png' -> 'Set2'. Pictures 1-20 are Set1, 21-40 Set2, 41-60 All (paper, Fig. 3)."""
    k = int(re.search(r"(\d+)\.png$", file_name).group(1))  # numbering restarts in every group folder
    for name, lo, hi in SUBSET_RANGES:
        if lo <= k <= hi:
            return name
    raise ValueError(file_name)


def load_records(raw_dir: str | Path) -> list[dict]:
    """Every fish instance of the annotation file whose picture file exists under ``raw_dir``."""
    raw_dir = Path(raw_dir)
    data = json.loads((raw_dir / "annotations.json").read_text())
    cats = {c["id"]: c["name"] for c in data["categories"]}
    images = {i["id"]: i for i in data["images"] if (raw_dir / i["file_name"]).is_file()}

    per_image: dict[int, list] = defaultdict(list)
    for a in data["annotations"]:
        if a["image_id"] in images:
            per_image[a["image_id"]].append(a)

    records = []
    for image_id, items in per_image.items():
        im = images[image_id]
        boxes = [a["bbox"] for a in items]
        species_in_image = {SPECIES_NAMES[cats[a["category_id"]]] for a in items}
        for k, a in enumerate(items):
            others = boxes[:k] + boxes[k + 1:]
            records.append({
                "annotation_id": int(a["id"]),
                "tray": im["file_name"].rsplit(".", 1)[0],
                "file_name": im["file_name"],
                "species": SPECIES_NAMES[cats[a["category_id"]]],
                "variant": None,
                "setting": SETTING,
                "bbox": [float(v) for v in a["bbox"]],
                "length_cm": float(a["length"]) if a.get("length") is not None else None,
                "px_per_cm": None,
                "mask_path": None,
                "capture_date": None,
                "n_fish_in_tray": len(items),
                "n_species_in_tray": len(species_in_image),
                "occlusion_frac": round(_overlap_fraction(a["bbox"], others), 4),
                "fish_id": int(a["fish_id"]),
                "group": int(im["group"]),
                "subset": subset_of(im["file_name"]),
                "side_up": a.get("side_up"),
                "split_group": f"fish_{int(a['fish_id'])}",
            })
    records.sort(key=lambda r: r["annotation_id"])
    return records
