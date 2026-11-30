"""Parser for the DeepFish fish-market tray dataset (Garcia-d'Urso et al., 2022).

Instances come from the COCO file. Length labels come from the homography CSV and are attached
to an instance only when the CSV bounding box equals the COCO bounding box (tolerance 0.01 px).
"""
from __future__ import annotations

import ast
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

SETTING = "market_tray"

# Spelling in the source file -> accepted scientific name. Not checked against a taxonomic
# database (see docs/data_card.md).
SPECIES_FIX = {
    "Mullus surmulentus": "Mullus surmuletus",
    "Diplodus anularis": "Diplodus annularis",
    "Merlucius merlucius": "Merluccius merluccius",
}
NON_SPECIES_PREFIXES = ("Tray", "Species ")
BBOX_TOL = 0.01


def normalise_species(raw: str) -> tuple[str, str | None]:
    """Return (species, variant). 'Symphodus tinca H' and '... M' share one species."""
    m = re.fullmatch(r"(.+) ([HM])", raw)
    variant = None
    if m and m.group(1) == "Symphodus tinca":
        raw, variant = m.group(1), m.group(2)
    return SPECIES_FIX.get(raw, raw), variant


def parse_capture_date(stem: str) -> str:
    """'21_07_21-B16' -> '2021-07-21' (day_month_year, two-digit year)."""
    m = re.match(r"(\d{1,2})_(\d{1,2})_(\d{2})-", stem)
    if not m:
        raise ValueError(f"cannot read a date from {stem!r}")
    d, mo, y = (int(g) for g in m.groups())
    return f"20{y:02d}-{mo:02d}-{d:02d}"


def _overlap_fraction(box, others) -> float:
    """Share of ``box`` (x, y, w, h) covered by the other boxes, summed and capped at 1."""
    x, y, w, h = box
    area = max(w * h, 1e-9)
    covered = 0.0
    for ox, oy, ow, oh in others:
        iw = min(x + w, ox + ow) - max(x, ox)
        ih = min(y + h, oy + oh) - max(y, oy)
        if iw > 0 and ih > 0:
            covered += iw * ih
    return min(covered / area, 1.0)


def load_records(raw_dir: str | Path) -> list[dict]:
    """All fish instances of the COCO file (no filtering by species count or by image presence)."""
    raw_dir = Path(raw_dir)
    coco = json.loads((raw_dir / "coco_format_fish_data.json").read_text())
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    images = {i["id"]: i for i in coco["images"]}

    lengths: dict[tuple[str, str], list[tuple[list[float], float]]] = defaultdict(list)
    csv_path = raw_dir / "size_estimation_homography_DeepFish.csv"
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                lengths[(row["file"], row["class"])].append((ast.literal_eval(row["bbox"]), float(row["size (cm)"])))

    per_image: dict[int, list] = defaultdict(list)
    for a in coco["annotations"]:
        name = cats[a["category_id"]]
        if name.startswith(NON_SPECIES_PREFIXES):
            continue
        per_image[a["image_id"]].append((a, name))

    records = []
    for image_id, items in per_image.items():
        file_name = images[image_id]["file_name"]
        stem = file_name.rsplit(".", 1)[0]
        boxes = [a["bbox"] for a, _ in items]
        n_species = len({normalise_species(n)[0] for _, n in items})
        for k, (a, raw_name) in enumerate(items):
            species, variant = normalise_species(raw_name)
            length = None
            for bbox, cm in lengths.get((stem, raw_name), []):
                if all(abs(p - q) < BBOX_TOL for p, q in zip(bbox, a["bbox"])):
                    length = cm
                    break
            others = boxes[:k] + boxes[k + 1:]
            records.append({
                "annotation_id": int(a["id"]),
                "tray": stem,
                "file_name": file_name,
                "species": species,
                "variant": variant,
                "setting": SETTING,
                "bbox": [float(v) for v in a["bbox"]],
                "length_cm": length,
                "px_per_cm": None,
                "mask_path": None,
                "capture_date": parse_capture_date(stem),
                "n_fish_in_tray": len(items),
                "n_species_in_tray": n_species,
                "occlusion_frac": round(_overlap_fraction(a["bbox"], others), 4),
            })
    records.sort(key=lambda r: r["annotation_id"])
    return records
