#!/usr/bin/env python
"""Counts for the data card, computed from the files on disk. Writes data/splits/deepfish_market_summary.json."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.data import deepfish_market as dm  # noqa: E402
from src.data.zipstore import ZipImageStore  # noqa: E402

RAW = REPO / "data" / "raw" / "deepfish_market"
coco = json.loads((RAW / "coco_format_fish_data.json").read_text())
cats = {c["id"]: c["name"] for c in coco["categories"]}
placeholder = sum(1 for a in coco["annotations"] if cats[a["category_id"]].startswith(dm.NON_SPECIES_PREFIXES))
store = ZipImageStore(RAW)
names = store.names()
allr = dm.load_records(RAW)
present = [r for r in allr if r["file_name"] in names]
split = json.loads((REPO / "data" / "splits" / "deepfish_market_split.json").read_text())
sid = {a: p for p, ids in split["annotation_ids"].items() for a in ids}
kept = [r for r in present if r["annotation_id"] in sid]
csv_rows = sum(1 for _ in csv.DictReader(open(RAW / "size_estimation_homography_DeepFish.csv")))
out = {
    "coco_images": len(coco["images"]), "coco_annotations": len(coco["annotations"]), "coco_categories": len(cats),
    "placeholder_annotations_dropped(Tray*, 'Species NN')": placeholder,
    "instances_all_archives_in_record": len(allr), "homography_csv_rows": csv_rows,
    "instances_with_length_label_all": sum(r["length_cm"] is not None for r in allr),
    "pictures_in_downloaded_archives": len(names),
    "pictures_with_species_instances": len({r["file_name"] for r in present}),
    "instances_in_downloaded_pictures": len(present),
    "species_in_downloaded_pictures": len({r["species"] for r in present}),
    "instances_sepia_officinalis_excluded": sum(r["species"] == "Sepia officinalis" for r in present),
    "instances_with_length_label_downloaded": sum(r["length_cm"] is not None for r in present),
    "classes_kept": len(split["classes"]), "instances_kept": len(kept), "trays_kept": split["n_trays"],
    "instances_with_length_label_kept": sum(r["length_cm"] is not None for r in kept),
    "species_dropped": len(split["dropped_species_below_min"]),
    "instances_dropped_species": sum(split["dropped_species_below_min"].values()),
    "per_split_instances": split["counts"],
    "per_split_trays": {p: len(t) for p, t in split["trays"].items()},
    "per_split_with_length": {p: sum(1 for r in kept if sid[r["annotation_id"]] == p and r["length_cm"] is not None) for p in split["counts"]},
    "capture_months": dict(sorted(Counter(r["capture_date"][:7] for r in present).items())),
    "image_size_px": sorted({(i["width"], i["height"]) for i in coco["images"]}),
}
out["image_size_px"] = [list(s) for s in out["image_size_px"]]
(REPO / "data" / "splits" / "deepfish_market_summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
