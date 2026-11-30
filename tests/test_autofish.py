"""Tests for the AutoFish parser and registry entry. Synthetic fixtures need no data; the real-data
tests skip when the downloaded group is absent."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data import registry
from src.data.autofish import SETTING, SPECIES_NAMES, load_records, subset_of

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw" / "autofish"
CATS = [{"id": i, "name": n} for i, n in enumerate(SPECIES_NAMES)]
CFG = {"min_instances_per_species": 4, "min_train_per_species": 0, "exclude_species": [],
       "fractions": {"train": 0.5, "val": 0.25, "test": 0.25}, "seed": 0}


@pytest.fixture()
def fake_root(tmp_path: Path) -> Path:
    """Two groups, 8 fish each (4 species), 6 pictures per group; every fish is in every picture."""
    raw = tmp_path / "raw" / "autofish"
    rng = np.random.default_rng(0)
    images, anns = [], []
    aid = 0
    for g in (1, 2):
        (raw / f"group_{g:02d}").mkdir(parents=True)
        for n in range(1, 7):
            iid = len(images) + 1
            name = f"group_{g:02d}/{n:05d}.png"
            Image.fromarray(rng.integers(0, 255, (120, 200, 3), dtype=np.uint8)).save(raw / name)
            images.append({"id": iid, "file_name": name, "width": 200, "height": 120, "group": g})
            for f in range(8):
                aid += 1
                anns.append({"id": aid, "image_id": iid, "category_id": f % 4, "bbox": [20.0 * f, 10.0, 18.0, 30.0],
                             "segmentation": [[0, 0, 1, 0, 1, 1]], "area": 540, "iscrowd": 0,
                             "length": 20.0 + f, "fish_id": 100 * g + f, "side_up": "L" if n % 2 else "R"})
    (raw / "annotations.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": CATS}))
    return tmp_path


def test_subset_of_follows_the_picture_number():
    assert [subset_of(f"group_03/{n:05d}.png") for n in (1, 20, 21, 40, 41, 60)] == \
        ["Set1", "Set1", "Set2", "Set2", "All", "All"]


def test_load_records_keeps_fields_and_maps_species(fake_root):
    recs = load_records(fake_root / "raw" / "autofish")
    assert len(recs) == 96
    r = recs[0]
    assert r["setting"] == SETTING and r["px_per_cm"] is None and r["length_cm"] == 20.0
    assert r["species"] == "Trachurus trachurus" and r["split_group"] == "fish_100"
    assert r["n_fish_in_tray"] == 8 and r["group"] == 1


def test_load_records_ignores_pictures_that_are_absent(fake_root):
    (fake_root / "raw" / "autofish" / "group_02" / "00001.png").unlink()
    assert len(load_records(fake_root / "raw" / "autofish")) == 96 - 8


def test_split_is_by_specimen_and_complete(fake_root):
    info = registry.build_splits("autofish", fake_root, CFG)
    recs = {r["annotation_id"]: r for r in load_records(fake_root / "raw" / "autofish")}
    owner = {}
    for part, ids in info["annotation_ids"].items():
        for i in ids:
            assert owner.setdefault(recs[i]["fish_id"], part) == part, "one fish is in two partitions"
    assert sum(info["counts"].values()) == info["n_instances"]
    assert info["grouping"].startswith("specimen")


def test_dataset_items_are_crops_with_length_and_setting(fake_root):
    registry.build_splits("autofish", fake_root, CFG)
    ds = registry.get_dataset("autofish", "all", root=fake_root)
    img, label, meta = ds[0]
    assert img.size[0] > 0 and meta["setting"] == SETTING and meta["length_cm"] is not None
    assert ds.classes[label] == meta["species"]
    assert Counter(registry.class_names("autofish", fake_root)) == Counter(ds.classes)


def test_autofish_is_listed():
    assert "autofish" in registry.list_datasets()


# ---------------------------------------------------------------- real data (skipped when absent)
HAVE = (RAW / "annotations.json").exists() and len(list(RAW.glob("group_01/*.png"))) == 60
HAVE_SPLITS = (REPO / "data" / "splits" / "autofish_split.json").exists()
needs_data = pytest.mark.skipif(not (HAVE and HAVE_SPLITS), reason="AutoFish group_01 or its split file not present")


@needs_data
def test_group_01_counts_match_the_card():
    recs = load_records(RAW)
    assert len(recs) == 640 and len({r["fish_id"] for r in recs}) == 16
    assert Counter(r["subset"] for r in recs) == {"Set1": 160, "Set2": 160, "All": 320}
    assert all(r["length_cm"] is not None for r in recs)
    per_fish = Counter(r["fish_id"] for r in recs)
    assert set(per_fish.values()) == {40}  # each fish appears 40 times (paper, section 3.3)


@needs_data
def test_real_split_never_shares_a_fish_between_partitions():
    info = json.loads((REPO / "data" / "splits" / "autofish_split.json").read_text())
    recs = {r["annotation_id"]: r for r in load_records(RAW)}
    owner = {}
    for part, ids in info["annotation_ids"].items():
        for i in ids:
            assert owner.setdefault(recs[i]["fish_id"], part) == part


@needs_data
def test_real_item_loads_with_full_size_picture():
    ds = registry.get_dataset("autofish", "test", crop=False)
    img, _, meta = ds[0]
    assert img.size == (2464, 2056) and meta["length_cm"] > 0
