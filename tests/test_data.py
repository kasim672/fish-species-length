"""Tests for src.data. Synthetic fixtures need no downloaded data; the real-data tests skip when data is absent."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data import registry
from src.data.deepfish_market import normalise_species, parse_capture_date
from src.data.splits import make_kshot_subsets, stratified_group_split

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- synthetic fixture
def _poly(x, y, w, h):
    return [[x, y, x + w, y, x + w, y + h, x, y + h]]


@pytest.fixture()
def fake_root(tmp_path: Path) -> Path:
    """A miniature copy of the DeepFish layout: 3 species, 24 trays, 1 to 3 fish per tray."""
    raw = tmp_path / "raw" / "deepfish_market"
    (raw / "images").mkdir(parents=True)
    species = ["Pagrus pagrus", "Mullus surmulentus", "Symphodus tinca H", "Symphodus tinca M"]
    cats = [{"id": i, "name": n} for i, n in enumerate(["Tray1", "Species 50", *species, "Sepia officinalis"])]
    cid = {c["name"]: c["id"] for c in cats}
    images, anns, rows = [], [], []
    rng = np.random.default_rng(0)
    aid = 0
    for t in range(24):
        stem = f"{(t % 28) + 1}_04_21-B{t}"
        images.append({"id": t, "file_name": f"{stem}.jpg", "width": 200, "height": 100})
        Image.fromarray(rng.integers(0, 255, (100, 200, 3), dtype=np.uint8)).save(raw / "images" / f"{stem}.jpg")
        anns.append({"id": aid, "image_id": t, "category_id": cid["Tray1"], "bbox": [0, 0, 200, 100],
                     "segmentation": str(_poly(0, 0, 200, 100)), "area": 20000})
        aid += 1
        for j in range(1 + t % 3):
            name = species[(t + j) % len(species)]
            bbox = [10 + 50 * j, 20, 40, 30]
            anns.append({"id": aid, "image_id": t, "category_id": cid[name], "bbox": bbox,
                         "segmentation": str(_poly(*bbox)), "area": 1200})
            rows.append({"": len(rows), "file": stem, "bbox": str(bbox), "class": name, "size (cm)": 20.0 + j})
            aid += 1
        anns.append({"id": aid, "image_id": t, "category_id": cid["Species 50"], "bbox": [150, 60, 20, 20],
                     "segmentation": str(_poly(150, 60, 20, 20)), "area": 400})
        aid += 1
    (raw / "coco_format_fish_data.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))
    with open(raw / "size_estimation_homography_DeepFish.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["", "file", "bbox", "class", "size (cm)"])
        w.writeheader()
        w.writerows(rows)
    return tmp_path


CFG = {"min_instances_per_species": 5, "min_train_per_species": 0, "exclude_species": ["Sepia officinalis"],
       "fractions": {"train": 0.6, "val": 0.2, "test": 0.2}, "seed": 0}


# ---------------------------------------------------------------- pure helpers
def test_normalise_species_fixes_spelling_and_merges_variants():
    assert normalise_species("Mullus surmulentus") == ("Mullus surmuletus", None)
    assert normalise_species("Symphodus tinca H") == ("Symphodus tinca", "H")
    assert normalise_species("Symphodus tinca M") == ("Symphodus tinca", "M")
    assert normalise_species("Pagrus pagrus") == ("Pagrus pagrus", None)


@pytest.mark.parametrize("stem,expected", [("21_07_21-B16", "2021-07-21"), ("7_06_21-B7", "2021-06-07"),
                                           ("13_04_21-B.18", "2021-04-13")])
def test_parse_capture_date(stem, expected):
    assert parse_capture_date(stem) == expected


def test_parse_capture_date_rejects_garbage():
    with pytest.raises(ValueError):
        parse_capture_date("not_a_date")


# ---------------------------------------------------------------- splits
def _toy_groups(n_groups=60, seed=0):
    rng = np.random.default_rng(seed)
    labels, groups = [], []
    for g in range(n_groups):
        for _ in range(int(rng.integers(1, 5))):
            labels.append(int(rng.choice(3, p=[0.6, 0.3, 0.1])))
            groups.append(f"g{g}")
    return labels, groups


def test_group_split_has_no_group_overlap_and_is_exhaustive():
    labels, groups = _toy_groups()
    split = stratified_group_split(labels, groups, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=0)
    assert sorted(i for v in split.values() for i in v) == list(range(len(labels)))
    owner = {}
    for name, idx in split.items():
        for i in idx:
            assert owner.setdefault(groups[i], name) == name, "a group was split across partitions"


def test_group_split_is_deterministic_and_seed_dependent():
    labels, groups = _toy_groups()
    fr = {"train": 0.6, "val": 0.2, "test": 0.2}
    assert stratified_group_split(labels, groups, fr, 0) == stratified_group_split(labels, groups, fr, 0)
    assert stratified_group_split(labels, groups, fr, 0) != stratified_group_split(labels, groups, fr, 1)


def test_group_split_keeps_class_proportions_roughly():
    labels, groups = _toy_groups(n_groups=200)
    split = stratified_group_split(labels, groups, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=0)
    total = Counter(labels)
    for c, n in total.items():
        share = sum(1 for i in split["train"] if labels[i] == c) / n
        assert 0.45 < share < 0.75


def test_group_split_rejects_bad_fractions_and_lengths():
    with pytest.raises(ValueError):
        stratified_group_split([0, 1], ["a", "b"], {"train": 0.5, "val": 0.2}, 0)
    with pytest.raises(ValueError):
        stratified_group_split([0, 1], ["a"], {"train": 0.6, "val": 0.2, "test": 0.2}, 0)


def test_kshot_counts_nesting_and_determinism():
    labels = [0] * 40 + [1] * 30 + [2] * 3
    out = make_kshot_subsets(labels, ks=(1, 5, 10, 25), seeds=(0, 1, 2))
    for seed in (0, 1, 2):
        prev = set()
        for k in (1, 5, 10, 25):
            idx = out["subsets"][str(k)][str(seed)]
            counts = Counter(labels[i] for i in idx)
            assert counts[0] == min(k, 40) and counts[1] == min(k, 30) and counts[2] == min(k, 3)
            assert prev <= set(idx), "subsets must be nested across k"
            prev = set(idx)
    assert out["subsets"]["5"]["0"] != out["subsets"]["5"]["1"]
    assert out == make_kshot_subsets(labels, ks=(1, 5, 10, 25), seeds=(0, 1, 2))
    assert out["short_classes"]["25"] == {"2": 3}


def test_kshot_saves_small_json(tmp_path):
    path = tmp_path / "k.json"
    make_kshot_subsets([0, 0, 1, 1, 1], ks=(1, 2), seeds=(0,), out_path=path)
    assert json.loads(path.read_text())["subsets"]["2"]["0"]


def test_kshot_rejects_empty_and_bad_k():
    with pytest.raises(ValueError):
        make_kshot_subsets([], ks=(1,), seeds=(0,))
    with pytest.raises(ValueError):
        make_kshot_subsets([0, 1], ks=(0,), seeds=(0,))


# ---------------------------------------------------------------- registry on the synthetic layout
def test_unknown_dataset_and_split():
    with pytest.raises(KeyError):
        registry.class_names("nope")
    with pytest.raises(KeyError):
        registry.get_dataset("nope", "train")


def test_build_then_load_synthetic(fake_root):
    info = registry.build_splits("deepfish_market", root=fake_root, cfg=CFG)
    names = registry.class_names("deepfish_market", root=fake_root)
    assert names == sorted(names)
    assert "Sepia officinalis" not in names and "Mullus surmuletus" in names
    assert (fake_root / "splits" / "deepfish_market_split.json").exists()
    assert (fake_root / "splits" / "deepfish_market_kshot.json").exists()
    seen_ids = set()
    for split in ("train", "val", "test"):
        ds = registry.get_dataset("deepfish_market", split, root=fake_root)
        assert len(ds) == info["counts"][split]
        img, label, meta = ds[0]
        assert isinstance(img, Image.Image) and isinstance(label, int)
        assert names[label] == meta["species"]
        assert meta["setting"] == "market_tray"
        for key in ("image_id", "species", "setting", "length_cm", "px_per_cm", "bbox", "mask_path"):
            assert key in meta
        ids = {ds[i][2]["image_id"] for i in range(len(ds))}
        assert not ids & seen_ids
        seen_ids |= ids
    trays = {s: {registry.get_dataset("deepfish_market", s, root=fake_root)[i][2]["tray"]
                 for i in range(len(registry.get_dataset("deepfish_market", s, root=fake_root)))}
             for s in ("train", "val", "test")}
    assert not (trays["train"] & trays["val"]) and not (trays["train"] & trays["test"]) and not (trays["val"] & trays["test"])


def test_length_is_attached_and_transform_applied(fake_root):
    registry.build_splits("deepfish_market", root=fake_root, cfg=CFG)
    ds = registry.get_dataset("deepfish_market", "all", root=fake_root, transform=lambda im: im.resize((16, 16)))
    img, _, meta = ds[0]
    assert img.size == (16, 16)
    assert meta["length_cm"] is not None and 20.0 <= meta["length_cm"] <= 23.0
    assert len(meta["bbox"]) == 4


def test_labels_property_matches_items(fake_root):
    registry.build_splits("deepfish_market", root=fake_root, cfg=CFG)
    ds = registry.get_dataset("deepfish_market", "train", root=fake_root)
    assert list(ds.labels) == [ds[i][1] for i in range(len(ds))]


def test_missing_images_raise_clear_error(fake_root):
    registry.build_splits("deepfish_market", root=fake_root, cfg=CFG)
    for p in (fake_root / "raw" / "deepfish_market" / "images").glob("*.jpg"):
        p.unlink()
    ds = registry.get_dataset("deepfish_market", "train", root=fake_root)
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        ds[0]


def test_missing_split_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_splits"):
        registry.get_dataset("deepfish_market", "train", root=tmp_path)


# ---------------------------------------------------------------- real data (skipped when absent)
REAL_ROOT = REPO / "data"
HAVE_SPLITS = (REAL_ROOT / "splits" / "deepfish_market_split.json").exists()
HAVE_IMAGES = any((REAL_ROOT / "raw" / "deepfish_market").glob("fish_tray_images*.zip")) and (
    REAL_ROOT / "raw" / "deepfish_market" / "coco_format_fish_data.json").exists()


@pytest.mark.skipif(not HAVE_SPLITS, reason="data/splits/deepfish_market_split.json not present")
def test_real_split_file_is_consistent():
    s = json.loads((REAL_ROOT / "splits" / "deepfish_market_split.json").read_text())
    ids = [i for k in ("train", "val", "test") for i in s["annotation_ids"][k]]
    assert len(ids) == len(set(ids)) == s["n_instances"]
    assert s["classes"] == sorted(s["classes"])
    assert not set(s["trays"]["train"]) & set(s["trays"]["test"])
    assert not set(s["trays"]["train"]) & set(s["trays"]["val"])
    assert not set(s["trays"]["val"]) & set(s["trays"]["test"])


@pytest.mark.skipif(not (HAVE_SPLITS and HAVE_IMAGES), reason="DeepFish images not downloaded")
@pytest.mark.data
def test_real_samples_load():
    ds = registry.get_dataset("deepfish_market", "val", root=REAL_ROOT)
    assert len(ds) > 50
    img, label, meta = ds[0]
    assert img.size[0] > 20 and img.size[1] > 20
    assert registry.class_names("deepfish_market", root=REAL_ROOT)[label] == meta["species"]
    assert meta["setting"] == "market_tray"


@pytest.mark.skipif(not (HAVE_SPLITS and HAVE_IMAGES), reason="DeepFish images not downloaded")
@pytest.mark.data
def test_real_length_labels_are_plausible():
    ds = registry.get_dataset("deepfish_market", "train", root=REAL_ROOT)
    lengths = [m for m in ds.meta_iter() if m["length_cm"] is not None]
    assert len(lengths) > 100
    assert all(1.0 < m["length_cm"] < 120.0 for m in lengths)
