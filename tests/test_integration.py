"""Integration checks: zip image store, saved split files, k-shot subsets, taxonomy file, tray length plumbing."""
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from src.data.zipstore import ZipImageStore
from src.size.tray import implied_scale_spread, measure_tray, xywh_to_xyxy
from src.species.evaluate import run_kshot

REPO = Path(__file__).resolve().parents[1]
SPLIT = REPO / "data" / "splits" / "deepfish_market_split.json"
KSHOT = REPO / "data" / "splits" / "deepfish_market_kshot.json"


def _make_zip(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    with zipfile.ZipFile(raw / "fish_tray_images_test.zip", "w") as zf:
        for name in ("a.jpg", "b.jpg"):
            p = tmp_path / name
            Image.new("RGB", (40, 30), (10, 200, 30)).save(p)
            zf.write(p, "sub/" + name)
    return raw


def test_zip_store_reads_without_extracting_and_caches_index(tmp_path):
    raw = _make_zip(tmp_path)
    store = ZipImageStore(raw)
    assert store.names() == {"a.jpg", "b.jpg"}
    assert store.open("a.jpg").size == (40, 30)
    assert (raw / "zip_index.json").exists()
    assert not list(raw.glob("**/*.jpg"))
    again = ZipImageStore(raw)  # index is read from the cache
    assert again.names() == store.names()


def test_zip_store_unknown_file_message(tmp_path):
    store = ZipImageStore(_make_zip(tmp_path))
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        store.open("missing.jpg")


def test_run_kshot_uses_saved_subsets():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(3), 6)
    X = rng.normal(size=(18, 8)) + y[:, None]
    subsets = {"1": {"0": [0, 6, 12]}}
    rows = run_kshot(X, y, X, y, 3, ("ncm",), ks=(1,), seeds=(0,), n_boot=10, subsets=subsets)
    assert rows[0]["n_train"] == 3


def test_tray_measure_with_stub_segmenter():
    class Stub:
        def segment_boxes(self, img, boxes):
            out = []
            for x0, y0, x1, y1 in boxes:
                m = np.zeros((60, 100), bool)
                m[int(y0):int(y1), int(x0):int(x1)] = True
                out.append(m)
            return out

    metas = [{"image_id": "t#1", "species": "s", "bbox": [10, 10, 40, 10], "length_cm": 10.0, "px_per_cm": None},
             {"image_id": "t#2", "species": "s", "bbox": [10, 30, 20, 10], "length_cm": None, "px_per_cm": None}]
    rows = measure_tray(Image.new("RGB", (100, 60)), metas, Stub())
    assert len(rows) == 1  # only the labelled fish
    assert rows[0]["length_cm_est"] is None  # no scale in the metadata
    assert 3.5 < rows[0]["implied_px_per_cm"] < 4.5
    assert implied_scale_spread(rows)["n"] == 1
    assert xywh_to_xyxy([1, 2, 3, 4]) == [1.0, 2.0, 4.0, 6.0]


def test_tray_measure_uses_scale_from_metadata():
    class Stub:
        def segment_boxes(self, img, boxes):
            m = np.zeros((60, 100), bool)
            m[10:20, 10:50] = True
            return [m]

    meta = {"image_id": "t#1", "species": "s", "bbox": [10, 10, 40, 10], "length_cm": 10.0, "px_per_cm": 4.0}
    row = measure_tray(Image.new("RGB", (100, 60)), [meta], Stub())[0]
    assert abs(row["length_cm_est"] - row["length_px"] / 4.0) < 1e-9


@pytest.mark.skipif(not SPLIT.exists(), reason="split file not present")
def test_taxa_file_matches_split_classes():
    classes = json.loads(SPLIT.read_text())["classes"]
    taxa = yaml.safe_load((REPO / "configs" / "species_taxa.yaml").read_text())
    assert set(taxa) == set(classes)
    for name, t in taxa.items():
        assert t["genus"] + " " + t["species"] == name
        assert t["family"] and t["order"] and t["common"]


@pytest.mark.skipif(not (SPLIT.exists() and KSHOT.exists()), reason="split files not present")
def test_saved_kshot_subsets_are_inside_train_and_nested():
    split = json.loads(SPLIT.read_text())
    ks = json.loads(KSHOT.read_text())
    n_train = split["counts"]["train"]
    assert ks["n_items"] == n_train == len(ks["train_annotation_ids"])
    assert set(ks["ks"]) == {1, 5, 10, 25} and set(ks["seeds"]) == {0, 1, 2}
    for seed in ks["seeds"]:
        sets = [set(ks["subsets"][str(k)][str(seed)]) for k in ks["ks"]]
        assert all(a <= b for a, b in zip(sets, sets[1:]))
        assert max(sets[-1]) < n_train
    assert all(not v for v in ks["short_classes"].values())  # every class has at least 25 training images


@pytest.mark.skipif(not SPLIT.exists(), reason="split file not present")
def test_split_has_no_tray_overlap_and_meets_protocol_filter():
    s = json.loads(SPLIT.read_text())
    assert min(s["per_class_counts"]["train"].values()) >= s["config"]["min_train_per_species"]
    trays = [set(s["trays"][p]) for p in ("train", "val", "test")]
    assert not (trays[0] & trays[1] or trays[0] & trays[2] or trays[1] & trays[2])
