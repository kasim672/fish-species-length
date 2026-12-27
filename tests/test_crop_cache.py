"""Crop cache, skip logic and the single-process perturbation loop.

The synthetic tests run without data. The tests marked ``data`` need the downloaded tray pictures and skip otherwise.
They show that the engineering changes of 2026-12-28 (see the deviation log) do not change what a run computes.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.common.io import load_features, save_features
from src.data import crop_cache, registry
from src.data.crop_cache import CropCache, build_cache, cache_dir, crop_box, is_complete
from src.data.registry import get_dataset
from src.data.zipstore import ZipImageStore
from src.species.backbones import Backbone, build_transform
from src.train import extract_features as ef
from tests.test_data import CFG, fake_root  # noqa: F401  (fixture)

REPO = Path(__file__).resolve().parents[1]
NAME = "deepfish_market"


@pytest.fixture()
def built_root(fake_root):  # noqa: F811
    registry.build_splits(NAME, fake_root, CFG)
    return fake_root


def _same(a, b) -> bool:
    return a.size == b.size and a.mode == b.mode == "RGB" and np.array_equal(np.asarray(a), np.asarray(b))


# ---------------------------------------------------------------- cache equals the live crop
@pytest.mark.parametrize("margin", [0.0, 0.05, 0.3])
def test_cached_crops_equal_live_crops_synthetic(built_root, margin):
    build_cache(NAME, ["train", "val", "test"], built_root, margin, log=lambda *_: None)
    for split in ("train", "val", "test"):
        live = get_dataset(NAME, split, root=built_root, margin=margin)
        cached = get_dataset(NAME, split, root=built_root, margin=margin, crop_cache=True)
        assert len(live) == len(cached) > 0
        for i in range(len(live)):
            a, la, ma = live[i]
            b, lb, mb = cached[i]
            assert _same(a, b), f"{split} instance {i} differs"
            assert la == lb and ma == mb


def test_each_picture_is_decoded_once(built_root, monkeypatch):
    calls = []
    original = ZipImageStore.open
    monkeypatch.setattr(ZipImageStore, "open", lambda self, f: (calls.append(f), original(self, f))[1])
    out = build_cache(NAME, ["train", "val", "test"], built_root, 0.05, log=lambda *_: None)
    assert len(calls) == len(set(calls)) == out["pictures_decoded"]
    calls.clear()
    get_dataset(NAME, "test", root=built_root, crop_cache=True)[0]
    assert calls == [], "reading from the cache must not open a tray picture"


def test_crop_box_clips_to_the_picture():
    assert crop_box(100, 50, [0, 0, 100, 50], 0.05) == (0, 0, 100, 50)
    assert crop_box(100, 50, [10, 10, 20, 20], 0.0) == (10, 10, 30, 30)


def test_incomplete_cache_is_detected(built_root):
    d = cache_dir(built_root, NAME, 0.05, "test")
    ids = [r["annotation_id"] for r in get_dataset(NAME, "test", root=built_root).records]
    assert not is_complete(d, ids)
    with pytest.raises(FileNotFoundError):
        get_dataset(NAME, "test", root=built_root, crop_cache=True)
    build_cache(NAME, ["test"], built_root, 0.05, log=lambda *_: None)
    assert is_complete(d, ids)
    (d / "crops.u8").write_bytes(b"truncated")
    assert not is_complete(d, ids)
    with pytest.raises(ValueError):
        CropCache(d)


def test_cache_is_rebuilt_only_when_asked(built_root):
    first = build_cache(NAME, ["test"], built_root, 0.05, log=lambda *_: None)
    again = build_cache(NAME, ["test"], built_root, 0.05, log=lambda *_: None)
    assert first["built"] == ["test"] and again["built"] == []
    assert build_cache(NAME, ["test"], built_root, 0.05, overwrite=True, log=lambda *_: None)["built"] == ["test"]


# ---------------------------------------------------------------- feature files and skip logic
def _write(path, n=4, nan=False):
    X = np.ones((n, 3), np.float32)
    if nan:
        X[1, 1] = np.nan
    save_features(path, X, np.zeros(n, int), {"image_id": np.arange(n).astype(str), "setting": np.array([""] * n)})


def test_features_complete_checks_rows_and_nan(tmp_path):
    p = tmp_path / "f.npz"
    assert not ef.features_complete(p, 4)
    _write(p)
    assert ef.features_complete(p, 4) and ef.features_complete(p)
    assert not ef.features_complete(p, 5)
    _write(p, nan=True)
    assert not ef.features_complete(p, 4)
    p.write_bytes(b"not a zip")
    assert not ef.features_complete(p, 4)


class _Fake:
    """Stand-in for a backbone: pad-to-square preprocessing as in the real code and a fixed pooling as encoder."""

    @staticmethod
    def make() -> Backbone:
        mean, std = (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)
        model = torch.nn.Linear(1, 1)
        enc = lambda x: torch.nn.functional.adaptive_avg_pool2d(x, 3).flatten(1)  # noqa: E731
        return Backbone("fake", model, enc, build_transform(mean, std, 32, "pad"), 27, mean, std, 32)


def _cfg(tmp_path, root, names=("gaussian_blur", "occlusion"), severities=(1, 3)):
    cfg = {"backbones": ["fake"], "resize_mode": "pad", "batch_size": 4, "amp": False,
           "features_dir": str(tmp_path / "feat"), "results_dir": str(tmp_path / "res"), "dataset": NAME,
           "root": str(root), "train_split": "train", "test_split": "test",
           "perturbation": {"names": list(names), "severities": list(severities), "seed": 0}}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path, cfg


def test_extraction_skips_complete_files_and_overwrite_forces(built_root, tmp_path, monkeypatch):
    path, cfg = _cfg(tmp_path, built_root)
    loads = []
    monkeypatch.setattr(ef, "load_backbone", lambda *a, **k: (loads.append(a), _Fake.make())[1])
    argv = ["--config", str(path), "--backbone", "fake", "--split", "train", "test", "--device", "cpu"]
    ef.main(argv)
    assert len(loads) == 1
    out = ef.feature_path(cfg["features_dir"], "fake", NAME, "test")
    assert ef.features_complete(out, registry.split_size(NAME, "test", built_root))
    mtime = out.stat().st_mtime_ns
    ef.main(argv)
    assert len(loads) == 1 and out.stat().st_mtime_ns == mtime, "a complete run must be skipped without loading the model"
    ef.main(argv + ["--overwrite"])
    assert len(loads) == 2 and out.stat().st_mtime_ns != mtime
    out.write_bytes(b"cut off")
    ef.main(argv)
    assert len(loads) == 3 and ef.features_complete(out)


def test_extraction_uses_cache_and_gives_same_features(built_root, tmp_path, monkeypatch):
    path, cfg = _cfg(tmp_path, built_root)
    monkeypatch.setattr(ef, "load_backbone", lambda *a, **k: _Fake.make())
    base = ["--config", str(path), "--backbone", "fake", "--split", "test", "--device", "cpu"]
    ef.main(base + ["--no-cache"])
    out = ef.feature_path(cfg["features_dir"], "fake", NAME, "test")
    X_live = load_features(out)[0]
    build_cache(NAME, ["test"], built_root, 0.05, log=lambda *_: None)
    ef.main(base + ["--overwrite"])
    X_cached = load_features(out)[0]
    assert np.array_equal(X_live, X_cached)


def test_perturbation_grid_equals_per_run_path(built_root, tmp_path, monkeypatch):
    """E4: one process over all families and severities gives the features of one run per family and severity."""
    path, cfg = _cfg(tmp_path, built_root)
    monkeypatch.setattr(ef, "load_backbone", lambda *a, **k: _Fake.make())
    split = "test"
    build_cache(NAME, [split], built_root, 0.05, log=lambda *_: None)
    old_cfg = {**cfg, "features_dir": str(tmp_path / "old")}
    runs = [(n, s) for n in cfg["perturbation"]["names"] for s in cfg["perturbation"]["severities"]]
    bb = _Fake.make()
    live = get_dataset(NAME, split, root=built_root)  # old path: tray pictures, one pass per run
    for r in runs:
        X, y, meta = ef.extract_dataset(bb, live, 4, False, r, 0)
        save_features(ef.feature_path(old_cfg["features_dir"], "fake", NAME, split, r), X, y, meta)
    ef.main(["--config", str(path), "--backbone", "fake", "--split", split, "--perturb-all", "--device", "cpu"])
    for r in runs:
        old = load_features(ef.feature_path(old_cfg["features_dir"], "fake", NAME, split, r))
        new = load_features(ef.feature_path(cfg["features_dir"], "fake", NAME, split, r))
        assert np.array_equal(old[0], new[0]), r
        assert np.array_equal(old[1], new[1]) and all(np.array_equal(old[2][k], new[2][k]) for k in old[2])


def test_step_status_reports_missing_and_complete(built_root, tmp_path, monkeypatch):
    from src.train import step_status

    path, cfg = _cfg(tmp_path, built_root)
    args = ["features", "--config", str(path), "--splits", "test"]
    assert step_status.main(args) == 1
    monkeypatch.setattr(ef, "load_backbone", lambda *a, **k: _Fake.make())
    ef.main(["--config", str(path), "--backbone", "fake", "--split", "test", "--device", "cpu"])
    assert step_status.main(args) == 0
    assert step_status.main(args + ["--perturb"]) == 1


# ---------------------------------------------------------------- real data
REAL = REPO / "data"
HAVE_REAL = (REAL / "splits" / f"{NAME}_split.json").exists() and any((REAL / "raw" / NAME).glob("fish_tray_images*.zip"))
needs_data = pytest.mark.skipif(not HAVE_REAL, reason="DeepFish pictures or split file not present")


@needs_data
@pytest.mark.data
def test_cached_crops_equal_live_crops_real_data():
    """Every test-split instance and a random sample of 150 train instances."""
    build_cache(NAME, ["train", "test"], REAL, 0.05, log=lambda *_: None)
    live_test = get_dataset(NAME, "test", root=REAL)
    cached_test = get_dataset(NAME, "test", root=REAL, crop_cache=True)
    assert len(live_test) == len(cached_test) == registry.split_size(NAME, "test", REAL)
    for i in range(len(live_test)):
        assert _same(live_test[i][0], cached_test[i][0]), f"test instance {i}"
    live_train = get_dataset(NAME, "train", root=REAL)
    cached_train = get_dataset(NAME, "train", root=REAL, crop_cache=True)
    for i in random.Random(0).sample(range(len(live_train)), 150):
        assert _same(live_train[i][0], cached_train[i][0]), f"train instance {i}"


def _first(ds, n):
    ds.records, ds.labels = ds.records[:n], ds.labels[:n]
    return ds


@needs_data
@pytest.mark.data
def test_real_backbone_features_identical_on_8_crops_old_path_vs_cache_and_grid():
    """BioCLIP features of 8 test crops: old path (tray picture, one run per perturbation) against crop cache and one-process loop."""
    from src.species.backbones import load_backbone

    build_cache(NAME, ["test"], REAL, 0.05, log=lambda *_: None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        bb = load_backbone("bioclip", device, "pad")
    except Exception as e:  # weights not in the cache
        pytest.skip(f"BioCLIP weights not available offline: {type(e).__name__}")
    old = _first(get_dataset(NAME, "test", root=REAL), 8)
    new = _first(get_dataset(NAME, "test", root=REAL, crop_cache=True), 8)
    runs = [None, ("gaussian_blur", 3), ("occlusion", 5)]
    images, labels, meta = ef.load_clean(new)
    grid = {}
    for r in runs:
        X_old = ef.extract_dataset(bb, old, 4, False, r, 0)[0]
        X_new = ef.extract_dataset(bb, new, 4, False, r, 0)[0]
        X_grid = ef._featurize(bb, ef._perturbed(images, r, 0), 4, False)
        assert np.array_equal(X_old, X_new), f"cache differs for {r}"
        assert np.array_equal(X_old, X_grid), f"grid differs for {r}"
        grid[r] = X_old
    assert not np.array_equal(grid[None], grid[("occlusion", 5)])
