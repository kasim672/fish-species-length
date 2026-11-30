"""fit_kshot: the cross-setting evaluation is skipped with one capture setting and written with two."""
import sys

import numpy as np
import pytest
import yaml

from src.common.io import save_features
from src.train import fit_kshot
from src.train.extract_features import feature_path


def _setup(tmp_path, monkeypatch, settings_train, settings_test):
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(3, 8)) * 5
    for split, settings in (("train", settings_train), ("test", settings_test)):
        y = np.tile(np.arange(3), len(settings) // 3 + 1)[: len(settings)]
        X = centres[y] + rng.normal(size=(len(y), 8))
        save_features(feature_path(tmp_path / "feat", "tiny", "toy", split), X, y,
                      {"image_id": np.arange(len(y)), "setting": np.asarray(settings)})
    cfg = {"backbones": ["tiny"], "features_dir": str(tmp_path / "feat"), "results_dir": str(tmp_path / "res"),
           "dataset": "toy", "root": str(tmp_path), "train_split": "train", "test_split": "test",
           "kshot": {"ks": [1], "seeds": [0], "classifiers": ["ncm"], "n_boot": 5},
           "cross_setting": {"classifier": "ncm", "k": None, "seed": 0},
           "perturbation": {"names": [], "severities": []}}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr("src.data.registry.class_names", lambda name, root="data": ["a", "b", "c"])
    monkeypatch.setattr(sys, "argv", ["fit_kshot", "--config", str(path)])
    return tmp_path / "res"


def test_single_setting_skips_cross_setting(tmp_path, monkeypatch, capsys):
    res = _setup(tmp_path, monkeypatch, ["tray"] * 30, ["tray"] * 18)
    fit_kshot.main()
    assert "only one capture setting present" in capsys.readouterr().out
    assert (res / "kshot_tiny.json").exists()
    assert not (res / "cross_setting_tiny.json").exists()


def test_two_settings_write_cross_setting(tmp_path, monkeypatch, capsys):
    res = _setup(tmp_path, monkeypatch, ["a", "b"] * 15, ["a", "b"] * 9)
    fit_kshot.main()
    assert "skip cross-setting" not in capsys.readouterr().out
    assert (res / "cross_setting_tiny.json").exists()
