"""Fit k-shot and full-data classifiers on saved features, plus cross-setting evaluation.

    python -m src.train.fit_kshot --config configs/species.yaml
Reads <features_dir>/<backbone>/<dataset>_{train,test}.npz for every backbone in the config.
Writes <results_dir>/kshot_<backbone>.json and cross_setting_<backbone>.json (CPU only).
Perturbed test features (extract_features --perturb) are scored if present.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.common.io import load_features, load_yaml, save_json
from src.species.classifiers import make_classifier
from src.species.evaluate import cross_setting, perturbation_drops, run_kshot
from src.train.extract_features import feature_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/species.yaml")
    ap.add_argument("--backbones", nargs="*", default=None)
    ap.add_argument("--perturbation-only", action="store_true",
                    help="score the perturbed features only; keep the k-shot files already written")
    a = ap.parse_args(argv)
    cfg = load_yaml(a.config)
    res = Path(cfg["results_dir"])
    from src.data.registry import class_names

    num_classes = len(class_names(cfg["dataset"]))
    kshot_file = Path(cfg.get("root", "data")) / "splits" / f"{cfg['dataset']}_kshot.json"
    subsets = json.loads(kshot_file.read_text())["subsets"] if kshot_file.exists() else None
    for bb in a.backbones or cfg["backbones"]:
        p_tr = feature_path(cfg["features_dir"], bb, cfg["dataset"], cfg["train_split"])
        p_te = feature_path(cfg["features_dir"], bb, cfg["dataset"], cfg["test_split"])
        if not (p_tr.exists() and p_te.exists()):
            print(f"skip {bb}: features missing ({p_tr}, {p_te})")
            continue
        Xtr, ytr, mtr = load_features(p_tr)
        Xte, yte, mte = load_features(p_te)
        k = cfg["kshot"]
        cs = cfg["cross_setting"]
        rows = []
        if not a.perturbation_only:
            rows = run_kshot(Xtr, ytr, Xte, yte, num_classes, k["classifiers"], list(k["ks"]) + [None], k["seeds"],
                             k["n_boot"], k.get("clf_kwargs"), subsets)
            save_json({"backbone": bb, "dataset": cfg["dataset"], "rows": rows}, res / f"kshot_{bb}.json")
        Xall = np.concatenate([Xtr, Xte])
        yall = np.concatenate([ytr, yte])
        sall = np.concatenate([mtr["setting"], mte["setting"]])
        if a.perturbation_only:
            pass
        elif len(np.unique(sall)) < 2:
            # With one capture setting the diagonal split is by image, not by tray, and it pools the test split.
            print(f"skip cross-setting for {bb}: only one capture setting present")
        else:
            save_json({"backbone": bb, "rows": cross_setting(Xall, yall, sall, num_classes, cs["classifier"], cs["k"], cs["seed"], k["n_boot"])},
                      res / f"cross_setting_{bb}.json")
        pert = {}
        for name in cfg["perturbation"]["names"]:
            for sev in cfg["perturbation"]["severities"]:
                p = feature_path(cfg["features_dir"], bb, cfg["dataset"], cfg["test_split"], (name, sev))
                if p.exists():
                    pert[(name, sev)] = load_features(p)[0]
        if pert:
            clf = make_classifier(cs["classifier"], num_classes).fit(Xtr, ytr)
            save_json({"backbone": bb, "rows": perturbation_drops(clf, Xte, yte, pert, num_classes)}, res / f"perturbation_{bb}.json")
        print(f"done {bb}: {len(rows)} k-shot rows")


if __name__ == "__main__":
    main()
