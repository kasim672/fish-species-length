"""Exit status 0 when the outputs of an experiment step are complete, 1 otherwise. Used by scripts/run_all_experiments.sh.

    python -m src.train.step_status features --config configs/species.yaml --splits train test
    python -m src.train.step_status features --config configs/species.yaml --splits test --perturb
    python -m src.train.step_status results  --config configs/species.yaml --kind kshot|perturbation|zeroshot
    python -m src.train.step_status json FILE [FILE ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.common.io import load_yaml
from src.train.extract_features import feature_path, features_complete


def feature_files(cfg: dict, splits, perturb: bool) -> list[tuple[Path, str]]:
    out = []
    for bb in cfg["backbones"]:
        for s in splits:
            if perturb:
                runs = [(n, v) for n in cfg["perturbation"]["names"] for v in cfg["perturbation"]["severities"]]
            else:
                runs = [None]
            out += [(feature_path(cfg["features_dir"], bb, cfg["dataset"], s, r), s) for r in runs]
    return out


def json_complete(path, min_rows: int = 0) -> bool:
    p = Path(path)
    if not p.is_file():
        return False
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError):
        return False
    rows = data.get("rows") if isinstance(data, dict) else None
    return len(rows) >= min_rows if rows is not None else bool(data)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["features", "results", "json"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--config", default="configs/species.yaml")
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--perturb", action="store_true")
    ap.add_argument("--kind", choices=["kshot", "perturbation", "zeroshot"])
    a = ap.parse_args(argv)
    if a.what == "json":
        return 0 if a.files and all(json_complete(f) for f in a.files) else 1
    cfg = load_yaml(a.config)
    if a.what == "features":
        from src.data.registry import split_size

        missing = [str(p) for p, s in feature_files(cfg, a.splits, a.perturb)
                   if not features_complete(p, split_size(cfg["dataset"], s, cfg.get("root", "data")))]
        for m in missing[:5]:
            print("incomplete:", m)
        if missing:
            print(f"{len(missing)} feature files incomplete or missing")
        return 1 if missing else 0
    res = Path(cfg["results_dir"])
    if a.kind == "zeroshot":
        return 0 if json_complete(res / "zeroshot_bioclip.json") else 1
    n_pert = len(cfg["perturbation"]["names"]) * len(cfg["perturbation"]["severities"])
    need = {"kshot": (lambda bb: res / f"kshot_{bb}.json", 1),
            "perturbation": (lambda bb: res / f"perturbation_{bb}.json", n_pert)}[a.kind]
    return 0 if all(json_complete(need[0](bb), need[1]) for bb in cfg["backbones"]) else 1


if __name__ == "__main__":
    sys.exit(main())
