"""Build a tiny data root for smoke runs of scripts/run_all_experiments.sh.

    python scripts/make_smoke_root.py deepfish_market --out /tmp/fish_smoke --n 8

Writes <out>/<dataset>/data/splits/{<dataset>_split.json,<dataset>_kshot.json} with N instances per split (chosen
round-robin over the classes so that classes are present), links the raw data, and writes
<out>/<dataset>.yaml, a copy of the species configuration that points to the smoke folders, has one
perturbation family at severity 1, and does not touch results/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.registry import SPLITS, get_dataset, make_kshot_subsets  # noqa: E402


def pick_round_robin(labels: list[int], n: int) -> list[int]:
    """Positions of up to n items, taking one class after another so that as many classes as possible appear."""
    by_class: dict[int, list[int]] = {}
    for i, c in enumerate(labels):
        by_class.setdefault(c, []).append(i)
    chosen, queues = [], [list(v) for _, v in sorted(by_class.items())]
    while len(chosen) < n and any(queues):
        for q in queues:
            if q and len(chosen) < n:
                chosen.append(q.pop(0))
    return sorted(chosen)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--out", default="/tmp/fish_smoke")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--config", default=str(REPO / "configs" / "species.yaml"))
    a = ap.parse_args(argv)
    out = Path(a.out) / a.dataset
    root = out / "data"
    (root / "splits").mkdir(parents=True, exist_ok=True)
    (root / "raw").mkdir(exist_ok=True)
    link = root / "raw" / a.dataset
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to((REPO / "data" / "raw" / a.dataset).resolve())
    real = json.loads((REPO / "data" / "splits" / f"{a.dataset}_split.json").read_text())
    ann = {}
    for s in SPLITS:
        ds = get_dataset(a.dataset, s, root=REPO / "data")
        picks = pick_round_robin(ds.labels, a.n)
        ann[s] = [ds.records[i]["annotation_id"] for i in picks]
        if s == "train":
            train_labels = [ds.labels[i] for i in picks]
    info = {**real, "annotation_ids": ann, "counts": {s: len(v) for s, v in ann.items()}, "smoke": True}
    info.pop("trays", None)
    info.pop("per_class_counts", None)
    (root / "splits" / f"{a.dataset}_split.json").write_text(json.dumps(info))
    kshot = make_kshot_subsets(train_labels, ks=[1, 5, 10, 25], seeds=[0, 1, 2])
    kshot.update({"dataset": a.dataset, "train_annotation_ids": ann["train"]})
    (root / "splits" / f"{a.dataset}_kshot.json").write_text(json.dumps(kshot))
    cfg = yaml.safe_load(Path(a.config).read_text())
    cfg.update({"dataset": a.dataset, "root": str(root), "features_dir": str(out / "features"),
                "results_dir": str(out / "results")})
    cfg["perturbation"] = {**cfg["perturbation"], "names": cfg["perturbation"]["names"][:1], "severities": [1]}
    cfg["kshot"] = {**cfg["kshot"], "n_boot": 20}
    cfg_path = Path(a.out) / f"{a.dataset}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"smoke root {root}; config {cfg_path}; counts {info['counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
