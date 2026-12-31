#!/usr/bin/env python
"""Summary tables and figures from the result files of the experiments. Writes only new files.

    python scripts/summarise_results.py [--out results/summary] [--figures figures/results]

Reads results/species, results/species_autofish and results/length. Tables are CSV files in --out, figures are
PNG files in --figures. Every value is read from a result file; nothing is estimated here except means and
standard deviations over seeds and paired differences between backbones.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

BACKBONES = ("bioclip", "dinov2_s", "vit_s16", "resnet50")


def _load(path: Path):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else None


def _mean_std(values) -> tuple[float, float]:
    v = np.asarray(values, float)
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    cols = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ species


def zeroshot_table(species_dir: Path, class_names=None) -> tuple[list[dict], list[dict]]:
    """One overall row (top-1, macro-F1, 95% CI) and one row per species with recall."""
    d = _load(Path(species_dir) / "zeroshot_bioclip.json")
    if d is None:
        return [], []
    overall = [{"dataset": d.get("dataset"), "top1": d["top1"], "top1_ci_lo": d["top1_ci95"][0],
                "top1_ci_hi": d["top1_ci95"][1], "macro_f1": d["macro_f1"], "macro_f1_ci_lo": d["macro_f1_ci95"][0],
                "macro_f1_ci_hi": d["macro_f1_ci95"][1]}]
    rec = d.get("per_class_recall", [])
    per = [{"species": (class_names[i] if class_names else str(i)), "recall": r} for i, r in enumerate(rec)]
    return overall, per


def kshot_table(species_dir: Path) -> list[dict]:
    """Per backbone, classifier, k: mean and std over seeds, and the mean of the per-seed bootstrap bounds.

    k = 'all' is the full training pool. The bootstrap interval is over test crops and belongs to one seed;
    the mean of the lower and upper bounds is reported next to the seed spread.
    """
    out = []
    for bb in BACKBONES:
        d = _load(Path(species_dir) / f"kshot_{bb}.json")
        if d is None:
            continue
        groups = defaultdict(list)
        for r in d["rows"]:
            groups[(r["classifier"], "all" if r["k"] is None else r["k"])].append(r)
        for (clf, k), rows in sorted(groups.items(), key=lambda kv: (kv[0][0], 10 ** 6 if kv[0][1] == "all" else kv[0][1])):
            t_m, t_s = _mean_std([r["top1"] for r in rows])
            f_m, f_s = _mean_std([r["macro_f1"] for r in rows])
            out.append({"backbone": bb, "classifier": clf, "k": k, "n_seeds": len(rows), "top1_mean": t_m,
                        "top1_sd": t_s, "top1_ci_lo_mean": float(np.mean([r["top1_ci95"][0] for r in rows])),
                        "top1_ci_hi_mean": float(np.mean([r["top1_ci95"][1] for r in rows])), "macro_f1_mean": f_m,
                        "macro_f1_sd": f_s, "n_test": rows[0]["n"]})
    return out


def paired_differences(species_dir: Path, ref: str = "bioclip", classifier: str = "logreg",
                       metric: str = "top1") -> list[dict]:
    """Paired per-seed difference (ref minus other backbone) per k: mean, sd and the per-seed values."""
    data = {}
    for bb in BACKBONES:
        d = _load(Path(species_dir) / f"kshot_{bb}.json")
        if d is not None:
            data[bb] = {(r["classifier"], "all" if r["k"] is None else r["k"], r["seed"]): r[metric] for r in d["rows"]}
    out = []
    if ref not in data:
        return out
    for bb, vals in data.items():
        if bb == ref:
            continue
        ks = sorted({k for (c, k, _) in vals if c == classifier}, key=lambda k: 10 ** 6 if k == "all" else k)
        for k in ks:
            seeds = sorted(s for (c, kk, s) in vals if c == classifier and kk == k and (classifier, k, s) in data[ref])
            diffs = [data[ref][(classifier, k, s)] - vals[(classifier, k, s)] for s in seeds]
            if diffs:
                m, sd = _mean_std(diffs)
                out.append({"reference": ref, "other": bb, "classifier": classifier, "k": k, "metric": metric,
                            "mean_diff": m, "sd_diff": sd, "min_diff": min(diffs), "max_diff": max(diffs),
                            "per_seed": ";".join(f"{x:.4f}" for x in diffs)})
    return out


def per_species_recall(species_dir: Path, class_names=None, classifier: str = "logreg") -> list[dict]:
    """Per-species recall at full data (k = all), seed-averaged, for every backbone."""
    out = []
    for bb in BACKBONES:
        d = _load(Path(species_dir) / f"kshot_{bb}.json")
        if d is None:
            continue
        rows = [r for r in d["rows"] if r["classifier"] == classifier and r["k"] is None and "per_class_recall" in r]
        if not rows:
            continue
        rec = np.mean([r["per_class_recall"] for r in rows], axis=0)
        for i, v in enumerate(rec):
            out.append({"backbone": bb, "species": class_names[i] if class_names else str(i), "recall": float(v),
                        "n_seeds": len(rows)})
    return out


def perturbation_table(species_dir: Path) -> list[dict]:
    """Accuracy drop in percentage points per backbone, family and severity (full-data classifier)."""
    out = []
    for bb in BACKBONES:
        d = _load(Path(species_dir) / f"perturbation_{bb}.json")
        if d is None:
            continue
        for r in d["rows"]:
            out.append({"backbone": bb, "family": r["perturbation"], "severity": r["severity"],
                        "clean_top1": r["clean_top1"], "top1": r["top1"], "drop_pp": 100.0 * r["top1_drop"],
                        "macro_f1": r["macro_f1"]})
    return out


def severity5_table(rows: list[dict]) -> list[dict]:
    """Severity-5 drop per family and backbone, ranked by the mean drop over backbones (H4)."""
    by = defaultdict(dict)
    for r in rows:
        if r["severity"] == 5:
            by[r["family"]][r["backbone"]] = r["drop_pp"]
    out = [{"family": fam, **{bb: v.get(bb) for bb in BACKBONES}, "mean_over_backbones": float(np.mean(list(v.values())))}
           for fam, v in by.items()]
    return sorted(out, key=lambda x: -x["mean_over_backbones"])


# ------------------------------------------------------------------ length


def _flat(prefix: str, obj, out: dict) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flat(f"{prefix}.{k}" if prefix else k, v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool) or obj is None:
        out[prefix] = obj
    elif isinstance(obj, list) and all(isinstance(x, (int, float)) for x in obj):
        out[prefix] = ";".join(f"{x:.4f}" for x in obj)


def length_table(length_dir: Path) -> list[dict]:
    """Long table (file, measure, value) from every numeric field of the length result files."""
    out = []
    for name in ("synthetic", "synthetic_sam", "tray_test"):
        d = _load(Path(length_dir) / f"{name}.json")
        if d is None:
            continue
        flat: dict = {}
        _flat("", d, flat)
        out += [{"file": name, "measure": k, "value": v} for k, v in flat.items()]
    return out


# ------------------------------------------------------------------ figures


def figure_kshot(tables: dict[str, list[dict]], path: Path, classifier: str = "logreg") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(tables), figsize=(5.2 * len(tables), 3.8), squeeze=False)
    for ax, (title, rows) in zip(axes[0], tables.items()):
        for bb in BACKBONES:
            pts = [r for r in rows if r["backbone"] == bb and r["classifier"] == classifier and r["k"] != "all"]
            if not pts:
                continue
            pts.sort(key=lambda r: r["k"])
            x = [r["k"] for r in pts]
            m = np.array([r["top1_mean"] for r in pts])
            s = np.array([r["top1_sd"] for r in pts])
            ax.errorbar(x, 100 * m, yerr=100 * s, marker="o", capsize=3, label=bb)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25])
        ax.set_xticklabels(["1", "5", "10", "25"])
        ax.set_xlabel("labelled images per species (k)")
        ax.set_ylabel("top-1 accuracy (%), mean and SD over 3 seeds")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_perturbation(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = sorted({r["family"] for r in rows})
    if not fams:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4))
    width = 0.8 / len(BACKBONES)
    for j, bb in enumerate(BACKBONES):
        vals = [next((r["drop_pp"] for r in rows if r["backbone"] == bb and r["family"] == f and r["severity"] == 5), np.nan)
                for f in fams]
        ax.bar(np.arange(len(fams)) + j * width, vals, width, label=bb)
    ax.set_xticks(np.arange(len(fams)) + 0.4 - width / 2)
    ax.set_xticklabels(fams, rotation=30, ha="right")
    ax.set_ylabel("top-1 drop at severity 5 (percentage points)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main


def _class_names(dataset: str):
    p = REPO / "data" / "splits" / f"{dataset}_split.json"
    return _load(p).get("classes") if p.is_file() else None


def run(species_dir, autofish_dir, length_dir, out_dir, fig_dir) -> list[Path]:
    out_dir, fig_dir = Path(out_dir), Path(fig_dir)
    written = []

    def emit(name, rows):
        p = out_dir / name
        write_csv(p, rows)
        written.append(p)

    names = _class_names("deepfish_market")
    zs, zs_per = zeroshot_table(species_dir, names)
    emit("zeroshot_bioclip.csv", zs)
    emit("zeroshot_bioclip_per_species.csv", zs_per)
    kt = kshot_table(species_dir)
    emit("kshot_deepfish_market.csv", kt)
    for clf in ("logreg", "ncm", "knn"):
        emit(f"paired_diff_bioclip_{clf}_deepfish_market.csv", paired_differences(species_dir, classifier=clf))
    emit("per_species_recall_full_data.csv", per_species_recall(species_dir, names))
    pt = perturbation_table(species_dir)
    emit("perturbation_drop.csv", pt)
    emit("perturbation_severity5.csv", severity5_table(pt))
    kta = kshot_table(autofish_dir)
    emit("kshot_autofish.csv", kta)
    for clf in ("logreg", "ncm", "knn"):
        emit(f"paired_diff_bioclip_{clf}_autofish.csv", paired_differences(autofish_dir, classifier=clf))
    emit("per_species_recall_full_data_autofish.csv", per_species_recall(autofish_dir, _class_names("autofish")))
    zsa, _ = zeroshot_table(autofish_dir)
    if zsa:
        emit("zeroshot_bioclip_autofish.csv", zsa)
    emit("length.csv", length_table(length_dir))
    tables = {t: r for t, r in (("DeepFish market trays", kt), ("AutoFish (4 species)", kta)) if r}
    if tables:
        p = fig_dir / "kshot_curves.png"
        figure_kshot(tables, p)
        written.append(p)
    if pt:
        p = fig_dir / "perturbation_severity5.png"
        figure_perturbation(pt, p)
        written.append(p)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--species", default=str(REPO / "results" / "species"))
    ap.add_argument("--autofish", default=str(REPO / "results" / "species_autofish"))
    ap.add_argument("--length", default=str(REPO / "results" / "length"))
    ap.add_argument("--out", default=str(REPO / "results" / "summary"))
    ap.add_argument("--figures", default=str(REPO / "figures" / "results"))
    a = ap.parse_args(argv)
    for p in run(a.species, a.autofish, a.length, a.out, a.figures):
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
