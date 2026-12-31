"""scripts/summarise_results.py on synthetic result files (no data, no models)."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("summarise_results", Path(__file__).resolve().parents[1] / "scripts" / "summarise_results.py")
sr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sr)


def _kshot(path: Path, bb: str, base: float):
    rows = []
    for clf in ("logreg", "ncm"):
        for k in (1, 5, None):
            for seed in (0, 1, 2):
                acc = base + 0.01 * seed + (0.1 if k == 5 else 0.2 if k is None else 0.0)
                rows.append({"classifier": clf, "k": k, "seed": seed, "n_train": 5, "top1": acc,
                             "top1_ci95": [acc - 0.02, acc + 0.02], "macro_f1": acc - 0.05,
                             "macro_f1_ci95": [0.1, 0.2], "n": 100, "per_class_recall": [acc, acc - 0.1],
                             "confusion_matrix": [[1, 0], [0, 1]]})
    (path / f"kshot_{bb}.json").write_text(json.dumps({"backbone": bb, "dataset": "toy", "rows": rows}))


@pytest.fixture()
def root(tmp_path):
    sp, af, ln = tmp_path / "species", tmp_path / "af", tmp_path / "length"
    for d in (sp, af, ln):
        d.mkdir()
    _kshot(sp, "bioclip", 0.5)
    _kshot(sp, "dinov2_s", 0.4)
    _kshot(af, "bioclip", 0.6)
    (sp / "zeroshot_bioclip.json").write_text(json.dumps({"dataset": "toy", "top1": 0.6, "top1_ci95": [0.5, 0.7], "macro_f1": 0.5,
                                                          "macro_f1_ci95": [0.4, 0.6], "per_class_recall": [0.9, 0.3]}))
    pert = [{"perturbation": f, "severity": s, "top1": 0.8 - 0.1 * s, "clean_top1": 0.9, "top1_drop": 0.1 + 0.1 * s,
             "macro_f1": 0.5, "per_class_recall": [1, 0], "confusion_matrix": [[1, 0], [0, 1]]}
            for f in ("occlusion", "gaussian_blur") for s in range(1, 6)]
    (sp / "perturbation_bioclip.json").write_text(json.dumps({"backbone": "bioclip", "rows": pert}))
    (ln / "synthetic.json").write_text(json.dumps({"mode": "synthetic", "failures": {"no_marker": 1, "other": 0},
                                                   "full_pipeline": {"n": 9, "mae_cm": 0.5, "mape": 0.03},
                                                   "no_reference_fixed_scale": None}))
    return tmp_path


def test_kshot_mean_sd_over_seeds(root):
    rows = sr.kshot_table(root / "species")
    r = next(x for x in rows if x["backbone"] == "bioclip" and x["classifier"] == "logreg" and x["k"] == 1)
    assert r["n_seeds"] == 3
    assert r["top1_mean"] == pytest.approx(0.51)
    assert r["top1_sd"] == pytest.approx(0.01)
    assert r["top1_ci_lo_mean"] == pytest.approx(0.49)
    assert any(x["k"] == "all" for x in rows)


def test_paired_difference(root):
    rows = sr.paired_differences(root / "species", classifier="logreg")
    r = next(x for x in rows if x["other"] == "dinov2_s" and x["k"] == 5)
    assert r["mean_diff"] == pytest.approx(0.1)
    assert r["sd_diff"] == pytest.approx(0.0, abs=1e-12)


def test_perturbation_and_severity5(root):
    t = sr.perturbation_table(root / "species")
    assert len(t) == 10 and t[0]["drop_pp"] == pytest.approx(20.0)
    s5 = sr.severity5_table(t)
    assert s5[0]["bioclip"] == pytest.approx(60.0) and s5[0]["dinov2_s"] is None


def test_zeroshot_and_recall(root):
    overall, per = sr.zeroshot_table(root / "species", ["a", "b"])
    assert overall[0]["top1_ci_lo"] == 0.5 and per[1]["species"] == "b"
    rec = sr.per_species_recall(root / "species", ["a", "b"])
    assert {r["species"] for r in rec} == {"a", "b"}
    assert next(r for r in rec if r["species"] == "a" and r["backbone"] == "bioclip")["recall"] == pytest.approx(0.71)


def test_missing_files_give_empty_tables(tmp_path):
    assert sr.kshot_table(tmp_path) == [] and sr.perturbation_table(tmp_path) == []
    assert sr.zeroshot_table(tmp_path) == ([], []) and sr.length_table(tmp_path) == []


def test_length_table_flattens(root):
    rows = sr.length_table(root / "length")
    m = {r["measure"]: r["value"] for r in rows}
    assert m["failures.no_marker"] == 1 and m["full_pipeline.mae_cm"] == 0.5
    assert m["no_reference_fixed_scale"] is None


def test_run_writes_files(root):
    out, fig = root / "summary", root / "fig"
    written = sr.run(root / "species", root / "af", root / "length", out, fig)
    assert (out / "kshot_deepfish_market.csv").is_file() and (fig / "kshot_curves.png").is_file()
    assert (fig / "perturbation_severity5.png").is_file()
    with open(out / "perturbation_severity5.csv") as f:
        assert next(csv.DictReader(f))["family"] == "occlusion"
    assert len(written) >= 10
