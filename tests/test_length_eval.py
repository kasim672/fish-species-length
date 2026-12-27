"""Tests of src.size.evaluate on synthetic inputs (no real pictures, no weights)."""
import csv

import numpy as np
import pytest

from src.size.evaluate import (TRAY_MEANING, cluster_bootstrap_mape, evaluate_field, evaluate_synthetic,
                               evaluate_tray_rows, length_errors, loo_scale_predictions, main, rank_correlations)
from src.size.synthetic import render_fish


def test_length_errors_known_values():
    e = length_errors([11.0, 18.0], [10.0, 20.0])
    assert e["n"] == 2
    assert e["mae_cm"] == pytest.approx(1.5)
    assert e["mape"] == pytest.approx((0.1 + 0.1) / 2)
    assert e["bias_cm"] == pytest.approx(-0.5)
    assert e["max_rel_error"] == pytest.approx(0.1)
    assert e["rmse_cm"] == pytest.approx(np.sqrt((1 + 4) / 2))


def test_length_errors_empty_and_invalid():
    assert length_errors([], [])["mae_cm"] is None
    with pytest.raises(ValueError):
        length_errors([1.0], [0.0])
    with pytest.raises(ValueError):
        length_errors([1.0, 2.0], [1.0])


def _rows(scales, lengths_cm, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k, s in enumerate(scales):
        for cm in lengths_cm:
            rows.append({"picture": f"p{k}", "length_cm_label": cm, "length_px": cm * s * (1 + noise * rng.normal())})
    return rows


def test_loo_recovers_labels_when_scale_is_constant_per_picture():
    rows = _rows([10.0, 25.0, 40.0], [12.0, 20.0, 31.0, 45.0])
    preds = loo_scale_predictions(rows)
    assert len(preds) == len(rows)
    assert length_errors([p["length_cm_pred"] for p in preds], [p["length_cm_label"] for p in preds])["mape"] < 1e-9


def test_loo_is_independent_of_absolute_scale_and_excludes_self():
    rows = _rows([10.0], [12.0, 20.0, 31.0])
    rows2 = _rows([77.0], [12.0, 20.0, 31.0])
    a = [p["length_cm_pred"] for p in loo_scale_predictions(rows)]
    b = [p["length_cm_pred"] for p in loo_scale_predictions(rows2)]
    np.testing.assert_allclose(a, b)
    # a wrong label on one fish must not change that fish's own prediction through its own scale
    bad = [dict(r) for r in rows]
    bad[0]["length_cm_label"] = 99.0
    assert loo_scale_predictions(bad)[0]["length_cm_pred"] == pytest.approx(a[0])


def test_loo_skips_pictures_with_one_fish():
    single = [{"picture": "q", "length_cm_label": 12.0, "length_px": 120.0}]
    pair = [{"picture": "p", "length_cm_label": c, "length_px": 20.0 * c} for c in (10.0, 30.0)]
    assert {p["picture"] for p in loo_scale_predictions(single + pair)} == {"p"}
    assert loo_scale_predictions(single) == []


def test_loo_error_grows_with_measurement_noise():
    clean = evaluate_tray_rows(_rows([10, 20, 30, 40, 50], [10, 15, 22, 30, 41], 0.0), n_boot=20)
    noisy = evaluate_tray_rows(_rows([10, 20, 30, 40, 50], [10, 15, 22, 30, 41], 0.15), n_boot=20)
    assert clean["loo"]["mape"] < 1e-9 < noisy["loo"]["mape"]
    assert noisy["loo_mape_ci95_over_pictures"][0] <= noisy["loo"]["mape"] <= noisy["loo_mape_ci95_over_pictures"][1] + 1e-9


def test_rank_correlation_within_picture_is_scale_free():
    rows = _rows([5.0, 50.0, 500.0], [10.0, 14.0, 21.0, 33.0])
    rc = rank_correlations(rows)
    assert rc["within_picture_mean"] == pytest.approx(1.0)
    assert rc["pictures_used"] == 3
    # pooled correlation is reduced by the different scales
    assert rc["pooled_spearman"] < 1.0


def test_rank_correlation_anticorrelated_and_degenerate():
    rows = [{"picture": "a", "length_cm_label": c, "length_px": 100 - c} for c in (10, 20, 30, 40)]
    assert rank_correlations(rows)["within_picture_mean"] == pytest.approx(-1.0)
    assert rank_correlations(rows[:2])["within_picture_mean"] is None


def test_bootstrap_needs_two_pictures():
    assert cluster_bootstrap_mape([{"picture": "a", "length_cm_pred": 1.0, "length_cm_label": 1.0}]) is None


def test_tray_result_states_its_limits():
    res = evaluate_tray_rows(_rows([10.0, 20.0], [10.0, 20.0, 30.0]), n_boot=10)
    assert res["what_this_measures"] == TRAY_MEANING
    assert "not an error in cm against true length" in res["what_this_measures"]


def test_tray_rows_from_measure_tray_with_stub_segmenter():
    from PIL import Image

    from src.size.tray import measure_tray

    class Stub:
        def segment_boxes(self, img, boxes):
            out = []
            for x0, y0, x1, y1 in boxes:
                m = np.zeros((img.height, img.width), bool)
                m[int(y0):int(y1), int(x0):int(x1)] = True
                out.append(m)
            return out

    img = Image.new("RGB", (400, 200))
    metas = [{"image_id": f"i{k}", "species": "x", "bbox": [10, 10 + 40 * k, 20 * (k + 2), 20], "length_cm": 4.0 * (k + 2)}
             for k in range(3)]
    rows = [{**r, "picture": "pic"} for r in measure_tray(img, metas, Stub())]
    assert len(rows) == 3
    res = evaluate_tray_rows(rows, n_boot=5)
    assert res["loo"]["n"] == 3 and res["loo"]["mape"] < 0.05
    assert res["rank_correlation"]["within_picture_mean"] == pytest.approx(1.0)


def test_synthetic_mode_meets_stated_tolerance():
    res = evaluate_synthetic(n=6)
    assert res["failure_rate"] == 0.0
    assert res["full_pipeline"]["n"] == 6
    assert res["full_pipeline"]["mape"] < 0.03
    assert res["scale_step_px_per_cm"]["mape"] < 0.05
    assert "mae_px_per_cm" in res["scale_step_px_per_cm"]


def test_synthetic_counts_missing_markers(monkeypatch):
    import src.size.evaluate as ev
    monkeypatch.setattr("src.size.scale.detect_aruco", lambda *a, **k: None)
    res = ev.evaluate_synthetic(n=3)
    assert res["failures"]["no_marker"] == 3 and res["full_pipeline"]["n"] == 0


def _write_field(tmp_path, n=4):
    imgs = tmp_path / "images"
    imgs.mkdir()
    rows = []
    for i in range(n):
        r = render_fish(i)
        r["image"].save(imgs / f"F{i}.png")
        rows.append({"image_id": f"F{i}", "setting": "controlled" if i % 2 else "market", "scale_reference": "aruco",
                     "length_total_mm": f"{r['length_cm'] * 10:.1f}", "marker_side_mm_measured": "50"})
    rows.append({"image_id": "none", "setting": "market", "scale_reference": "none", "length_total_mm": "200",
                 "marker_side_mm_measured": ""})
    with open(tmp_path / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return tmp_path / "metadata.csv", imgs


def test_field_mode_on_synthetic_field_layout(tmp_path):
    meta, imgs = _write_field(tmp_path)
    res = evaluate_field(meta, imgs, group_by=["setting"])
    assert res["overall"]["n"] == 4
    assert res["skipped"] == {"scale_reference_not_aruco": 1}
    assert res["overall"]["mape"] < 0.03
    assert set(res["by_group"]["setting"]) == {"controlled", "market"}


def test_field_mode_rejects_missing_columns(tmp_path):
    (tmp_path / "m.csv").write_text("image_id,setting\na,b\n")
    with pytest.raises(ValueError, match="lacks columns"):
        evaluate_field(tmp_path / "m.csv", tmp_path)


def test_cli_synthetic_writes_json(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert main(["synthetic", "--n", "2", "--out", str(out)]) == 0
    assert out.exists() and '"mode": "synthetic"' in capsys.readouterr().out


def test_run_tray_with_fake_dataset_and_segmenter(monkeypatch):
    from PIL import Image

    import src.data.registry as reg
    import src.size.evaluate as ev
    import src.size.segment_sam as sam

    class Store:
        def open(self, name):
            return Image.new("RGB", (600, 300))

    class DS:
        store = Store()
        records = [{"file_name": "a.jpg", "bbox": [10, 10 + 60 * k, 30 * (k + 2), 20], "length_cm": 3.0 * (k + 2),
                    "species": "x", "tray": "a", "annotation_id": k} for k in range(3)] + \
                  [{"file_name": "b.jpg", "bbox": [10, 10, 50, 20], "length_cm": 5.0, "species": "x", "tray": "b", "annotation_id": 9},
                   {"file_name": "a.jpg", "bbox": [0, 0, 5, 5], "length_cm": None, "species": "x", "tray": "a", "annotation_id": 10}]

        def _meta(self, r):
            return {**r, "image_id": f"{r['tray']}#{r['annotation_id']}", "px_per_cm": None}

    class Seg:
        def __init__(self, device):
            self.device = device

        def segment_boxes(self, img, boxes):
            out = []
            for x0, y0, x1, y1 in boxes:
                m = np.zeros((img.height, img.width), bool)
                m[int(y0):int(y1), int(x0):int(x1)] = True
                out.append(m)
            return out

    monkeypatch.setattr(reg, "get_dataset", lambda *a, **k: DS())
    monkeypatch.setattr(sam, "MobileSamSegmenter", Seg)
    res = ev.run_tray("test", "mobile_sam", None)
    assert res["pictures"] == 1 and res["loo"]["n"] == 3 and res["loo"]["mape"] < 0.05
    with pytest.raises(ValueError):
        ev.run_tray("test", "classical", None)


def test_synthetic_reports_no_reference_arm():
    from src.size.evaluate import evaluate_synthetic
    res = evaluate_synthetic(n=6, seed0=0, segmenter="classical")
    arm = res["no_reference_fixed_scale"]
    assert arm is not None and arm["n"] >= 1
    assert res["no_reference_scale_px_per_cm"] > 0
