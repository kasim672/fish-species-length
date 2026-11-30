"""Deterministic measurement tests for src.size on synthetic renders with known fish length.

Tolerances (stated, not fitted to a model): classical segmentation with an ArUco scale must give
per-image relative error <= 6 % and mean absolute percentage error <= 3 % over 12 renders.
MobileSAM tests run only when the checkpoint and vendored source exist under data/.
"""
import numpy as np
import pytest

from src.size.length import estimate_length, mask_length_px, skeleton_length_px
from src.size.scale import detect_aruco, px_per_cm_from_marker
from src.size.segment_classical import segment_classical
from src.size.synthetic import render_fish

PER_IMAGE_REL_TOL = 0.06
MAPE_TOL = 0.03
SEEDS = list(range(12))


def test_render_is_deterministic():
    a, b = render_fish(3), render_fish(3)
    assert np.array_equal(np.asarray(a["image"]), np.asarray(b["image"]))
    assert a["length_cm"] == b["length_cm"]


def test_render_ground_truth_consistent():
    r = render_fish(1)
    ys, xs = np.nonzero(r["mask"])
    extent_px = np.hypot(np.ptp(xs), np.ptp(ys))
    assert extent_px > 0.3 * min(r["image"].size)
    assert abs(r["length_cm"] * r["px_per_cm"] - mask_length_px(r["mask"])) / (r["length_cm"] * r["px_per_cm"]) < 0.03


def test_aruco_scale_matches_render():
    for seed in (0, 1, 2):
        r = render_fish(seed)
        det = detect_aruco(r["image"])
        assert det is not None
        assert abs(px_per_cm_from_marker(det, 50.0) - r["px_per_cm"]) / r["px_per_cm"] < 0.02


def test_aruco_absent_returns_none():
    r = render_fish(0, with_marker=False)
    assert detect_aruco(r["image"]) is None


def test_mask_length_px_known_rectangle():
    m = np.zeros((100, 200), bool)
    m[40:60, 20:180] = True
    assert mask_length_px(m) == pytest.approx(159.0, abs=2.0)
    assert mask_length_px(m, method="pca") == pytest.approx(159.0, abs=3.0)


def test_mask_length_px_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        mask_length_px(np.zeros((10, 10), bool))


def test_skeleton_length_straight_bar():
    m = np.zeros((60, 200), bool)
    m[25:35, 10:190] = True
    assert skeleton_length_px(m) == pytest.approx(170.0, abs=15.0)


def test_classical_segmentation_iou():
    for seed in (0, 4, 8):
        r = render_fish(seed)
        pred = segment_classical(r["image"])
        inter = np.logical_and(pred, r["mask"]).sum()
        union = np.logical_or(pred, r["mask"]).sum()
        assert inter / union > 0.85


@pytest.mark.parametrize("method", ["minrect", "pca"])
def test_end_to_end_length_within_tolerance(method):
    errs = []
    for seed in SEEDS:
        r = render_fish(seed)
        out = estimate_length(r["image"], length_method=method)
        assert out["scale_source"] == "aruco"
        rel = abs(out["length_cm"] - r["length_cm"]) / r["length_cm"]
        assert rel <= PER_IMAGE_REL_TOL, f"seed {seed}: {out['length_cm']:.2f} vs {r['length_cm']:.2f} cm"
        errs.append(rel)
    assert float(np.mean(errs)) <= MAPE_TOL


def test_given_px_per_cm_overrides_marker():
    r = render_fish(2, with_marker=False)
    out = estimate_length(r["image"], px_per_cm=r["px_per_cm"])
    assert out["scale_source"] == "given"
    assert abs(out["length_cm"] - r["length_cm"]) / r["length_cm"] <= PER_IMAGE_REL_TOL


def test_no_scale_available_raises():
    r = render_fish(2, with_marker=False)
    with pytest.raises(ValueError, match="scale"):
        estimate_length(r["image"])


def test_box_prompt_restricts_segmentation():
    r = render_fish(5)
    ys, xs = np.nonzero(r["mask"])
    box = (int(xs.min()) - 10, int(ys.min()) - 10, int(xs.max()) + 10, int(ys.max()) + 10)
    out = estimate_length(r["image"], box=box)
    assert abs(out["length_cm"] - r["length_cm"]) / r["length_cm"] <= PER_IMAGE_REL_TOL


def test_marker_not_included_in_mask():
    r = render_fish(6)
    out = estimate_length(r["image"])
    det = detect_aruco(r["image"])
    cx, cy = det["corners"].mean(axis=0).astype(int)
    assert not out["mask"][cy, cx]


def test_length_robust_to_mild_blur():
    from src.robustness import apply_perturbation

    r = render_fish(7)
    blurred = apply_perturbation(r["image"], "gaussian_blur", 1, seed=0)  # sigma 0.8 px * 1000/128 = 6.3 px
    out = estimate_length(blurred, px_per_cm=r["px_per_cm"])
    assert abs(out["length_cm"] - r["length_cm"]) / r["length_cm"] <= 0.08


# ---- MobileSAM (optional, CPU) ----
def _sam_ready():
    from src.size.segment_sam import sam_available

    return sam_available()


@pytest.mark.skipif(not _sam_ready(), reason="MobileSAM checkpoint or source not present under data/")
def test_mobile_sam_box_prompt_length():
    from src.size.segment_sam import MobileSamSegmenter

    seg = MobileSamSegmenter(device="cpu")
    errs = []
    for seed in (0, 1, 2):
        r = render_fish(seed)
        ys, xs = np.nonzero(r["mask"])
        box = (int(xs.min()) - 8, int(ys.min()) - 8, int(xs.max()) + 8, int(ys.max()) + 8)
        out = estimate_length(r["image"], box=box, segmenter=seg)
        errs.append(abs(out["length_cm"] - r["length_cm"]) / r["length_cm"])
    assert float(np.mean(errs)) <= 0.05
