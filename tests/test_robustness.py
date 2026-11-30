"""Tests for src.robustness: determinism, severity ordering, shapes and error handling."""
import numpy as np
import pytest
from PIL import Image

from src.robustness import PERTURBATIONS, SEVERITIES, apply_perturbation, apply_perturbation_with_mask


def _image(seed=0, size=(96, 128)):
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 215, size=(size[0], size[1], 3), dtype=np.uint8)
    base[20:70, 30:100] = (180, 90, 60)
    return Image.fromarray(base)


def _mask(size=(96, 128)):
    m = np.zeros(size, dtype=bool)
    m[20:70, 30:100] = True
    return m


def _diff(a, b):
    return float(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32)).mean())


def test_listing():
    assert set(PERTURBATIONS) == {
        "illumination", "colour_cast", "gaussian_blur", "motion_blur",
        "jpeg", "rotation", "background_replacement", "occlusion",
    }
    assert SEVERITIES == (1, 2, 3, 4, 5)


@pytest.mark.parametrize("name", sorted(PERTURBATIONS))
def test_deterministic_and_shape(name):
    img, mask = _image(), _mask()
    a = apply_perturbation(img, name, 3, seed=7, mask=mask)
    b = apply_perturbation(img, name, 3, seed=7, mask=mask)
    assert a.size == img.size and a.mode == "RGB"
    assert np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("name", sorted(PERTURBATIONS))
def test_input_not_modified(name):
    img, mask = _image(), _mask()
    before = np.asarray(img).copy()
    apply_perturbation(img, name, 5, seed=1, mask=mask)
    assert np.array_equal(np.asarray(img), before)


@pytest.mark.parametrize("name", ["illumination", "colour_cast", "gaussian_blur", "motion_blur",
                                  "jpeg", "occlusion", "background_replacement"])
def test_severity_5_changes_more_than_severity_1(name):
    img, mask = _image(), _mask()
    d1 = _diff(img, apply_perturbation(img, name, 1, seed=3, mask=mask))
    d5 = _diff(img, apply_perturbation(img, name, 5, seed=3, mask=mask))
    assert d5 > d1


def test_rotation_angle_grows_with_severity():
    img = _image()
    d1 = _diff(img, apply_perturbation(img, "rotation", 1, seed=2))
    d5 = _diff(img, apply_perturbation(img, "rotation", 5, seed=2))
    assert d5 > d1


def test_different_seeds_differ_for_random_perturbations():
    img, mask = _image(), _mask()
    a = apply_perturbation(img, "occlusion", 4, seed=0, mask=mask)
    b = apply_perturbation(img, "occlusion", 4, seed=1, mask=mask)
    assert not np.array_equal(np.asarray(a), np.asarray(b))


def test_background_replacement_keeps_foreground_pixels():
    img, mask = _image(), _mask()
    out = np.asarray(apply_perturbation(img, "background_replacement", 4, seed=5, mask=mask))
    assert np.array_equal(out[mask], np.asarray(img)[mask])
    assert not np.array_equal(out[~mask], np.asarray(img)[~mask])


def test_background_replacement_requires_mask():
    with pytest.raises(ValueError, match="mask"):
        apply_perturbation(_image(), "background_replacement", 2, seed=0)


def test_occlusion_area_fraction_matches_config():
    img = _image(size=(200, 200))
    flat = Image.fromarray(np.full((200, 200, 3), 128, np.uint8))
    out = np.asarray(apply_perturbation(flat, "occlusion", 5, seed=0))
    changed = (out != 128).any(axis=2).mean()
    assert 0.2 < changed <= 0.5
    assert img.size == (200, 200)


def test_rotation_with_mask_rotates_mask():
    img, mask = _image(), _mask()
    out_img, out_mask = apply_perturbation_with_mask(img, mask, "rotation", 5, seed=4)
    assert out_mask.shape == mask.shape and out_mask.dtype == bool
    assert not np.array_equal(out_mask, mask)
    assert abs(int(out_mask.sum()) - int(mask.sum())) < 0.15 * mask.sum()
    assert out_img.size == img.size


def test_non_geometric_with_mask_returns_same_mask():
    img, mask = _image(), _mask()
    _, out_mask = apply_perturbation_with_mask(img, mask, "gaussian_blur", 3, seed=0)
    assert np.array_equal(out_mask, mask)


@pytest.mark.parametrize("bad", [0, 6, -1, 2.5])
def test_invalid_severity(bad):
    with pytest.raises(ValueError, match="severity"):
        apply_perturbation(_image(), "gaussian_blur", bad, seed=0)


def test_unknown_name():
    with pytest.raises(ValueError, match="unknown perturbation"):
        apply_perturbation(_image(), "fog", 1, seed=0)


def test_accepts_numpy_input():
    arr = np.asarray(_image())
    out = apply_perturbation(arr, "jpeg", 3, seed=0)
    assert out.size == (arr.shape[1], arr.shape[0])
