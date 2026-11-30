import numpy as np
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix as sk_cm, f1_score, recall_score

from src.common.metrics import (accuracy_drop, bootstrap_ci, confusion_matrix, macro_f1, per_class_recall,
                                summarize_with_ci, top1_accuracy)

C = 5


@pytest.fixture
def labels():
    rng = np.random.default_rng(0)
    y = rng.integers(0, C, 200)
    p = np.where(rng.random(200) < 0.6, y, rng.integers(0, C, 200))
    return y, p


def test_accuracy_matches_sklearn(labels):
    y, p = labels
    assert top1_accuracy(y, p) == pytest.approx(accuracy_score(y, p))


def test_macro_f1_matches_sklearn(labels):
    y, p = labels
    assert macro_f1(y, p, C) == pytest.approx(f1_score(y, p, average="macro"))


def test_macro_f1_missing_class_matches_sklearn_labels_arg():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 2, 1, 1])  # class 2 predicted but never true; class 3 absent
    assert macro_f1(y, p, 4) == pytest.approx(f1_score(y, p, average="macro"))
    assert macro_f1(y, p, 4, present_only=False) == pytest.approx(
        f1_score(y, p, average="macro", labels=[0, 1, 2, 3], zero_division=0))


def test_confusion_matrix_matches_sklearn(labels):
    y, p = labels
    np.testing.assert_array_equal(confusion_matrix(y, p, C), sk_cm(y, p, labels=range(C)))


def test_per_class_recall_matches_sklearn(labels):
    y, p = labels
    np.testing.assert_allclose(per_class_recall(y, p, C), recall_score(y, p, average=None, labels=range(C)))


def test_per_class_recall_nan_for_absent_class():
    r = per_class_recall([0, 0, 1], [0, 1, 1], 3)
    assert np.isnan(r[2]) and r[0] == 0.5 and r[1] == 1.0


def test_confusion_matrix_rejects_bad_labels():
    with pytest.raises(ValueError):
        confusion_matrix([0, 5], [0, 1], 3)
    with pytest.raises(ValueError):
        confusion_matrix([0, 1], [0], 3)


def test_bootstrap_ci_contains_estimate_and_is_seeded(labels):
    y, p = labels
    est, lo, hi = bootstrap_ci(y, p, C, n_boot=300, seed=1)
    assert lo <= est <= hi and hi - lo < 0.3
    assert bootstrap_ci(y, p, C, n_boot=300, seed=1) == (est, lo, hi)


def test_bootstrap_ci_perfect_predictions_is_degenerate():
    y = np.arange(20) % 4
    assert bootstrap_ci(y, y, 4, n_boot=50) == (1.0, 1.0, 1.0)


def test_bootstrap_empty_is_nan():
    est, lo, hi = bootstrap_ci([], [], 3)
    assert np.isnan(est)


def test_summarize_shapes(labels):
    y, p = labels
    r = summarize_with_ci(y, p, C, n_boot=50)
    assert len(r["per_class_recall"]) == C and np.asarray(r["confusion_matrix"]).shape == (C, C) and r["n"] == 200


def test_accuracy_drop():
    assert accuracy_drop(0.9, 0.6) == pytest.approx(0.3)
