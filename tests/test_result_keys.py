"""k-shot and perturbation result rows carry per-species recall and the confusion matrix (protocol section 4)."""
import numpy as np

from src.species.evaluate import perturbation_drops, run_kshot


class _Majority:
    def __init__(self, label):
        self.label = label

    def predict(self, X):
        return np.full(len(X), self.label)


def _toy(seed=0, n_per=6, k=3, d=4):
    rng = np.random.default_rng(seed)
    X = np.concatenate([rng.normal(i * 3.0, 0.3, size=(n_per, d)) for i in range(k)])
    y = np.repeat(np.arange(k), n_per)
    return X, y


def test_kshot_rows_have_recall_and_confusion():
    Xtr, ytr = _toy(0)
    Xte, yte = _toy(1)
    rows = run_kshot(Xtr, ytr, Xte, yte, num_classes=3, classifiers=("ncm",), ks=(1,), seeds=(0,), n_boot=20)
    assert rows
    for r in rows:
        assert len(r["per_class_recall"]) == 3
        cm = np.array(r["confusion_matrix"])
        assert cm.shape == (3, 3) and cm.sum() == len(yte)


def test_perturbation_rows_have_recall_and_confusion():
    Xte, yte = _toy(1)
    rows = perturbation_drops(_Majority(0), Xte, yte, {("blur", 1): Xte}, num_classes=3)
    r = rows[0]
    assert r["per_class_recall"] == [1.0, 0.0, 0.0]
    assert np.array(r["confusion_matrix"]).sum() == len(yte)
