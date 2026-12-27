"""Evaluation protocols on precomputed features.

* k-shot and full-data classification (``run_kshot``)
* cross-setting evaluation: train on one capture setting, test on every setting (``cross_setting``)
* perturbation evaluation: accuracy drop per perturbation and severity (``perturbation_drops``)

``extract_perturbed_features`` calls ``apply_perturbation(img, name, severity, seed)`` from
``src.robustness`` (a different module); it is injectable so tests can use a stub.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from src.common.metrics import accuracy_drop, confusion_matrix, macro_f1, per_class_recall, summarize_with_ci, top1_accuracy
from src.species.classifiers import make_classifier, sample_kshot_indices


def _row(y_true, y_pred, num_classes: int, n_boot: int, seed: int) -> Dict:
    r = summarize_with_ci(y_true, y_pred, num_classes, n_boot=n_boot, seed=seed)
    return {k: r[k] for k in ("top1", "top1_ci95", "macro_f1", "macro_f1_ci95", "n", "per_class_recall", "confusion_matrix")}


def run_kshot(Xtr, ytr, Xte, yte, num_classes: int, classifiers: Sequence[str] = ("ncm", "logreg", "knn"),
              ks: Sequence[Optional[int]] = (1, 5, 10, 25, None), seeds: Sequence[int] = (0, 1, 2),
              n_boot: int = 1000, clf_kwargs: Optional[Dict[str, dict]] = None,
              subsets: Optional[Dict[str, Dict[str, List[int]]]] = None) -> List[Dict]:
    """One result row per (classifier, k, seed). ``k=None`` means all training images (one seed).

    ``subsets`` is the ``subsets`` entry of the saved k-shot file (``str(k) -> str(seed) -> positions in the
    training split``). When given, those indices are used and the internal sampler is not."""
    clf_kwargs = clf_kwargs or {}
    rows = []
    for k in ks:
        for seed in (seeds if k is not None else (0,)):
            if k is None:
                idx = np.arange(len(ytr))
            elif subsets is not None:
                idx = np.asarray(subsets[str(k)][str(seed)], dtype=np.int64)
            else:
                idx = sample_kshot_indices(ytr, k, seed)
            for name in classifiers:
                clf = make_classifier(name, num_classes, **{**clf_kwargs.get(name, {}), "seed": seed})
                clf.fit(Xtr[idx], ytr[idx])
                pred = clf.predict(Xte)
                rows.append({"classifier": name, "k": k, "seed": seed, "n_train": int(idx.size),
                             **_row(yte, pred, num_classes, n_boot, seed)})
    return rows


def cross_setting(X, y, settings, num_classes: int, classifier: str = "logreg", k: Optional[int] = None,
                  seed: int = 0, n_boot: int = 1000, min_test: int = 1) -> List[Dict]:
    """Train on each setting, test on every setting (diagonal uses a 50/50 split by image)."""
    X, y, settings = np.asarray(X), np.asarray(y), np.asarray(settings)
    rng = np.random.default_rng(seed)
    rows = []
    for s_tr in np.unique(settings):
        tr_all = np.flatnonzero(settings == s_tr)
        perm = rng.permutation(tr_all)
        half = perm[: len(perm) // 2]
        held = perm[len(perm) // 2:]
        tr = half
        if k is not None:
            tr = half[sample_kshot_indices(y[half], k, seed)]
        clf = make_classifier(classifier, num_classes, seed=seed).fit(X[tr], y[tr])
        for s_te in np.unique(settings):
            te = held if s_te == s_tr else np.flatnonzero(settings == s_te)
            if te.size < min_test:
                continue
            rows.append({"train_setting": str(s_tr), "test_setting": str(s_te), "classifier": classifier,
                         "k": k, "seed": seed, "n_train": int(tr.size), "same_setting": bool(s_te == s_tr),
                         **_row(y[te], clf.predict(X[te]), num_classes, n_boot, seed)})
    return rows


def perturbation_drops(clf, clean_X, clean_y, perturbed: Dict[tuple, np.ndarray], num_classes: int) -> List[Dict]:
    """``perturbed`` maps (name, severity) -> features of the same test images (same order as clean_y)."""
    clean_acc = top1_accuracy(clean_y, clf.predict(clean_X))
    rows = []
    for (name, sev), Xp in sorted(perturbed.items()):
        pred = clf.predict(Xp)
        acc = top1_accuracy(clean_y, pred)
        rows.append({"perturbation": name, "severity": int(sev), "top1": acc, "clean_top1": clean_acc,
                     "top1_drop": accuracy_drop(clean_acc, acc), "macro_f1": macro_f1(clean_y, pred, num_classes),
                     "per_class_recall": per_class_recall(clean_y, pred, num_classes).tolist(),
                     "confusion_matrix": confusion_matrix(clean_y, pred, num_classes).tolist()})
    return rows


def extract_perturbed_features(images: Iterable, featurize: Callable[[List], np.ndarray], names: Sequence[str],
                               severities: Sequence[int], seed: int = 0,
                               apply_perturbation: Optional[Callable] = None) -> Dict[tuple, np.ndarray]:
    """Features of every image under every (name, severity). ``featurize`` maps a list of PIL images to (n, D)."""
    if apply_perturbation is None:
        from src.robustness import apply_perturbation  # owned by another module
    images = list(images)
    out = {}
    for name in names:
        for sev in severities:
            out[(name, sev)] = featurize([apply_perturbation(im, name, sev, seed) for im in images])
    return out
