"""Frozen-feature classifiers and k-shot subset sampling.

All classifiers share ``fit(X, y)``, ``predict(X)`` and ``scores(X)``. Features are L2-normalised
inside the classifier. Classes missing from the training set are never predicted.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def sample_kshot_indices(labels: Sequence[int], k: int, seed: int) -> np.ndarray:
    """Sorted indices of up to ``k`` images per class (all images if a class has fewer).

    Nested in k for a fixed seed: the k=1 subset is contained in k=5, and so on.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    chosen = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        order = rng.permutation(idx)
        chosen.extend(order[:k].tolist())
    return np.sort(np.asarray(chosen, dtype=np.int64))


class _Base:
    num_classes: int

    def __init__(self, num_classes: int):
        self.num_classes = num_classes

    def _full_scores(self, s: np.ndarray, classes: np.ndarray) -> np.ndarray:
        out = np.full((s.shape[0], self.num_classes), -np.inf, dtype=np.float64)
        out[:, classes] = s
        return out

    def predict(self, X) -> np.ndarray:
        return self.scores(X).argmax(1)


class NearestClassMean(_Base):
    """Cosine similarity to the L2-normalised mean of the L2-normalised training features."""

    def fit(self, X, y):
        X, y = _l2(np.asarray(X, dtype=np.float64)), np.asarray(y)
        self.classes_ = np.unique(y)
        protos = np.stack([X[y == c].mean(0) for c in self.classes_])
        self.protos_ = _l2(protos)
        return self

    def scores(self, X):
        return self._full_scores(_l2(np.asarray(X, dtype=np.float64)) @ self.protos_.T, self.classes_)


class KNN(_Base):
    """Cosine k-NN with similarity-weighted votes. k is capped at the training set size."""

    def __init__(self, num_classes: int, k: int = 5):
        super().__init__(num_classes)
        self.k = k

    def fit(self, X, y):
        self.X_ = _l2(np.asarray(X, dtype=np.float64))
        self.y_ = np.asarray(y)
        self.classes_ = np.unique(self.y_)
        return self

    def scores(self, X):
        sim = _l2(np.asarray(X, dtype=np.float64)) @ self.X_.T
        k = min(self.k, self.X_.shape[0])
        nn = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        votes = np.zeros((sim.shape[0], self.num_classes))
        rows = np.arange(sim.shape[0])[:, None]
        np.add.at(votes, (np.broadcast_to(rows, nn.shape), self.y_[nn]), sim[rows, nn])
        absent = ~np.isin(np.arange(self.num_classes), self.classes_)
        votes[:, absent] = -np.inf
        return votes


class LogisticRegressionClassifier(_Base):
    """Multinomial logistic regression (scikit-learn, lbfgs) on L2-normalised, standardised features."""

    def __init__(self, num_classes: int, C: float = 1.0, max_iter: int = 1000, seed: int = 0):
        super().__init__(num_classes)
        self.C, self.max_iter, self.seed = C, max_iter, seed

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression

        X, y = _l2(np.asarray(X, dtype=np.float64)), np.asarray(y)
        self.mu_ = X.mean(0)
        sd = X.std(0)
        self.sd_ = sd + 0.1 * sd.mean() + 1e-12
        self.classes_ = np.unique(y)
        if self.classes_.size < 2:
            self.clf_ = None
            return self
        self.clf_ = LogisticRegression(C=self.C, max_iter=self.max_iter, random_state=self.seed)
        self.clf_.fit((X - self.mu_) / self.sd_, y)
        return self

    def scores(self, X):
        X = (_l2(np.asarray(X, dtype=np.float64)) - self.mu_) / self.sd_
        if self.clf_ is None:
            s = np.zeros((X.shape[0], 1))
        else:
            s = self.clf_.decision_function(X)
            if s.ndim == 1:  # two classes
                s = np.stack([-s, s], 1)
        return self._full_scores(s, self.clf_.classes_ if self.clf_ is not None else self.classes_)


def make_classifier(name: str, num_classes: int, **kw) -> _Base:
    if name == "ncm":
        return NearestClassMean(num_classes)
    if name == "knn":
        return KNN(num_classes, k=kw.get("k", 5))
    if name == "logreg":
        return LogisticRegressionClassifier(num_classes, C=kw.get("C", 1.0), seed=kw.get("seed", 0))
    raise KeyError(f"unknown classifier {name!r}")
