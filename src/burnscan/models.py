"""Burned-area models. All share one interface so the benchmark can compare them."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from burnscan.evaluate import Counts, confusion, f1
from burnscan.features import pixel_features
from burnscan.indices import dnbr
from burnscan.scene import BoolArray, FloatArray, Scene


class BurnModel(Protocol):
    """Anything that learns from scenes and predicts a burned mask from a pre/post pair."""

    name: str

    def fit(self, scenes: Sequence[Scene]) -> BurnModel: ...

    def predict(self, pre: FloatArray, post: FloatArray) -> BoolArray: ...


class DNBRThreshold:
    """Baseline: a pixel is burned when dNBR exceeds a threshold.

    The default 0.10 is the lower bound of 'low severity' in the USGS dNBR classes
    (Key & Benson, 2006). With ``tune=True``, ``fit`` picks the threshold that maximises
    F1 on the training scenes instead.
    """

    def __init__(self, threshold: float = 0.10, tune: bool = False) -> None:
        self.threshold = threshold
        self.tune = tune
        self.name = "dnbr_tuned" if tune else f"dnbr_{threshold:.2f}"

    def fit(self, scenes: Sequence[Scene]) -> DNBRThreshold:
        if not self.tune:
            return self
        candidates = np.round(np.arange(0.02, 0.80, 0.02), 2)
        d = [(dnbr(s.pre, s.post), s) for s in scenes]
        best_t, best_f1 = self.threshold, -1.0
        for t in candidates:
            total = Counts()
            for values, s in d:
                total = total + confusion(values > t, s.burned, s.valid)
            score = f1(total)
            if score > best_f1:
                best_t, best_f1 = float(t), score
        self.threshold = best_t
        return self

    def predict(self, pre: FloatArray, post: FloatArray) -> BoolArray:
        result: BoolArray = dnbr(pre, post) > self.threshold
        return result


class PixelRandomForest:
    """Random forest on per-pixel bands and indices (see :mod:`burnscan.features`).

    Pixels are subsampled per scene to keep training fast and to stop one large scene
    from dominating.
    """

    name = "random_forest"

    def __init__(
        self, n_estimators: int = 100, max_pixels_per_scene: int = 5_000, seed: int = 0
    ) -> None:
        self.max_pixels_per_scene = max_pixels_per_scene
        self.seed = seed
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=12,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=seed,
        )

    def fit(self, scenes: Sequence[Scene]) -> PixelRandomForest:
        if not scenes:
            raise ValueError("cannot fit on zero scenes")
        rng = np.random.default_rng(self.seed)
        xs, ys = [], []
        for s in scenes:
            x = pixel_features(s.pre, s.post)
            y = s.burned.ravel()
            idx = np.flatnonzero(s.valid.ravel())
            if idx.size > self.max_pixels_per_scene:
                idx = rng.choice(idx, self.max_pixels_per_scene, replace=False)
            xs.append(x[idx])
            ys.append(y[idx])
        self.clf.fit(np.concatenate(xs), np.concatenate(ys))
        return self

    def predict(self, pre: FloatArray, post: FloatArray) -> BoolArray:
        proba = self.clf.predict_proba(pixel_features(pre, post))
        classes = list(self.clf.classes_)
        if True not in classes:  # trained on scenes with no burned pixels
            return np.zeros(pre.shape[1:], dtype=bool)
        result: BoolArray = (proba[:, classes.index(True)] >= 0.5).reshape(pre.shape[1:])
        return result
