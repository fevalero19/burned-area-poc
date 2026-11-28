from __future__ import annotations

import numpy as np

from burnscan.evaluate import Counts, confusion, f1
from burnscan.models import DNBRThreshold, PixelRandomForest
from burnscan.scene import Scene
from burnscan.split import split_by_scene


def _f1_on(model: DNBRThreshold | PixelRandomForest, scenes: list[Scene]) -> float:
    total = Counts()
    for s in scenes:
        total = total + confusion(model.predict(s.pre, s.post), s.burned, s.valid)
    return f1(total)


def test_threshold_prediction_shape_and_logic() -> None:
    pre = np.array([0.03, 0.32, 0.09], np.float32).reshape(3, 1, 1).repeat(2, axis=2)
    post = pre.copy()
    post[:, 0, 0] = [0.07, 0.11, 0.22]  # first pixel burns
    pred = DNBRThreshold(0.1).predict(pre, post)
    assert pred.shape == (1, 2)
    assert pred.tolist() == [[True, False]]


def test_fixed_threshold_fit_does_not_change_threshold(small_dataset: list[Scene]) -> None:
    m = DNBRThreshold(0.27).fit(small_dataset)
    assert m.threshold == 0.27
    assert m.name == "dnbr_0.27"


def test_tuning_never_does_worse_than_default_on_train(small_dataset: list[Scene]) -> None:
    tuned = DNBRThreshold(tune=True).fit(small_dataset)
    assert 0.02 <= tuned.threshold < 0.8
    assert _f1_on(tuned, small_dataset) >= _f1_on(DNBRThreshold(0.10), small_dataset)


def test_random_forest_learns_burn_scars(small_dataset: list[Scene]) -> None:
    train, test = split_by_scene(small_dataset, seed=0)
    rf = PixelRandomForest(n_estimators=20, seed=0).fit(train)
    pred = rf.predict(test[0].pre, test[0].post)
    assert pred.shape == test[0].burned.shape
    assert _f1_on(rf, test) > 0.7


def test_random_forest_without_burned_training_pixels_predicts_nothing(
    small_dataset: list[Scene],
) -> None:
    s = small_dataset[0]
    unburned = Scene(s.scene_id, s.region, s.pre, s.post, np.zeros_like(s.burned), s.valid)
    rf = PixelRandomForest(n_estimators=5).fit([unburned])
    assert not rf.predict(s.pre, s.post).any()
