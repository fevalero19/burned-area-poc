from __future__ import annotations

import math

import numpy as np
import pytest

from burnscan.evaluate import (
    Counts,
    block_confusion,
    confusion,
    f1,
    iou,
    metrics,
    precision,
    recall,
    summarize,
)


def test_confusion_counts() -> None:
    pred = np.array([True, True, False, False])
    truth = np.array([True, False, True, False])
    assert confusion(pred, truth) == Counts(tp=1, fp=1, fn=1, tn=1)


def test_confusion_ignores_invalid_pixels() -> None:
    pred = np.array([True, True])
    truth = np.array([True, False])
    valid = np.array([True, False])  # the false positive sits under a cloud
    assert confusion(pred, truth, valid) == Counts(tp=1)


def test_confusion_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="differ"):
        confusion(np.zeros(3, bool), np.zeros(4, bool))


def test_block_confusion_scores_cells_by_majority() -> None:
    truth = np.zeros((4, 4), bool)
    truth[:2, :2] = True  # top-left 2x2 cell burned
    pred = np.zeros((4, 4), bool)
    pred[:2, :2] = [[True, True], [True, False]]  # 3 of 4 pixels: cell counts as burned
    pred[2:, 2:] = [[True, False], [False, False]]  # 1 of 4 pixels: cell not burned
    valid = np.ones((4, 4), bool)
    assert block_confusion(pred, truth, valid, 2) == Counts(tp=1, tn=3)
    assert block_confusion(pred, truth, valid, 1) == confusion(pred, truth, valid)


def test_block_confusion_skips_mostly_invalid_cells() -> None:
    truth = np.ones((4, 4), bool)
    pred = np.ones((4, 4), bool)
    valid = np.ones((4, 4), bool)
    valid[:2, :2] = [[True, False], [False, False]]  # 1 of 4 valid: cell dropped
    assert block_confusion(pred, truth, valid, 2).n == 3


def test_metrics_known_values() -> None:
    c = Counts(tp=8, fp=2, fn=4, tn=86)
    assert precision(c) == pytest.approx(0.8)
    assert recall(c) == pytest.approx(8 / 12)
    assert f1(c) == pytest.approx(16 / 22)
    assert iou(c) == pytest.approx(8 / 14)


def test_metrics_are_nan_when_undefined() -> None:
    m = metrics(Counts(tn=10))  # no burned pixels predicted or present
    assert all(math.isnan(v) for v in m.values())


def test_summarize_adds_an_all_row_per_model() -> None:
    records = [
        ("m", "forest", Counts(tp=1, fn=1)),
        ("m", "savanna", Counts(tp=1, fp=1)),
    ]
    df = summarize(records)
    assert list(df["region"]) == ["forest", "savanna", "ALL"]
    all_row = df[df["region"] == "ALL"].iloc[0]
    assert all_row["precision"] == pytest.approx(2 / 3)
    assert all_row["recall"] == pytest.approx(2 / 3)
    assert all_row["pixels"] == 4
