"""Pixel-level metrics, aggregated per region.

Metrics are computed from summed confusion counts (micro-average), so a large scene weighs
more than a small one. Invalid pixels (clouds, no data) are always excluded.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from burnscan.scene import BoolArray


@dataclass(frozen=True)
class Counts:
    """Confusion-matrix counts for the 'burned' class."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def __add__(self, other: Counts) -> Counts:
        return Counts(
            self.tp + other.tp, self.fp + other.fp, self.fn + other.fn, self.tn + other.tn
        )

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.fn + self.tn


def confusion(pred: BoolArray, truth: BoolArray, valid: BoolArray | None = None) -> Counts:
    """Count TP/FP/FN/TN over valid pixels."""
    if pred.shape != truth.shape:
        raise ValueError(f"pred {pred.shape} and truth {truth.shape} differ")
    if valid is None:
        valid = np.ones_like(truth, dtype=bool)
    p, t = pred[valid], truth[valid]
    return Counts(
        tp=int(np.sum(p & t)),
        fp=int(np.sum(p & ~t)),
        fn=int(np.sum(~p & t)),
        tn=int(np.sum(~p & ~t)),
    )


def _ratio(num: int, den: int) -> float:
    """num / den, or NaN when the metric is undefined (den == 0)."""
    return num / den if den else math.nan


def precision(c: Counts) -> float:
    return _ratio(c.tp, c.tp + c.fp)


def recall(c: Counts) -> float:
    return _ratio(c.tp, c.tp + c.fn)


def f1(c: Counts) -> float:
    return _ratio(2 * c.tp, 2 * c.tp + c.fp + c.fn)


def iou(c: Counts) -> float:
    return _ratio(c.tp, c.tp + c.fp + c.fn)


def metrics(c: Counts) -> dict[str, float]:
    return {"precision": precision(c), "recall": recall(c), "f1": f1(c), "iou": iou(c)}


def summarize(records: Iterable[tuple[str, str, Counts]]) -> pd.DataFrame:
    """Turn (model, region, counts) records into one row per model and region, plus 'ALL'.

    Returns columns: model, region, precision, recall, f1, iou, pixels.
    """
    totals: dict[tuple[str, str], Counts] = {}
    for model, region, counts in records:
        for key in ((model, region), (model, "ALL")):
            totals[key] = totals.get(key, Counts()) + counts
    rows = [{"model": m, "region": r, **metrics(c), "pixels": c.n} for (m, r), c in totals.items()]
    df = pd.DataFrame(rows)
    df["_all_last"] = df["region"] == "ALL"
    return (
        df.sort_values(["model", "_all_last", "region"])
        .drop(columns="_all_last")
        .reset_index(drop=True)
    )
