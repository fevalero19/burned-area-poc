"""Bootstrap confidence intervals over test tiles.

The spread across training seeds says how much a model changes when retrained. It says
nothing about the test set: with ~40 test tiles, another draw of tiles could move every metric.
Resampling the test tiles with replacement estimates that second source of uncertainty.

Every model is scored on the *same* resamples (paired bootstrap), so the difference between two
models gets its own interval. That is the number that answers "is A better than B?": the
individual intervals of two models can overlap even when one is consistently better.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from numpy.typing import NDArray

METRICS = ("precision", "recall", "f1", "iou")
COUNT_COLS = ["tp", "fp", "fn", "tn"]


def _metric(c: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    """Metric from count arrays of shape (..., 4); NaN where undefined."""
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    num, den = {
        "precision": (tp, tp + fp),
        "recall": (tp, tp + fn),
        "f1": (2 * tp, 2 * tp + fp + fn),
        "iou": (tp, tp + fp + fn),
    }[name]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _nanmean(a: NDArray[np.float64], axis: int | None = None) -> NDArray[np.float64]:
    """nanmean without warnings: undefined metrics (e.g. precision with no predictions) are NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.asarray(np.nanmean(a, axis=axis))


def _nanpercentile(a: NDArray[np.float64], lo: float, hi: float) -> tuple[float, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        low, high = np.nanpercentile(a, [lo, hi])
    return float(low), float(high)


def _count_tensor(counts: pd.DataFrame, model: str, tiles: list[str]) -> NDArray[np.float64]:
    """(seeds, tiles, 4) counts for one model, tiles in a fixed order."""
    per_seed = []
    for _, group in counts[counts["model"] == model].groupby("seed"):
        g = group.set_index("tile").reindex(tiles)
        if g[COUNT_COLS].isna().any().any():
            raise ValueError(f"{model}: not every seed was scored on the same test tiles")
        per_seed.append(g[COUNT_COLS].to_numpy(dtype=np.float64))
    return np.stack(per_seed)


def bootstrap(
    counts: pd.DataFrame,
    n: int = 2000,
    seed: int = 0,
    baseline: str | None = "random_forest",
    level: float = 0.95,
) -> pd.DataFrame:
    """Point estimate and percentile interval per model and metric, plus ΔF1 vs ``baseline``.

    ``counts`` has one row per model, seed and test tile: columns model, seed, tile, tp, fp,
    fn, tn. Metrics are computed from summed counts and averaged over seeds, matching
    :func:`burnscan.benchmark.aggregate_seeds`.
    """
    tiles = sorted(counts["tile"].unique())
    models = list(dict.fromkeys(counts["model"]))
    if baseline is not None and baseline not in models:
        raise ValueError(f"baseline {baseline!r} not among models {models}")

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(tiles), size=(n, len(tiles)))
    weights = np.stack([np.bincount(d, minlength=len(tiles)) for d in draws]).astype(np.float64)
    lo_q, hi_q = 100 * (1 - level) / 2, 100 * (1 + level) / 2

    point: dict[str, dict[str, float]] = {}
    boot: dict[str, dict[str, NDArray[np.float64]]] = {}
    for model in models:
        c = _count_tensor(counts, model, tiles)  # (seeds, tiles, 4)
        totals = c.sum(axis=1)  # (seeds, 4)
        resampled = np.einsum("bt,stk->sbk", weights, c)  # (seeds, n, 4)
        point[model] = {m: float(_nanmean(_metric(totals, m))) for m in METRICS}
        boot[model] = {m: _nanmean(_metric(resampled, m), axis=0) for m in METRICS}

    rows = []
    for model in models:
        row: dict[str, object] = {
            "model": model,
            "seeds": counts.loc[counts["model"] == model, "seed"].nunique(),
        }
        for m in METRICS:
            row[m] = point[model][m]
            row[f"{m}_lo"], row[f"{m}_hi"] = _nanpercentile(boot[model][m], lo_q, hi_q)
        if baseline is not None and model != baseline:
            diff = boot[model]["f1"] - boot[baseline]["f1"]
            row["delta_f1"] = point[model]["f1"] - point[baseline]["f1"]
            row["delta_lo"], row["delta_hi"] = _nanpercentile(diff, lo_q, hi_q)
            row["p_better"] = float(np.mean(diff > 0))
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, baseline: str | None = "random_forest") -> str:
    """Table with 95 % intervals in brackets."""
    has_delta = "delta_f1" in df.columns
    cols = ["model", "precision", "recall", "f1", "iou"]
    head = cols + ([f"ΔF1 vs {baseline}", "P(better)"] if has_delta else [])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows():
        cells = [str(r["model"])]
        for m in METRICS:
            cells.append(f"{r[m]:.3f} [{r[f'{m}_lo']:.3f}, {r[f'{m}_hi']:.3f}]")
        if has_delta:
            if pd.isna(r.get("delta_f1")):
                cells += ["–", "–"]
            else:
                cells.append(f"{r['delta_f1']:+.3f} [{r['delta_lo']:+.3f}, {r['delta_hi']:+.3f}]")
                cells.append(f"{r['p_better']:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
