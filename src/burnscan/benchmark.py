"""End-to-end benchmark: data, split, train, evaluate per region."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import pandas as pd

from burnscan.evaluate import Counts, block_confusion, summarize
from burnscan.models import BurnModel, DNBRThreshold, PixelRandomForest
from burnscan.scene import Scene
from burnscan.split import split_by_scene

METRICS = ("precision", "recall", "f1", "iou")


def default_models(seed: int = 0) -> list[BurnModel]:
    """From simplest to most complex: fixed threshold, tuned threshold, random forest."""
    return [DNBRThreshold(0.10), DNBRThreshold(tune=True), PixelRandomForest(seed=seed)]


def run_benchmark(
    scenes: Sequence[Scene],
    models: Sequence[BurnModel] | None = None,
    test_frac: float = 0.3,
    seed: int = 0,
    block: int = 1,
    tile_log: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Train every model on the train scenes and report metrics on the test scenes.

    ``seed`` sets the train/test split, so calls with the same seed compare models on the same
    tiles. ``block`` > 1 scores ``block`` x ``block`` cells instead of pixels (see
    :func:`burnscan.evaluate.block_confusion`). Adds ``params`` (trainable parameters, neural
    networks only) and ``fit_s`` (training seconds). When ``tile_log`` is given, one dict per
    model and test scene (model, tile, tp, fp, fn, tn) is appended to it, for
    :func:`burnscan.bootstrap.bootstrap`.
    """
    train, test = split_by_scene(scenes, test_frac=test_frac, seed=seed)
    if not test:
        raise ValueError("no test scenes; provide at least two scenes per region")
    records: list[tuple[str, str, Counts]] = []
    info: dict[str, dict[str, Any]] = {}
    for model in models if models is not None else default_models(seed):
        start = time.perf_counter()
        model.fit(train)
        info[model.name] = {
            "params": getattr(model, "n_params", None),
            "fit_s": time.perf_counter() - start,
        }
        for s in test:
            pred = model.predict(s.pre, s.post)
            counts = block_confusion(pred, s.burned, s.valid, block)
            records.append((model.name, s.region, counts))
            if tile_log is not None:
                tile_log.append(
                    {
                        "model": model.name,
                        "tile": s.scene_id,
                        "tp": counts.tp,
                        "fp": counts.fp,
                        "fn": counts.fn,
                        "tn": counts.tn,
                    }
                )
    extra = pd.DataFrame.from_dict(info, orient="index")
    extra["params"] = extra["params"].astype("Int64")
    return summarize(records).merge(extra, left_on="model", right_index=True)


def aggregate_seeds(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over seeds of the 'ALL' rows, one row per model.

    ``runs`` holds the concatenated outputs of :func:`run_benchmark`, with a ``seed`` column.
    """
    overall = runs[runs["region"] == "ALL"]
    rows = []
    for model, group in overall.groupby("model", sort=False):
        row: dict[str, Any] = {"model": model, "seeds": len(group)}
        for m in METRICS:
            row[m] = group[m].mean()
            row[f"{m}_std"] = group[m].std(ddof=1) if len(group) > 1 else math.nan
        row["params"] = group["params"].iloc[0]
        row["fit_s"] = group["fit_s"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def _cell(v: Any) -> str:
    if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def to_markdown(df: pd.DataFrame) -> str:
    """Render a results table as GitHub markdown without extra dependencies."""
    cols = list(df.columns)  # count column is "pixels", or "cells_<k>px" for block scoring
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df[cols].itertuples(index=False):
        lines.append("| " + " | ".join(_cell(v) for v in row) + " |")
    return "\n".join(lines)


def seeds_to_markdown(agg: pd.DataFrame) -> str:
    """Summary table with mean ± std per metric."""
    cols = ["model", "params", "fit_s", *METRICS, "seeds"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in agg.iterrows():
        cells = [str(r["model"]), _cell(r["params"]), f"{r['fit_s']:.1f}"]
        for m in METRICS:
            std = r[f"{m}_std"]
            cells.append(f"{r[m]:.3f}" + ("" if math.isnan(std) else f" ± {std:.3f}"))
        cells.append(str(r["seeds"]))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
