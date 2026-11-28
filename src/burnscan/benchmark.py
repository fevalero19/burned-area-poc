"""End-to-end benchmark: data, split, train, evaluate per region."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from burnscan.evaluate import Counts, block_confusion, summarize
from burnscan.models import BurnModel, DNBRThreshold, PixelRandomForest
from burnscan.scene import Scene
from burnscan.split import split_by_scene


def default_models(seed: int = 0) -> list[BurnModel]:
    """From simplest to most complex: fixed threshold, tuned threshold, random forest."""
    return [DNBRThreshold(0.10), DNBRThreshold(tune=True), PixelRandomForest(seed=seed)]


def run_benchmark(
    scenes: Sequence[Scene],
    models: Sequence[BurnModel] | None = None,
    test_frac: float = 0.3,
    seed: int = 0,
    block: int = 1,
) -> pd.DataFrame:
    """Train every model on the train scenes and report metrics on the test scenes.

    ``block`` > 1 scores ``block`` x ``block`` cells instead of pixels
    (see :func:`burnscan.evaluate.block_confusion`).
    """
    train, test = split_by_scene(scenes, test_frac=test_frac, seed=seed)
    if not test:
        raise ValueError("no test scenes; provide at least two scenes per region")
    records: list[tuple[str, str, Counts]] = []
    for model in models if models is not None else default_models(seed):
        model.fit(train)
        for s in test:
            pred = model.predict(s.pre, s.post)
            records.append((model.name, s.region, block_confusion(pred, s.burned, s.valid, block)))
    return summarize(records)


def to_markdown(df: pd.DataFrame) -> str:
    """Render the results table as GitHub markdown without extra dependencies."""
    cols = list(df.columns)  # count column is "pixels", or "cells_<k>px" for block scoring
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df[cols].itertuples(index=False):
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
