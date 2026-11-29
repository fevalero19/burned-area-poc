from __future__ import annotations

import math

import pandas as pd
import pytest

from burnscan.benchmark import aggregate_seeds, seeds_to_markdown, to_markdown


def _runs() -> pd.DataFrame:
    rows = []
    for seed, f in ((0, 0.80), (1, 0.84)):
        for region in ("fire", "ALL"):
            rows.append(
                {
                    "model": "unet",
                    "region": region,
                    "precision": 0.9,
                    "recall": 0.7,
                    "f1": f,
                    "iou": 0.7,
                    "pixels": 10,
                    "params": 1000,
                    "fit_s": 2.0,
                    "seed": seed,
                }
            )
    rows.append(
        {
            "model": "dnbr",
            "region": "ALL",
            "precision": 0.5,
            "recall": 0.9,
            "f1": 0.64,
            "iou": 0.5,
            "pixels": 10,
            "params": pd.NA,
            "fit_s": 0.0,
            "seed": 0,
        }
    )
    df = pd.DataFrame(rows)
    df["params"] = df["params"].astype("Int64")
    return df


def test_aggregate_uses_only_all_rows_and_computes_spread() -> None:
    agg = aggregate_seeds(_runs()).set_index("model")
    assert agg.loc["unet", "seeds"] == 2
    assert agg.loc["unet", "f1"] == pytest.approx(0.82)
    assert agg.loc["unet", "f1_std"] == pytest.approx(0.0283, abs=1e-4)
    assert math.isnan(agg.loc["dnbr", "f1_std"])  # one run: no spread


def test_markdown_tables_show_missing_values_as_dashes() -> None:
    summary = seeds_to_markdown(aggregate_seeds(_runs()))
    assert "0.820 ± 0.028" in summary
    assert "| dnbr | – |" in summary
    assert "| – |" in to_markdown(_runs()[_runs()["model"] == "dnbr"])
