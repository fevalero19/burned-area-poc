from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from burnscan.bootstrap import bootstrap, to_markdown

Tile = tuple[int, int, int, int]


def _counts(models: dict[str, list[Tile]], seeds: int = 1) -> pd.DataFrame:
    """Same per-tile counts for every seed of a model."""
    rows = []
    for model, tiles in models.items():
        for seed in range(seeds):
            for i, (tp, fp, fn, tn) in enumerate(tiles):
                rows.append(
                    {
                        "model": model,
                        "seed": seed,
                        "tile": f"t{i}",
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "tn": tn,
                    }
                )
    return pd.DataFrame(rows)


def _noisy_tiles(rng: np.random.Generator, n: int, recall: float) -> list[Tile]:
    out = []
    for _ in range(n):
        burned = int(rng.integers(20, 60))
        tp = int(rng.binomial(burned, recall))
        out.append((tp, int(rng.integers(0, 10)), burned - tp, 200))
    return out


def test_point_estimate_matches_summed_counts() -> None:
    df = bootstrap(_counts({"m": [(8, 2, 4, 86), (2, 0, 0, 50)]}), baseline=None)
    row = df.iloc[0]
    assert row["precision"] == pytest.approx(10 / 12)
    assert row["recall"] == pytest.approx(10 / 14)
    assert row["f1_lo"] <= row["f1"] <= row["f1_hi"]


def test_identical_models_differ_by_zero() -> None:
    tiles = _noisy_tiles(np.random.default_rng(0), 30, 0.8)
    row = bootstrap(_counts({"random_forest": tiles, "copy": tiles})).set_index("model").loc["copy"]
    assert row["delta_f1"] == 0
    assert row["delta_lo"] == row["delta_hi"] == 0
    assert row["p_better"] == 0  # never strictly better


def test_clearly_better_model_has_interval_above_zero() -> None:
    rng = np.random.default_rng(1)
    base = _noisy_tiles(rng, 40, 0.6)
    better = [(min(tp + 10, tp + fn), fp, max(fn - 10, 0), tn) for tp, fp, fn, tn in base]
    df = bootstrap(_counts({"random_forest": base, "unet": better})).set_index("model")
    assert df.loc["unet", "delta_lo"] > 0
    assert df.loc["unet", "p_better"] > 0.99
    assert np.isnan(df.loc["random_forest", "delta_f1"])


def test_more_test_tiles_give_narrower_intervals() -> None:
    rng = np.random.default_rng(2)
    few = bootstrap(_counts({"m": _noisy_tiles(rng, 10, 0.7)}), baseline=None).iloc[0]
    many = bootstrap(_counts({"m": _noisy_tiles(rng, 200, 0.7)}), baseline=None).iloc[0]
    assert (many["f1_hi"] - many["f1_lo"]) < (few["f1_hi"] - few["f1_lo"])


def test_seeds_are_averaged_and_counted() -> None:
    tiles = _noisy_tiles(np.random.default_rng(3), 20, 0.7)
    row = bootstrap(_counts({"m": tiles}, seeds=3), baseline=None).iloc[0]
    assert row["seeds"] == 3


def test_same_seed_same_intervals() -> None:
    counts = _counts({"random_forest": _noisy_tiles(np.random.default_rng(4), 25, 0.7)})
    pd.testing.assert_frame_equal(bootstrap(counts, seed=7), bootstrap(counts, seed=7))


def test_missing_tiles_and_unknown_baseline_are_rejected() -> None:
    counts = _counts({"m": [(1, 0, 0, 1)] * 3}, seeds=2)
    with pytest.raises(ValueError, match="same test tiles"):
        bootstrap(counts.drop(index=0), baseline=None)
    with pytest.raises(ValueError, match="baseline"):
        bootstrap(counts, baseline="random_forest")


def test_markdown_shows_intervals_and_deltas() -> None:
    tiles = _noisy_tiles(np.random.default_rng(5), 20, 0.7)
    text = to_markdown(bootstrap(_counts({"random_forest": tiles, "unet": tiles})))
    assert "ΔF1 vs random_forest" in text
    assert "| random_forest |" in text and "| – | – |" in text
    assert "+0.000 [+0.000, +0.000]" in text
