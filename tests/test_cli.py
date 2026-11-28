"""Smoke tests: each command runs end to end and writes its output."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from burnscan.cli import main
from burnscan.synthetic import make_scene


def test_benchmark_writes_results(tmp_path: Path) -> None:
    main(["benchmark", "--scenes-per-region", "2", "--size", "32", "--out", str(tmp_path)])
    df = pd.read_csv(tmp_path / "results.csv")
    assert {"dnbr_0.10", "dnbr_tuned", "random_forest"} <= set(df["model"])
    assert (tmp_path / "results.md").read_text().startswith("| model |")


def test_predict_writes_a_georeferenced_mask(tmp_path: Path) -> None:
    s = make_scene("forest", seed=0, size=32)
    meta = {
        "driver": "GTiff",
        "height": 32,
        "width": 32,
        "count": 3,
        "dtype": "float32",
        "crs": "EPSG:32719",
        "transform": from_origin(300_000, 6_000_000, 10, 10),
    }
    for name, data in (("pre.tif", s.pre), ("post.tif", s.post)):
        with rasterio.open(tmp_path / name, "w", **meta) as dst:
            dst.write(data)

    out = tmp_path / "mask.tif"
    main(
        [
            "predict",
            "--pre",
            str(tmp_path / "pre.tif"),
            "--post",
            str(tmp_path / "post.tif"),
            "--out",
            str(out),
        ]
    )
    with rasterio.open(out) as src:
        mask = src.read(1)
        assert src.crs.to_epsg() == 32719
    assert set(np.unique(mask)) <= {0, 1}
    assert mask.any()


def test_figure_is_written(tmp_path: Path) -> None:
    out = tmp_path / "fig.png"
    main(["figure", "--scenes-per-region", "2", "--size", "32", "--out", str(out)])
    assert out.stat().st_size > 0
