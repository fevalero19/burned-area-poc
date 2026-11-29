"""Smoke tests: each command runs end to end and writes its output."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from fake_s2 import CRS, X0, Y0, lonlat_bbox, write_item
from rasterio import features
from rasterio.transform import from_origin
from shapely.geometry import shape

from burnscan import stac
from burnscan.cli import main
from burnscan.synthetic import make_scene

SMALL_BBOX = (-71.50, -33.06, -71.48, -33.04)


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


def test_fetch_then_benchmark_real(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Full real-data path with local files standing in for Earth Search."""
    size = 64
    scene = make_scene("forest", seed=3, size=size)
    no_cloud = np.zeros((size, size), dtype=bool)
    pre_item = write_item(tmp_path / "s2", "pre", scene.pre, no_cloud, "2023-12-09")
    post_item = write_item(tmp_path / "s2", "post", scene.post, ~scene.valid, "2024-02-07")
    monkeypatch.setattr(
        stac, "search", lambda bbox, dates, max_cloud: [pre_item if "2023" in dates else post_item]
    )

    # Reference map: the true burn scar as polygons, like a Copernicus EMS delineation.
    polys = [
        shape(g)
        for g, v in features.shapes(
            scene.burned.astype(np.uint8), transform=from_origin(X0, Y0, 20, 20)
        )
        if v == 1
    ]
    truth = tmp_path / "ems_burned.gpkg"
    gpd.GeoDataFrame(geometry=polys, crs=CRS).to_file(truth)

    fire = tmp_path / "fire"
    bbox = [str(v) for v in lonlat_bbox(size, margin_px=2)]
    main(
        [
            "fetch",
            "--truth",
            str(truth),
            "--pre",
            "2023-12-01/2024-02-01",
            "--post",
            "2024-02-05/2024-03-05",
            "--bbox",
            *bbox,
            "--out",
            str(fire),
        ]
    )
    assert {p.name for p in fire.iterdir()} == {"pre.tif", "post.tif", "truth.tif", "meta.json"}

    out = tmp_path / "results"
    main(
        [
            "benchmark-real",
            "--data",
            str(fire),
            "--tile",
            "16",
            "--out",
            str(out),
            "--figure",
            str(tmp_path / "fire.png"),
        ]
    )
    df = pd.read_csv(out / "results.csv")
    overall = df[(df["model"] == "dnbr_0.10") & (df["region"] == "ALL")].iloc[0]
    assert overall["recall"] > 0.9  # the threshold finds the real scar on the fetched data
    assert (tmp_path / "fire.png").exists()


def test_fetch_gee_then_benchmark_at_modis_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Earth Engine path end to end, with a mocked `ee` and synthetic downloads."""
    from test_gee import SMALL, synthetic_downloads

    from burnscan import gee

    monkeypatch.setitem(sys.modules, "ee", MagicMock())
    queue = synthetic_downloads(SMALL)
    monkeypatch.setattr(gee, "download", lambda ee, image, grid: queue.pop(0))

    fire = tmp_path / "fire"
    main(
        [
            "fetch-gee",
            "--bbox",
            *map(str, SMALL),
            "--pre",
            "2023-12-01/2024-02-01",
            "--post",
            "2024-02-05/2024-03-15",
            "--truth-dates",
            "2024-02-01/2024-03-01",
            "--project",
            "my-project",
            "--out",
            str(fire),
        ]
    )
    assert (fire / "truth.tif").exists()

    out = tmp_path / "results"
    main(
        [
            "benchmark-real",
            "--data",
            str(fire),
            "--tile",
            "20",
            "--eval-block",
            "5",
            "--out",
            str(out),
        ]
    )
    df = pd.read_csv(out / "results.csv")
    assert "cells_5px" in df.columns
    assert set(df["region"]) == {"fire", "ALL"}


def test_fetch_gee_explains_authentication_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    ee = MagicMock()
    ee.Initialize.side_effect = RuntimeError("Please authorize access to Earth Engine")
    monkeypatch.setitem(sys.modules, "ee", ee)
    with pytest.raises(SystemExit, match="earthengine authenticate"):
        main(
            [
                "fetch-gee",
                "--bbox",
                *map(str, SMALL_BBOX),
                "--pre",
                "a/b",
                "--post",
                "c/d",
                "--truth-dates",
                "e/f",
                "--project",
                "p",
                "--out",
                "unused",
            ]
        )


def test_compare_nn_runs_baselines_and_unets_over_seeds(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from affine import Affine

    from burnscan.real import save_fire
    from burnscan.stac import Grid

    s = make_scene("forest", seed=4, size=96)
    grid = Grid("EPSG:32719", Affine(20, 0, 260_000, 0, -20, 6_345_000), 96, 96)
    save_fire(tmp_path / "fire", grid, s.pre, s.post, s.burned, np.ones((96, 96), bool), {})

    out = tmp_path / "nn"
    main(
        [
            "compare-nn",
            "--data",
            str(tmp_path / "fire"),
            "--tile",
            "24",
            "--quick",
            "--seeds",
            "0",
            "1",
            "--epochs",
            "2",
            "--patience",
            "2",
            "--device",
            "cpu",
            "--out",
            str(out),
            "--figure",
            str(tmp_path / "nn.png"),
        ]
    )
    runs = pd.read_csv(out / "runs.csv")
    assert set(runs["seed"]) == {0, 1}
    assert {"random_forest", "unet_d3_f16_bands", "unet_d2_f16_bands"} <= set(runs["model"])
    summary = (out / "results.md").read_text()
    assert "unet_d2_f16_bands" in summary and "±" in summary
    assert (tmp_path / "nn.png").exists()

    counts = pd.read_csv(out / "tile_counts.csv")
    assert set(counts["seed"]) == {0, 1}
    assert counts.groupby(["model", "seed"])["tile"].nunique().nunique() == 1  # same test tiles
    assert "ΔF1 vs random_forest" in (out / "bootstrap.md").read_text()

    # The standalone command recomputes intervals from the saved counts.
    main(
        [
            "bootstrap",
            "--counts",
            str(out / "tile_counts.csv"),
            "--n",
            "200",
            "--out",
            str(tmp_path / "boot.md"),
        ]
    )
    assert "P(better)" in (tmp_path / "boot.md").read_text()


def test_figure_real_redraws_without_touching_results(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from affine import Affine

    from burnscan.real import save_fire
    from burnscan.stac import Grid

    s = make_scene("savanna", seed=6, size=72)
    grid = Grid("EPSG:32719", Affine(20, 0, 260_000, 0, -20, 6_345_000), 72, 72)
    save_fire(tmp_path / "fire", grid, s.pre, s.post, s.burned, np.ones((72, 72), bool), {})
    out = tmp_path / "fig.png"
    main(
        [
            "figure-real",
            "--data",
            str(tmp_path / "fire"),
            "--tile",
            "24",
            "--models",
            "dnbr_0.10",
            "dnbr_tuned",
            "random_forest",
            "unet_d1_f4_bands",
            "--epochs",
            "1",
            "--device",
            "cpu",
            "--out",
            str(out),
        ]
    )
    assert out.stat().st_size > 0
    assert sorted(p.name for p in (tmp_path / "fire").iterdir()) == [
        "meta.json",
        "post.tif",
        "pre.tif",
        "truth.tif",
    ]
    with pytest.raises(SystemExit, match="unknown model"):
        main(
            [
                "figure-real",
                "--data",
                str(tmp_path / "fire"),
                "--tile",
                "24",
                "--models",
                "svm",
                "--out",
                str(out),
            ]
        )


def test_figure_is_written(tmp_path: Path) -> None:
    out = tmp_path / "fig.png"
    main(["figure", "--scenes-per-region", "2", "--size", "32", "--out", str(out)])
    assert out.stat().st_size > 0
