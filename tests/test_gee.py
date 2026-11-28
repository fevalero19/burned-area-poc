"""Earth Engine path, tested offline with a mocked `ee` module and synthetic downloads."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from burnscan import gee
from burnscan.stac import SCL_INVALID, grid_for_bbox
from burnscan.synthetic import make_scene

VALPARAISO = (-71.62, -33.20, -71.28, -32.95)
SMALL = (-71.50, -33.06, -71.48, -33.04)  # ~2 km box, keeps tests fast


def test_utm_zone_from_bbox() -> None:
    assert gee.utm_crs(VALPARAISO) == "EPSG:32719"  # central Chile: zone 19 south
    assert gee.utm_crs((-74.1, 4.6, -74.0, 4.7)) == "EPSG:32618"  # Bogotá: zone 18 north


def test_grid_request_matches_the_grid() -> None:
    grid = grid_for_bbox(SMALL, gee.utm_crs(SMALL), 20)
    req = gee.grid_request(grid)
    assert req["crsCode"] == "EPSG:32719"
    assert req["dimensions"] == {"width": grid.width, "height": grid.height}
    assert req["affineTransform"]["scaleX"] == 20
    assert req["affineTransform"]["scaleY"] == -20
    assert req["affineTransform"]["translateX"] == grid.transform.c


def test_decode_geotiff_round_trip() -> None:
    data = np.arange(2 * 3 * 4, dtype=np.uint16).reshape(2, 3, 4)
    meta = {
        "driver": "GTiff",
        "width": 4,
        "height": 3,
        "count": 2,
        "dtype": "uint16",
        "crs": "EPSG:32719",
        "transform": from_origin(0, 0, 20, 20),
    }
    with MemoryFile() as mem:
        with mem.open(**meta) as dst:
            dst.write(data)
        raw = mem.read()
    np.testing.assert_array_equal(gee.decode_geotiff(raw), data)


def test_to_reflectance_scales_and_masks_empty_pixels() -> None:
    dn = np.array([[[1000, 0]], [[3000, 2000]], [[500, 400]]], dtype=np.uint16)
    refl, valid = gee.to_reflectance(dn)
    np.testing.assert_allclose(refl[:, 0, 0], [0.1, 0.3, 0.05], rtol=1e-6)
    assert valid.tolist() == [[True, False]]
    assert np.isnan(refl[:, 0, 1]).all()


def test_cloud_mask_uses_every_invalid_scl_class() -> None:
    ee = MagicMock()
    gee.s2_composite(ee, SMALL, "2024-02-05/2024-03-15", 30)
    col = ee.ImageCollection.return_value.filterBounds.return_value.filterDate.return_value
    clear = col.filter.return_value.map.call_args.args[0]

    img = MagicMock()
    clear(img)
    scl = img.select.return_value
    checked = [c.args[0] for c in scl.eq.call_args_list]
    assert checked == list(SCL_INVALID)
    img.updateMask.assert_called_once()


def synthetic_downloads(bbox: tuple[float, float, float, float]) -> list[np.ndarray]:
    """What Earth Engine would return for pre, post and the MODIS reference, in that order."""
    grid = grid_for_bbox(bbox, gee.utm_crs(bbox), 20)
    h, w = grid.height, grid.width
    s = make_scene("forest", seed=5, size=max(h, w))
    crop = (slice(None), slice(0, h), slice(0, w))
    pre = np.clip(np.round(s.pre[crop] * 10_000), 1, None).astype(np.uint16)
    post = np.clip(np.round(s.post[crop] * 10_000), 1, None).astype(np.uint16)
    post[:, ~s.valid[:h, :w]] = 0  # no clear observation under the cloud
    ref = np.stack([s.burned[:h, :w], np.ones((h, w), bool)]).astype(np.uint8)
    return [pre, post, ref]


@pytest.fixture
def fake_downloads(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[np.ndarray]]:
    arrays = synthetic_downloads(SMALL)
    queue = list(arrays)
    monkeypatch.setattr(gee, "download", lambda ee, image, grid: queue.pop(0))
    yield arrays


def test_fetch_fire_assembles_pre_post_and_reference(fake_downloads: list[np.ndarray]) -> None:
    ee = MagicMock()
    grid, pre, post, burned, mapped, meta = gee.fetch_fire(
        ee, SMALL, "2023-12-01/2024-02-01", "2024-02-05/2024-03-15", "2024-02-01/2024-03-01"
    )
    assert pre.shape == post.shape == (3, grid.height, grid.width)
    np.testing.assert_allclose(pre, fake_downloads[0] * 1e-4, rtol=1e-5)
    assert np.isnan(post[:, fake_downloads[1][0] == 0]).all()
    np.testing.assert_array_equal(burned, fake_downloads[2][0] == 1)
    assert mapped.all()
    assert meta["truth"]["collection"] == "MODIS/061/MCD64A1"


def test_fetch_fire_fails_clearly_without_scenes(fake_downloads: list[np.ndarray]) -> None:
    ee = MagicMock()
    col: Any = ee.ImageCollection.return_value.filterBounds.return_value.filterDate.return_value
    col.filter.return_value.map.return_value.size.return_value.getInfo.return_value = 0
    with pytest.raises(ValueError, match="no pre-fire Sentinel-2 scenes"):
        gee.fetch_fire(ee, SMALL, "2023-12-01/2024-02-01", "2024-02-05/2024-03-15", "2024-02")


def test_downloads_are_georeferenced_like_the_grid(tmp_path: Any) -> None:
    """A fire folder written from Earth Engine data has the grid's CRS and transform."""
    from burnscan.real import save_fire

    grid = grid_for_bbox(SMALL, gee.utm_crs(SMALL), 20)
    pre_dn, post_dn, ref = synthetic_downloads(SMALL)
    pre, _ = gee.to_reflectance(pre_dn)
    post, _ = gee.to_reflectance(post_dn)
    save_fire(tmp_path, grid, pre, post, ref[0] == 1, ref[1] == 1, {})
    with rasterio.open(tmp_path / "truth.tif") as src:
        assert src.crs.to_epsg() == 32719
        assert src.transform == grid.transform
