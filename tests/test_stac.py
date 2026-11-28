from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pystac
import pytest
from fake_s2 import CRS, X0, Y0, lonlat_bbox, write_item
from shapely.geometry import box, mapping

from burnscan import stac
from burnscan.synthetic import make_scene


def test_grid_is_snapped_to_the_resolution() -> None:
    grid = stac.grid_for_bbox(lonlat_bbox(50), CRS, resolution=20)
    assert grid.transform.a == 20 and grid.transform.e == -20
    assert grid.transform.c % 20 == 0 and grid.transform.f % 20 == 0
    assert grid.width >= 50 and grid.height >= 50


def _item(
    props: dict[str, Any], raster_bands: list[dict[str, float]] | None = None
) -> tuple[pystac.Item, pystac.Asset]:
    item = pystac.Item("x", None, None, np.datetime64("2024-01-01").astype(object), props)
    extra = {"raster:bands": raster_bands} if raster_bands else {}
    return item, pystac.Asset(href="x.tif", extra_fields=extra)


@pytest.mark.parametrize(
    ("props", "bands", "expected"),
    [
        ({"s2:processing_baseline": "05.10"}, None, (1e-4, -0.1)),
        ({"s2:processing_baseline": "03.01"}, None, (1e-4, 0.0)),
        (
            {"s2:processing_baseline": "05.10", "earthsearch:boa_offset_applied": True},
            None,
            (1e-4, 0.0),
        ),
        ({"s2:processing_baseline": "05.10"}, [{"scale": 1e-4, "offset": -0.1}], (1e-4, -0.1)),
    ],
)
def test_reflectance_params(
    props: dict[str, Any], bands: list[dict[str, float]] | None, expected: tuple[float, float]
) -> None:
    item, asset = _item(props, bands)
    assert stac.reflectance_params(item, asset) == pytest.approx(expected)


def test_read_item_recovers_reflectance_and_masks_clouds(tmp_path: Path) -> None:
    scene = make_scene("forest", seed=0, size=40)
    cloud = ~scene.valid
    item = write_item(tmp_path, "post", scene.post, cloud, "2024-02-07")
    grid = stac.grid_for_bbox(lonlat_bbox(40, margin_px=2), CRS)

    stack, valid, info = stac.read_item(item, grid)
    assert info["reflectance"]["B12"]["offset"] == pytest.approx(-0.1)

    # Map grid pixels back onto the fake image (both grids are aligned to 20 m).
    row0 = int((Y0 - grid.transform.f) / 20)
    col0 = int((grid.transform.c - X0) / 20)
    rows = slice(row0, row0 + grid.height)
    cols = slice(col0, col0 + grid.width)
    expected = scene.post[:, rows, cols]
    expected_valid = scene.valid[rows, cols]

    np.testing.assert_array_equal(valid, expected_valid)
    np.testing.assert_allclose(stack[:, valid], expected[:, valid], atol=2e-4)
    assert np.isnan(stack[:, ~valid]).all()


class _FakeSearch:
    def __init__(self, items: list[pystac.Item]) -> None:
        self._items = items

    def items(self) -> list[pystac.Item]:
        return self._items


def test_search_keeps_covering_scenes_least_cloudy_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bbox = (-71.5, -33.1, -71.4, -33.0)

    def make(item_id: str, cloud: float, geom_box: tuple[float, ...]) -> pystac.Item:
        g = box(*geom_box)
        return pystac.Item(
            item_id,
            mapping(g),
            list(g.bounds),
            np.datetime64("2024-02-07").astype(object),
            {"eo:cloud_cover": cloud},
        )

    big = (-72.0, -34.0, -71.0, -32.0)
    items = [
        make("cloudy", 15, big),
        make("partial", 1, (-71.45, -33.1, -71.0, -32.0)),
        make("clear", 5, big),
    ]

    class FakeClient:
        def search(self, **kwargs: Any) -> _FakeSearch:
            assert kwargs["collections"] == [stac.COLLECTION]
            return _FakeSearch(items)

    monkeypatch.setattr("pystac_client.Client.open", lambda url: FakeClient())
    found = stac.search(bbox, "2024-02-05/2024-03-05")
    assert [i.id for i in found] == ["clear", "cloudy"]
