from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pytest
from fake_s2 import CRS, X0, Y0
from shapely.geometry import box

from burnscan.groundtruth import rasterize_vector, vector_bbox
from burnscan.stac import grid_for_bbox

# A 1 km x 1 km burned square inside the test area, in UTM.
SQUARE = box(X0 + 400, Y0 - 1400, X0 + 1400, Y0 - 400)


def _save(tmp_path: Path, crs: str | None, name: str = "burned.gpkg") -> Path:
    path = tmp_path / name
    gdf = gpd.GeoDataFrame(geometry=[SQUARE], crs=CRS)
    if crs is None:
        gdf = gpd.GeoDataFrame(geometry=[SQUARE])
    elif crs != CRS:
        gdf = gdf.to_crs(crs)
    gdf.to_file(path)
    return path


def test_rasterized_area_matches_polygon_area(tmp_path: Path) -> None:
    path = _save(tmp_path, "EPSG:4326")  # reference maps often come in lon/lat
    grid = grid_for_bbox(vector_bbox(path, buffer_m=500), CRS, resolution=20)
    mask = rasterize_vector(path, grid)
    assert mask.sum() * 20 * 20 == pytest.approx(SQUARE.area, rel=0.05)


def test_bbox_includes_a_buffer(tmp_path: Path) -> None:
    path = _save(tmp_path, CRS)
    tight = vector_bbox(path, buffer_m=0)
    wide = vector_bbox(path, buffer_m=2000)
    assert wide[0] < tight[0] and wide[1] < tight[1]
    assert wide[2] > tight[2] and wide[3] > tight[3]


@pytest.mark.filterwarnings("ignore:'crs' was not provided")
def test_missing_crs_is_rejected(tmp_path: Path) -> None:
    path = _save(tmp_path, None, name="nocrs.shp")
    with pytest.raises(ValueError, match="no CRS"):
        vector_bbox(path)
