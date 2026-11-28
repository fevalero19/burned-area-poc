"""Turn official burned-area perimeters (e.g. Copernicus EMS vectors) into pixel masks."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize

from burnscan.scene import BoolArray
from burnscan.stac import BBox, Grid


def _read(path: str | Path) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        raise ValueError(f"{path}: no CRS; cannot place the polygons on the image grid")
    return gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]


def rasterize_vector(path: str | Path, grid: Grid) -> BoolArray:
    """True where a pixel centre falls inside any polygon of the file."""
    gdf = _read(path).to_crs(grid.crs)
    if gdf.empty:
        return np.zeros((grid.height, grid.width), dtype=bool)
    burned = rasterize(
        ((geom, 1) for geom in gdf.geometry),
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        fill=0,
        dtype="uint8",
    )
    result: BoolArray = burned.astype(bool)
    return result


def vector_bbox(path: str | Path, buffer_m: float = 2000.0) -> BBox:
    """Lon/lat bounding box of the polygons, grown by ``buffer_m`` metres.

    The margin adds unburned surroundings, so false positives can be measured too.
    """
    gdf = _read(path)
    utm = gdf.to_crs(gdf.estimate_utm_crs())
    minx, miny, maxx, maxy = utm.buffer(buffer_m).to_crs("EPSG:4326").total_bounds
    return float(minx), float(miny), float(maxx), float(maxy)
