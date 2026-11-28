"""Find and read real Sentinel-2 L2A scenes from Earth Search (AWS Open Data, no login).

Only the pixels inside the area of interest are downloaded: the images are Cloud Optimized
GeoTIFFs, so rasterio reads just the needed blocks over HTTP. Every band is resampled to one
common grid so the pre- and post-fire images line up pixel by pixel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pystac
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from shapely.geometry import box, shape

from burnscan.scene import BoolArray, FloatArray

EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"

#: Our band names -> Earth Search asset keys.
ASSETS: dict[str, str] = {"B04": "red", "B08": "nir", "B12": "swir22"}

#: Scene Classification (SCL) values treated as unusable: no data, saturated/defective,
#: cloud shadow, cloud medium probability, cloud high probability, thin cirrus.
SCL_INVALID: tuple[int, ...] = (0, 1, 3, 8, 9, 10)

#: GDAL settings for reading COGs over HTTP: skip directory listings, fewer round trips.
GDAL_ENV: dict[str, str] = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
}

BBox = tuple[float, float, float, float]  # (min lon, min lat, max lon, max lat)


@dataclass(frozen=True)
class Grid:
    """Target pixel grid shared by every layer of a fire."""

    crs: str
    transform: Affine
    width: int
    height: int

    def profile(self) -> dict[str, Any]:
        return {
            "driver": "GTiff",
            "crs": self.crs,
            "transform": self.transform,
            "width": self.width,
            "height": self.height,
        }


def grid_for_bbox(bbox: BBox, crs: str, resolution: float = 20.0) -> Grid:
    """Grid in ``crs`` covering a lon/lat bbox, snapped to multiples of ``resolution``.

    20 m is the native resolution of B12 (SWIR-2), the coarsest band NBR needs.
    """
    left, bottom, right, top = transform_bounds("EPSG:4326", crs, *bbox)
    left = math.floor(left / resolution) * resolution
    bottom = math.floor(bottom / resolution) * resolution
    right = math.ceil(right / resolution) * resolution
    top = math.ceil(top / resolution) * resolution
    return Grid(
        crs=crs,
        transform=from_origin(left, top, resolution, resolution),
        width=int(round((right - left) / resolution)),
        height=int(round((top - bottom) / resolution)),
    )


def search(
    bbox: BBox,
    dates: str,
    max_cloud: float = 20.0,
    url: str = EARTH_SEARCH,
) -> list[pystac.Item]:
    """Scenes that fully cover ``bbox`` within ``dates`` ("YYYY-MM-DD/YYYY-MM-DD").

    Sorted from least to most cloudy (scene-level cloud cover).
    """
    from pystac_client import Client

    found = Client.open(url).search(
        collections=[COLLECTION],
        bbox=bbox,
        datetime=dates,
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    area = box(*bbox)
    items = [i for i in found.items() if i.geometry and shape(i.geometry).contains(area)]
    return sorted(items, key=lambda i: float(i.properties.get("eo:cloud_cover", 100.0)))


def reflectance_params(item: pystac.Item, asset: pystac.Asset) -> tuple[float, float]:
    """(scale, offset) turning digital numbers into surface reflectance.

    Uses the asset's ``raster:bands`` metadata when it carries a non-zero offset. Otherwise, for
    processing baseline 04.00 or later (from January 2022), applies the -0.1 BOA offset unless
    the item says it was already removed (``earthsearch:boa_offset_applied``).
    """
    bands = asset.extra_fields.get("raster:bands") or [{}]
    scale = float(bands[0].get("scale", 1e-4))
    offset = float(bands[0].get("offset", 0.0))
    if offset != 0:
        return scale, offset
    if item.properties.get("earthsearch:boa_offset_applied") is True:
        return scale, 0.0
    baseline = float(item.properties.get("s2:processing_baseline", "0") or 0)
    return (scale, -0.1) if baseline >= 4.0 else (scale, 0.0)


def _read_to_grid(href: str, grid: Grid, resampling: Resampling) -> FloatArray:
    """Read one band onto ``grid``. Nodata (0 for Sentinel-2 COGs) becomes NaN."""
    with (
        rasterio.Env(**GDAL_ENV),
        rasterio.open(href) as src,
        WarpedVRT(
            src,
            crs=grid.crs,
            transform=grid.transform,
            width=grid.width,
            height=grid.height,
            resampling=resampling,
            src_nodata=src.nodata if src.nodata is not None else 0,
            nodata=0,
        ) as vrt,
    ):
        data: FloatArray = vrt.read(1).astype(np.float32)
    data[data == 0] = np.nan
    return data


def item_crs(item: pystac.Item) -> str:
    """CRS of the item's images, read from the red band header."""
    with rasterio.Env(**GDAL_ENV), rasterio.open(item.assets[ASSETS["B04"]].href) as src:
        return str(src.crs)


def read_item(item: pystac.Item, grid: Grid) -> tuple[FloatArray, BoolArray, dict[str, Any]]:
    """Reflectance stack (B04, B08, B12) on ``grid``, its valid mask, and what was applied.

    Pixels flagged by SCL as cloud, shadow, cirrus, saturated or no data are set to NaN and
    marked invalid.
    """
    bands = []
    corrections: dict[str, Any] = {}
    for name, key in ASSETS.items():
        asset = item.assets[key]
        scale, offset = reflectance_params(item, asset)
        corrections[name] = {"scale": scale, "offset": offset}
        # Average: each 20 m pixel is the mean of the 10 m pixels it contains.
        bands.append(_read_to_grid(asset.href, grid, Resampling.average) * scale + offset)
    stack = np.stack(bands).astype(np.float32)

    scl = _read_to_grid(item.assets["scl"].href, grid, Resampling.nearest)
    valid: BoolArray = (
        np.isfinite(scl) & ~np.isin(scl, SCL_INVALID) & np.all(np.isfinite(stack), axis=0)
    )
    stack[:, ~valid] = np.nan
    info = {
        "id": item.id,
        "datetime": item.properties.get("datetime"),
        "cloud_cover": item.properties.get("eo:cloud_cover"),
        "processing_baseline": item.properties.get("s2:processing_baseline"),
        "valid_fraction": float(valid.mean()),
        "reflectance": corrections,
    }
    return stack, valid, info
