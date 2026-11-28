"""Write a synthetic scene as Sentinel-2 L2A-style files, to test the real-data path offline.

Mimics Earth Search: uint16 COG-like GeoTIFFs, red/nir at 10 m, swir22/scl at 20 m, nodata 0,
and the +1000 DN BOA offset of processing baseline >= 04.00.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pystac
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from shapely.geometry import box, mapping

CRS = "EPSG:32719"  # UTM 19S, central Chile
X0, Y0 = 260_000.0, 6_345_000.0  # near Valparaíso


def bounds(size_20m: int) -> tuple[float, float, float, float]:
    """UTM bounds of a fake image of ``size_20m`` x ``size_20m`` pixels at 20 m."""
    return X0, Y0 - 20 * size_20m, X0 + 20 * size_20m, Y0


def lonlat_bbox(size_20m: int, margin_px: int = 0) -> tuple[float, float, float, float]:
    left, bottom, right, top = bounds(size_20m)
    m = 20 * margin_px
    w, s, e, n = transform_bounds(CRS, "EPSG:4326", left + m, bottom + m, right - m, top - m)
    return float(w), float(s), float(e), float(n)


def _write(path: Path, data: np.ndarray, res: float) -> None:
    meta = {
        "driver": "GTiff",
        "height": data.shape[0],
        "width": data.shape[1],
        "count": 1,
        "dtype": "uint16",
        "crs": CRS,
        "transform": from_origin(X0, Y0, res, res),
        "nodata": 0,
    }
    with rasterio.open(path, "w", **meta) as dst:
        dst.write(data.astype(np.uint16), 1)


def write_item(
    folder: Path,
    item_id: str,
    stack: np.ndarray,
    cloud: np.ndarray,
    date: str,
    cloud_cover: float = 5.0,
    baseline: str = "05.10",
) -> pystac.Item:
    """Fake STAC item whose assets are local files. ``stack`` is reflectance at 20 m."""
    folder.mkdir(parents=True, exist_ok=True)
    add = 1000 if float(baseline) >= 4 else 0
    dn = np.clip(np.round(stack * 10_000) + add, 1, 65_535)
    up = np.kron(dn, np.ones((1, 2, 2)))  # 10 m version for red and nir
    paths = {"red": (up[0], 10), "nir": (up[1], 10), "swir22": (dn[2], 20)}
    scl = np.where(cloud, 9, 4)  # 9 = cloud high probability, 4 = vegetation
    item_box = box(*lonlat_bbox(stack.shape[1]))
    item = pystac.Item(
        id=item_id,
        geometry=mapping(item_box),
        bbox=list(item_box.bounds),
        datetime=datetime.fromisoformat(date),
        properties={"eo:cloud_cover": cloud_cover, "s2:processing_baseline": baseline},
    )
    for key, (data, res) in {**paths, "scl": (scl, 20)}.items():
        path = folder / f"{item_id}_{key}.tif"
        _write(path, data, res)
        item.add_asset(key, pystac.Asset(href=str(path)))
    return item
