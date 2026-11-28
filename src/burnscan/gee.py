"""Fetch a fire from the Google Earth Engine catalog.

* Imagery: ``COPERNICUS/S2_SR_HARMONIZED``. Cloud, shadow and cirrus pixels are masked with the
  SCL band, then every clear observation in a date window is combined into a median composite.
  The harmonized collection already removes the 2022 (baseline 04.00) offset, so
  reflectance = DN / 10 000.
* Reference: ``MODIS/061/MCD64A1``, NASA's monthly 500 m burned-area product. A pixel is burned
  if any month in the window has a burn date (1-366); it is mapped if the QA band marks it as
  land with valid data in every month.

Pixels are computed by Earth Engine directly on our target grid (``ee.data.computePixels``), so
the downloads line up with each other without any local reprojection.

Needs ``pip install earthengine-api`` and a Google Cloud project registered for Earth Engine.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from rasterio.io import MemoryFile

from burnscan.scene import BoolArray, FloatArray
from burnscan.stac import SCL_INVALID, BBox, Grid, grid_for_bbox

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
S2_BANDS = ("B4", "B8", "B12")  # = B04, B08, B12 in this package
BURN_COLLECTION = "MODIS/061/MCD64A1"
SCALE = 1e-4


def utm_crs(bbox: BBox) -> str:
    """EPSG code of the UTM zone at the centre of a lon/lat bbox."""
    lon = (bbox[0] + bbox[2]) / 2
    lat = (bbox[1] + bbox[3]) / 2
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def grid_request(grid: Grid) -> dict[str, Any]:
    """Our Grid in the PixelGrid format of the Earth Engine REST API."""
    t = grid.transform
    return {
        "dimensions": {"width": grid.width, "height": grid.height},
        "affineTransform": {
            "scaleX": t.a,
            "shearX": t.b,
            "translateX": t.c,
            "shearY": t.d,
            "scaleY": t.e,
            "translateY": t.f,
        },
        "crsCode": grid.crs,
    }


def decode_geotiff(raw: bytes) -> np.ndarray:
    """(bands, H, W) array from GeoTIFF bytes."""
    with MemoryFile(raw) as mem, mem.open() as src:
        return np.asarray(src.read())


def to_reflectance(dn: np.ndarray) -> tuple[FloatArray, BoolArray]:
    """Scale composite DNs to reflectance. 0 means no clear observation: NaN and invalid."""
    valid: BoolArray = np.all(dn > 0, axis=0)
    refl = (dn.astype(np.float32) * SCALE).astype(np.float32)
    refl[:, ~valid] = np.nan
    return refl, valid


def _split_dates(dates: str) -> tuple[str, str]:
    start, end = dates.split("/")
    return start, end


def s2_composite(ee: Any, bbox: BBox, dates: str, max_cloud: float) -> tuple[Any, Any]:
    """Median of cloud-masked scenes in ``dates``; returns (image, collection)."""
    region = ee.Geometry.Rectangle(list(bbox))

    def clear(img: Any) -> Any:
        scl = img.select("SCL")
        bad = scl.eq(SCL_INVALID[0])
        for value in SCL_INVALID[1:]:
            bad = bad.Or(scl.eq(value))
        return img.updateMask(bad.Not())

    col = (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(region)
        .filterDate(*_split_dates(dates))
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
        .map(clear)
    )
    image = col.select(list(S2_BANDS)).median().unmask(0).toUint16()
    return image, col


def burn_reference(ee: Any, dates: str) -> tuple[Any, Any]:
    """Two-band uint8 image: burned (any burn date in window), mapped (valid land every month)."""
    col = ee.ImageCollection(BURN_COLLECTION).filterDate(*_split_dates(dates))
    burned = col.select("BurnDate").max().gt(0)
    # QA bit 0 = land, bit 1 = valid data; both must be set.
    mapped = col.select("QA").map(lambda qa: qa.bitwiseAnd(3).eq(3)).min()
    return ee.Image.cat([burned, mapped]).unmask(0).toUint8(), col


def download(ee: Any, image: Any, grid: Grid) -> np.ndarray:
    raw = ee.data.computePixels(
        {"expression": image, "fileFormat": "GEO_TIFF", "grid": grid_request(grid)}
    )
    return decode_geotiff(raw)


def fetch_fire(
    ee: Any,
    bbox: BBox,
    pre: str,
    post: str,
    truth_dates: str,
    max_cloud: float = 30.0,
    resolution: float = 20.0,
) -> tuple[Grid, FloatArray, FloatArray, BoolArray, BoolArray, dict[str, Any]]:
    """Download pre/post composites and the MODIS reference onto one UTM grid.

    Returns grid, pre, post, burned, mapped, meta.
    """
    grid = grid_for_bbox(bbox, utm_crs(bbox), resolution)

    stacks = []
    meta: dict[str, Any] = {
        "source": "Google Earth Engine",
        "bbox": bbox,
        "crs": grid.crs,
        "resolution_m": resolution,
    }
    for label, dates in (("pre", pre), ("post", post)):
        image, col = s2_composite(ee, bbox, dates, max_cloud)
        n = col.size().getInfo()
        if not n:
            raise ValueError(
                f"no {label}-fire Sentinel-2 scenes in {dates} under {max_cloud}% cloud"
            )
        refl, valid = to_reflectance(download(ee, image, grid))
        stacks.append(refl)
        meta[label] = {
            "collection": S2_COLLECTION,
            "dates": dates,
            "scenes_in_composite": n,
            "valid_fraction": float(valid.mean()),
        }

    ref_image, ref_col = burn_reference(ee, truth_dates)
    if not ref_col.size().getInfo():
        raise ValueError(f"no {BURN_COLLECTION} images in {truth_dates}")
    ref = download(ee, ref_image, grid)
    burned, mapped = ref[0] == 1, ref[1] == 1
    meta["truth"] = {
        "collection": BURN_COLLECTION,
        "dates": truth_dates,
        "native_resolution_m": 500,
        "burned_fraction_of_mapped": float(burned[mapped].mean()) if mapped.any() else 0.0,
    }
    return grid, stacks[0], stacks[1], burned, mapped, meta
