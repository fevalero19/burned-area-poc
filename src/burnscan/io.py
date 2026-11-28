"""Read Sentinel-2 stacks and write masks as GeoTIFF, keeping georeferencing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from burnscan.scene import BANDS, BoolArray, FloatArray


def read_stack(
    path: str | Path, scale: float = 1e-4, offset: float = 0.0
) -> tuple[FloatArray, dict[str, Any]]:
    """Read a (B04, B08, B12) GeoTIFF as float32 reflectance.

    Integer data is treated as Sentinel-2 L2A digital numbers:
    ``reflectance = (DN + offset) * scale``. For products from processing baseline 04.00
    (January 2022) onwards, pass ``offset=-1000`` (the BOA_ADD_OFFSET). Float data is
    returned as is. Nodata pixels become NaN.

    Returns the array (bands, H, W) and the rasterio profile, for writing outputs.
    """
    with rasterio.open(path) as src:
        if src.count != len(BANDS):
            raise ValueError(f"{path}: expected {len(BANDS)} bands {BANDS}, found {src.count}")
        raw = src.read()
        profile: dict[str, Any] = dict(src.profile)
        nodata = src.nodata

    data = raw.astype(np.float32)
    if np.issubdtype(raw.dtype, np.integer):
        data = (data + offset) * scale
    if nodata is not None:
        data[:, np.any(raw == nodata, axis=0)] = np.nan
    return data, profile


def valid_mask(*stacks: FloatArray) -> BoolArray:
    """Pixels that are finite in every band of every stack."""
    mask: BoolArray = np.logical_and.reduce([np.all(np.isfinite(s), axis=0) for s in stacks])
    return mask


def write_mask(
    path: str | Path, mask: BoolArray, profile: dict[str, Any], valid: BoolArray | None = None
) -> None:
    """Write a single-band uint8 mask: 1 burned, 0 not burned, 255 no data."""
    out = mask.astype(np.uint8)
    if valid is not None:
        out[~valid] = 255
    meta = {
        **profile,
        "count": 1,
        "dtype": "uint8",
        "nodata": 255,
        "compress": "deflate",
    }
    with rasterio.open(path, "w", **meta) as dst:
        dst.write(out, 1)
