"""Spectral indices used for burned-area mapping."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from burnscan.scene import NIR, RED, SWIR2

Array = NDArray[np.floating]


def normalized_difference(a: Array, b: Array) -> NDArray[np.float64]:
    """(a - b) / (a + b). Returns NaN where a + b == 0."""
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    denom = a64 + b64
    out = np.full(np.broadcast(a64, b64).shape, np.nan)
    np.divide(a64 - b64, denom, out=out, where=denom != 0)
    return out


def ndvi(stack: Array) -> NDArray[np.float64]:
    """Normalized Difference Vegetation Index from a (bands, H, W) stack."""
    return normalized_difference(stack[NIR], stack[RED])


def nbr(stack: Array) -> NDArray[np.float64]:
    """Normalized Burn Ratio from a (bands, H, W) stack: (NIR - SWIR2) / (NIR + SWIR2)."""
    return normalized_difference(stack[NIR], stack[SWIR2])


def dnbr(pre: Array, post: Array) -> NDArray[np.float64]:
    """Differenced NBR (pre - post). Burned vegetation gives large positive values."""
    return nbr(pre) - nbr(post)
