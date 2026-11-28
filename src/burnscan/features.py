"""Per-pixel features for the machine-learning model."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from burnscan.indices import nbr, ndvi
from burnscan.scene import BANDS, FloatArray

FEATURE_NAMES: tuple[str, ...] = (
    *(f"pre_{b}" for b in BANDS),
    *(f"post_{b}" for b in BANDS),
    "nbr_pre",
    "nbr_post",
    "dnbr",
    "ndvi_pre",
    "ndvi_post",
    "dndvi",
)


def pixel_features(pre: FloatArray, post: FloatArray) -> NDArray[np.float32]:
    """Stack bands and indices into a (H*W, n_features) matrix, NaN replaced by 0."""
    nbr_pre, nbr_post = nbr(pre), nbr(post)
    ndvi_pre, ndvi_post = ndvi(pre), ndvi(post)
    layers = [
        *pre,
        *post,
        nbr_pre,
        nbr_post,
        nbr_pre - nbr_post,
        ndvi_pre,
        ndvi_post,
        ndvi_pre - ndvi_post,
    ]
    x = np.stack([np.asarray(layer, dtype=np.float32).ravel() for layer in layers], axis=1)
    result: NDArray[np.float32] = np.nan_to_num(x, nan=0.0)
    return result
