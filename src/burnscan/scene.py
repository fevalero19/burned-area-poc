"""Core data structure shared by every module."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

#: Sentinel-2 bands used everywhere, in this order: red, NIR, SWIR-2.
#: NBR uses NIR (B08) and SWIR-2 (B12); NDVI uses red (B04) and NIR (B08).
BANDS: tuple[str, ...] = ("B04", "B08", "B12")
RED, NIR, SWIR2 = 0, 1, 2

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class Scene:
    """A pre-fire / post-fire image pair with its ground truth.

    Attributes:
        scene_id: Unique identifier. Train/test splits are done on this, never on pixels.
        region: Group used to break metrics down (e.g. biome or satellite tile).
        pre: Surface reflectance before the fire, shape (len(BANDS), H, W).
        post: Surface reflectance after the fire, same shape as ``pre``.
        burned: Ground-truth burned mask, shape (H, W).
        valid: Pixels usable for training and evaluation (False under clouds or no data).
    """

    scene_id: str
    region: str
    pre: FloatArray
    post: FloatArray
    burned: BoolArray
    valid: BoolArray

    def __post_init__(self) -> None:
        if self.pre.shape != self.post.shape:
            raise ValueError(f"pre {self.pre.shape} and post {self.post.shape} differ")
        if self.pre.ndim != 3 or self.pre.shape[0] != len(BANDS):
            raise ValueError(f"expected shape ({len(BANDS)}, H, W), got {self.pre.shape}")
        if self.burned.shape != self.pre.shape[1:] or self.valid.shape != self.pre.shape[1:]:
            raise ValueError("burned and valid masks must have shape (H, W)")
