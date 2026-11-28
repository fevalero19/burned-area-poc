"""Store one real fire on disk, load it back as a Scene, and cut it into tiles.

A fire folder holds:

* ``pre.tif`` / ``post.tif`` — reflectance (B04, B08, B12), NaN where cloudy or no data;
* ``truth.tif`` — 1 burned, 0 not burned, 255 outside the mapped area of interest;
* ``meta.json`` — scene ids, dates, cloud cover and reflectance corrections used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from burnscan.io import read_stack, valid_mask
from burnscan.scene import BoolArray, FloatArray, Scene
from burnscan.stac import Grid

OUTSIDE = 255


def save_fire(
    folder: str | Path,
    grid: Grid,
    pre: FloatArray,
    post: FloatArray,
    truth: BoolArray,
    mapped: BoolArray,
    meta: dict[str, Any],
) -> None:
    """Write a fire folder. ``mapped`` marks pixels inside the reference map's area of interest."""
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    base = {**grid.profile(), "compress": "deflate"}
    for name, stack in (("pre.tif", pre), ("post.tif", post)):
        with rasterio.open(out / name, "w", **base, count=3, dtype="float32", nodata=np.nan) as d:
            d.write(stack.astype(np.float32))
    labels = np.where(mapped, truth.astype(np.uint8), OUTSIDE).astype(np.uint8)
    with rasterio.open(out / "truth.tif", "w", **base, count=1, dtype="uint8", nodata=OUTSIDE) as d:
        d.write(labels, 1)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")


def load_fire(folder: str | Path, region: str | None = None) -> Scene:
    """Read a fire folder as one Scene. Valid = clear in both images and inside the mapped area."""
    path = Path(folder)
    pre, _ = read_stack(path / "pre.tif")
    post, _ = read_stack(path / "post.tif")
    with rasterio.open(path / "truth.tif") as src:
        labels = src.read(1)
    valid = valid_mask(pre, post) & (labels != OUTSIDE)
    return Scene(
        scene_id=path.name,
        region=region or path.name,
        pre=np.nan_to_num(pre, nan=0.0),
        post=np.nan_to_num(post, nan=0.0),
        burned=labels == 1,
        valid=valid,
    )


def tile_scene(scene: Scene, tile: int = 128, min_valid: float = 0.5) -> list[Scene]:
    """Cut a scene into ``tile`` x ``tile`` blocks, dropping blocks that are mostly invalid.

    Tiles are the unit of the train/test split for a single large fire. Neighbouring tiles
    still share a border, so some spatial correlation remains between train and test.
    """
    if tile <= 0:
        raise ValueError("tile must be positive")
    _, h, w = scene.pre.shape
    tiles = []
    for r in range(0, h - tile + 1, tile):
        for c in range(0, w - tile + 1, tile):
            win = (slice(r, r + tile), slice(c, c + tile))
            valid = scene.valid[win]
            if valid.mean() < min_valid:
                continue
            tiles.append(
                Scene(
                    scene_id=f"{scene.scene_id}-r{r // tile}-c{c // tile}",
                    region=scene.region,
                    pre=scene.pre[(slice(None), *win)],
                    post=scene.post[(slice(None), *win)],
                    burned=scene.burned[win],
                    valid=valid,
                )
            )
    return tiles
