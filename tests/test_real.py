from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from affine import Affine

from burnscan.real import load_fire, save_fire, tile_scene
from burnscan.stac import Grid
from burnscan.synthetic import make_scene

GRID = Grid("EPSG:32719", Affine(20, 0, 260_000, 0, -20, 6_345_000), 64, 64)


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    s = make_scene("savanna", seed=2, size=64)
    pre = s.pre.copy()
    pre[:, ~s.valid] = np.nan  # clouds as NaN, like `fetch` writes them
    mapped = np.ones((64, 64), dtype=bool)
    mapped[:, :8] = False  # left strip outside the reference map
    save_fire(tmp_path / "fire", GRID, pre, s.post, s.burned, mapped, {"note": "test"})

    loaded = load_fire(tmp_path / "fire", region="chile")
    assert loaded.scene_id == "fire" and loaded.region == "chile"
    np.testing.assert_array_equal(loaded.burned[:, 8:], s.burned[:, 8:])
    np.testing.assert_array_equal(loaded.valid, s.valid & mapped)
    assert np.isfinite(loaded.pre).all()
    assert (tmp_path / "fire" / "meta.json").exists()


def test_tiles_cover_the_scene_with_unique_ids() -> None:
    s = make_scene("forest", seed=0, size=64)
    tiles = tile_scene(s, tile=16, min_valid=0.0)
    assert len(tiles) == 16
    assert len({t.scene_id for t in tiles}) == 16
    assert sum(int(t.burned.sum()) for t in tiles) == int(s.burned.sum())


def test_mostly_invalid_tiles_are_dropped() -> None:
    s = make_scene("forest", seed=0, size=64)
    valid = s.valid.copy()
    valid[:32, :] = False
    s2 = type(s)(s.scene_id, s.region, s.pre, s.post, s.burned, valid)
    assert len(tile_scene(s2, tile=32, min_valid=0.5)) <= 2


def test_tile_size_must_be_positive() -> None:
    with pytest.raises(ValueError):
        tile_scene(make_scene("forest", seed=0, size=16), tile=0)
