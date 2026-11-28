from __future__ import annotations

import numpy as np
import pytest

from burnscan.scene import BANDS, Scene
from burnscan.synthetic import REGIONS, make_scene


@pytest.mark.parametrize("region", sorted(REGIONS))
def test_scene_shapes_and_ranges(region: str) -> None:
    s = make_scene(region, seed=0, size=64)
    assert s.pre.shape == s.post.shape == (len(BANDS), 64, 64)
    assert s.pre.dtype == np.float32
    assert s.pre.min() >= 0 and s.post.max() <= 1
    assert s.burned.any(), "every scene should contain a burn scar"
    assert (~s.valid).any(), "clouds should mask some pixels"


def test_same_seed_gives_same_scene() -> None:
    a, b = make_scene("forest", seed=7, size=32), make_scene("forest", seed=7, size=32)
    np.testing.assert_array_equal(a.post, b.post)
    np.testing.assert_array_equal(a.burned, b.burned)


def test_unknown_region_raises() -> None:
    with pytest.raises(ValueError, match="unknown region"):
        make_scene("tundra", seed=0)


def test_scene_validates_shapes() -> None:
    img = np.zeros((3, 4, 4), np.float32)
    with pytest.raises(ValueError):
        Scene("x", "r", img, img[:, :2], np.zeros((4, 4), bool), np.ones((4, 4), bool))
    with pytest.raises(ValueError):
        Scene("x", "r", img, img, np.zeros((2, 2), bool), np.ones((4, 4), bool))
