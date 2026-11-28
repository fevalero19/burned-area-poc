from __future__ import annotations

import pytest

from burnscan.scene import Scene
from burnscan.synthetic import make_dataset


@pytest.fixture(scope="session")
def small_dataset() -> list[Scene]:
    """Three scenes per region, small enough for fast tests."""
    return make_dataset(scenes_per_region=3, size=48, seed=1)
