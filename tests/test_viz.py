from __future__ import annotations

from pathlib import Path

import matplotlib.image as mpimg
import pytest

from burnscan.models import DNBRThreshold
from burnscan.synthetic import make_scene
from burnscan.viz import plot_scene


@pytest.mark.parametrize("n_models", [2, 3])
def test_grid_has_two_columns_and_caption_adds_height(tmp_path: Path, n_models: int) -> None:
    s = make_scene("forest", seed=0, size=48)
    models = [DNBRThreshold(t) for t in (0.1, 0.2, 0.3)[:n_models]]
    plain, captioned = tmp_path / "plain.png", tmp_path / "captioned.png"
    plot_scene(s, models, plain)
    plot_scene(s, models, captioned, caption="Row 1: before and after. " * 12)

    a, b = mpimg.imread(plain), mpimg.imread(captioned)
    assert a.shape[1] == b.shape[1]  # same width: two panel columns
    assert b.shape[0] > a.shape[0]  # caption adds height below the grid
    assert a.shape[0] > a.shape[1]  # 6-7 panels in 2 columns: taller than wide
