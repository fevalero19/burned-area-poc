"""Train/test splits by scene, so no pixel of a test scene is ever seen in training.

Splitting random pixels instead would put neighbouring, near-identical pixels on both sides
and inflate the metrics (spatial leakage).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from burnscan.scene import Scene


def split_by_scene(
    scenes: Sequence[Scene], test_frac: float = 0.3, seed: int = 0
) -> tuple[list[Scene], list[Scene]]:
    """Split whole scenes into train and test, stratified by region.

    Every region with at least two scenes gets at least one scene on each side,
    so per-region test metrics always exist.
    """
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be between 0 and 1")
    ids = [s.scene_id for s in scenes]
    if len(set(ids)) != len(ids):
        raise ValueError("scene_id values must be unique")

    rng = np.random.default_rng(seed)
    by_region: dict[str, list[Scene]] = defaultdict(list)
    for s in scenes:
        by_region[s.region].append(s)

    train: list[Scene] = []
    test: list[Scene] = []
    for region in sorted(by_region):
        group = by_region[region]
        order = rng.permutation(len(group))
        n_test = math.ceil(test_frac * len(group)) if len(group) > 1 else 0
        n_test = min(n_test, len(group) - 1)
        test += [group[i] for i in order[:n_test]]
        train += [group[i] for i in order[n_test:]]
    return train, test
