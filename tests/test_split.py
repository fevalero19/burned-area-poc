from __future__ import annotations

from dataclasses import replace

import pytest

from burnscan.scene import Scene
from burnscan.split import split_by_scene


def test_no_scene_is_in_both_train_and_test(small_dataset: list[Scene]) -> None:
    train, test = split_by_scene(small_dataset, test_frac=0.3, seed=0)
    assert {s.scene_id for s in train}.isdisjoint({s.scene_id for s in test})
    assert len(train) + len(test) == len(small_dataset)


def test_every_region_is_on_both_sides(small_dataset: list[Scene]) -> None:
    train, test = split_by_scene(small_dataset, test_frac=0.3, seed=0)
    regions = {s.region for s in small_dataset}
    assert {s.region for s in train} == regions
    assert {s.region for s in test} == regions


def test_split_is_reproducible(small_dataset: list[Scene]) -> None:
    a = split_by_scene(small_dataset, seed=3)
    b = split_by_scene(small_dataset, seed=3)
    assert [s.scene_id for s in a[1]] == [s.scene_id for s in b[1]]


def test_duplicate_scene_ids_are_rejected(small_dataset: list[Scene]) -> None:
    dupe = replace(small_dataset[1], scene_id=small_dataset[0].scene_id)
    with pytest.raises(ValueError, match="unique"):
        split_by_scene([small_dataset[0], dupe])


@pytest.mark.parametrize("frac", [0.0, 1.0, -0.1])
def test_invalid_test_frac(small_dataset: list[Scene], frac: float) -> None:
    with pytest.raises(ValueError):
        split_by_scene(small_dataset, test_frac=frac)
