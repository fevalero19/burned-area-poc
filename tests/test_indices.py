from __future__ import annotations

import numpy as np

from burnscan.indices import dnbr, nbr, ndvi, normalized_difference


def stack(red: float, nir: float, swir2: float) -> np.ndarray:
    return np.array([red, nir, swir2], dtype=np.float32).reshape(3, 1, 1)


def test_normalized_difference_known_values() -> None:
    np.testing.assert_allclose(
        normalized_difference(np.array([0.5, 0.2]), np.array([0.1, 0.2])), [0.6667, 0.0], atol=1e-4
    )


def test_normalized_difference_is_nan_when_both_are_zero() -> None:
    assert np.isnan(normalized_difference(np.array([0.0]), np.array([0.0])))[0]


def test_ndvi_and_nbr_use_the_right_bands() -> None:
    s = stack(red=0.1, nir=0.5, swir2=0.3)
    np.testing.assert_allclose(ndvi(s), [[(0.5 - 0.1) / 0.6]], rtol=1e-6)
    np.testing.assert_allclose(nbr(s), [[(0.5 - 0.3) / 0.8]], rtol=1e-6)


def test_dnbr_is_positive_when_vegetation_burns() -> None:
    healthy, burned = stack(0.03, 0.32, 0.09), stack(0.07, 0.11, 0.22)
    assert dnbr(healthy, burned)[0, 0] > 0.6
    assert dnbr(healthy, healthy)[0, 0] == 0
