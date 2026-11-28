from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from burnscan.io import read_stack, valid_mask, write_mask

PROFILE = {
    "driver": "GTiff",
    "height": 4,
    "width": 5,
    "crs": "EPSG:32719",
    "transform": from_origin(300_000, 6_000_000, 10, 10),
}


def _write(path: Path, data: np.ndarray, nodata: float | None = None) -> None:
    meta = {**PROFILE, "count": data.shape[0], "dtype": str(data.dtype), "nodata": nodata}
    with rasterio.open(path, "w", **meta) as dst:
        dst.write(data)


def test_integer_dns_are_scaled_to_reflectance(tmp_path: Path) -> None:
    dn = np.full((3, 4, 5), 2000, dtype=np.uint16)
    _write(tmp_path / "s2.tif", dn)
    data, profile = read_stack(tmp_path / "s2.tif")
    np.testing.assert_allclose(data, 0.2)
    assert profile["crs"].to_epsg() == 32719


def test_l2a_offset_is_applied(tmp_path: Path) -> None:
    _write(tmp_path / "s2.tif", np.full((3, 4, 5), 3000, dtype=np.uint16))
    data, _ = read_stack(tmp_path / "s2.tif", offset=-1000)
    np.testing.assert_allclose(data, 0.2)


def test_nodata_becomes_nan_and_invalid(tmp_path: Path) -> None:
    dn = np.full((3, 4, 5), 1000, dtype=np.uint16)
    dn[1, 0, 0] = 0
    _write(tmp_path / "s2.tif", dn, nodata=0)
    data, _ = read_stack(tmp_path / "s2.tif")
    assert np.isnan(data[:, 0, 0]).all()
    assert not valid_mask(data)[0, 0] and valid_mask(data)[1, 1]


def test_wrong_band_count_raises(tmp_path: Path) -> None:
    _write(tmp_path / "two.tif", np.zeros((2, 4, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="expected 3 bands"):
        read_stack(tmp_path / "two.tif")


def test_mask_round_trip_keeps_georeferencing(tmp_path: Path) -> None:
    mask = np.zeros((4, 5), dtype=bool)
    mask[1, 2] = True
    valid = np.ones((4, 5), dtype=bool)
    valid[3, 4] = False
    write_mask(tmp_path / "mask.tif", mask, {**PROFILE, "count": 3, "dtype": "float32"}, valid)
    with rasterio.open(tmp_path / "mask.tif") as src:
        out = src.read(1)
        assert src.transform == PROFILE["transform"]
        assert src.nodata == 255
    assert out[1, 2] == 1 and out[0, 0] == 0 and out[3, 4] == 255
