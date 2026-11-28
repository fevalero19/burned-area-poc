"""Synthetic Sentinel-2-like scenes for tests and the offline benchmark.

The spectra are rough surface-reflectance values for each land cover. The scenes include
the things that make burned-area mapping hard on real data:

* low-severity burns, which change NBR only a little (hurts recall);
* harvested fields, which also lose vegetation and raise dNBR (hurts precision);
* clouds in the post-fire image, which are masked out as invalid pixels.

Synthetic results show the pipeline works. They are not a claim about real-world accuracy.
"""

from __future__ import annotations

import numpy as np

from burnscan.scene import BANDS, Scene

#: Reflectance in (red B04, NIR B08, SWIR-2 B12).
SPECTRA: dict[str, tuple[float, float, float]] = {
    "forest": (0.03, 0.32, 0.09),
    "grassland": (0.06, 0.25, 0.15),
    "cropland": (0.05, 0.35, 0.12),
    "bare": (0.16, 0.22, 0.28),
    "water": (0.02, 0.01, 0.005),
    "burned": (0.07, 0.11, 0.22),
    "cloud": (0.45, 0.48, 0.35),
}
VEGETATION = ("forest", "grassland", "cropland")

#: Land-cover mix of each region.
REGIONS: dict[str, dict[str, float]] = {
    "forest": {"forest": 0.80, "grassland": 0.15, "water": 0.05},
    "savanna": {"grassland": 0.70, "bare": 0.20, "forest": 0.10},
    "cropland": {"cropland": 0.70, "grassland": 0.20, "bare": 0.10},
}

#: Severity range of burns per region (1.0 = fully burned spectrum).
SEVERITY: dict[str, tuple[float, float]] = {
    "forest": (0.6, 1.0),
    "savanna": (0.2, 0.8),
    "cropland": (0.4, 1.0),
}


def _patches(rng: np.random.Generator, size: int, block: int) -> np.ndarray:
    """Smooth random field in [0, 1): random values on a coarse grid, upsampled by blocks."""
    coarse = rng.random((size // block + 1, size // block + 1))
    return np.kron(coarse, np.ones((block, block)))[:size, :size]


def _blobs(rng: np.random.Generator, size: int, n: int, radius: tuple[int, int]) -> np.ndarray:
    """Union of ``n`` irregular elliptical blobs."""
    yy, xx = np.mgrid[0:size, 0:size]
    mask = np.zeros((size, size), dtype=bool)
    roughness = _patches(rng, size, 4)
    for _ in range(n):
        cy, cx = rng.integers(0, size, 2)
        ry, rx = rng.integers(radius[0], radius[1] + 1, 2)
        dist = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
        mask |= dist < 0.7 + 0.6 * roughness  # ragged edge
    return mask


def make_scene(
    region: str,
    seed: int,
    size: int = 128,
    noise: float = 0.015,
    harvest_frac: float = 0.25,
    cloud_blobs: int = 1,
) -> Scene:
    """Generate one pre/post scene for ``region``. Same arguments give the same scene."""
    if region not in REGIONS:
        raise ValueError(f"unknown region {region!r}; choose from {sorted(REGIONS)}")
    rng = np.random.default_rng(seed)

    # Land cover: assign classes to patches according to the region mix.
    covers = list(REGIONS[region])
    cum = np.cumsum([REGIONS[region][c] for c in covers])
    field = _patches(rng, size, 16)
    cover_idx = np.searchsorted(cum / cum[-1], field, side="right")
    cover_idx = np.minimum(cover_idx, len(covers) - 1)

    spectra = np.array([SPECTRA[c] for c in covers], dtype=np.float32)  # (classes, bands)
    pre = spectra[cover_idx].transpose(2, 0, 1).copy()  # (bands, H, W)
    # Natural variability: brightness differs between patches of the same land cover.
    pre *= (0.8 + 0.4 * _patches(rng, size, 8)).astype(np.float32)
    post = pre.copy()
    # Seasonal change between dates: vegetation NIR shifts a little everywhere.
    post[1] *= np.float32(rng.uniform(0.85, 1.05))

    is_veg = np.isin(cover_idx, [i for i, c in enumerate(covers) if c in VEGETATION])

    # Fire: burn scars only affect vegetation, with a per-scar severity.
    burned = np.zeros((size, size), dtype=bool)
    burned_spec = np.array(SPECTRA["burned"], dtype=np.float32)[:, None]
    lo, hi = SEVERITY[region]
    for _ in range(int(rng.integers(1, 4))):
        scar = _blobs(rng, size, 1, (size // 10, size // 4)) & is_veg & ~burned
        sev = np.float32(rng.uniform(lo, hi))
        post[:, scar] = (1 - sev) * post[:, scar] + sev * burned_spec
        burned |= scar

    # Confounder: harvested cropland turns bare without any fire.
    if "cropland" in covers and harvest_frac > 0:
        crop = cover_idx == covers.index("cropland")
        harvested = crop & ~burned & (_patches(rng, size, 16) < harvest_frac)
        post[:, harvested] = np.array(SPECTRA["bare"], dtype=np.float32)[:, None]

    # Clouds in the post-fire image make pixels unusable.
    cloud = (
        _blobs(rng, size, cloud_blobs, (size // 12, size // 6))
        if cloud_blobs
        else np.zeros_like(burned)
    )
    post[:, cloud] = np.array(SPECTRA["cloud"], dtype=np.float32)[:, None]

    pre += rng.normal(0, noise, pre.shape).astype(np.float32)
    post += rng.normal(0, noise, post.shape).astype(np.float32)

    return Scene(
        scene_id=f"{region}-{seed}",
        region=region,
        pre=np.clip(pre, 0, 1).astype(np.float32),
        post=np.clip(post, 0, 1).astype(np.float32),
        burned=burned,
        valid=~cloud,
    )


def make_dataset(scenes_per_region: int, size: int = 128, seed: int = 0) -> list[Scene]:
    """Generate ``scenes_per_region`` scenes for every region in :data:`REGIONS`."""
    scenes = []
    for r_idx, region in enumerate(sorted(REGIONS)):
        for i in range(scenes_per_region):
            scenes.append(make_scene(region, seed=seed * 10_000 + r_idx * 1_000 + i, size=size))
    return scenes


__all__ = ["BANDS", "REGIONS", "SPECTRA", "make_dataset", "make_scene"]
