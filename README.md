# burnscan: burned-area mapping from Sentinel-2, checked against a reference product

![CI](https://github.com/fevalero19/burned-area-poc/actions/workflows/ci.yml/badge.svg)

burnscan downloads a real pre-fire / post-fire pair of Sentinel-2 images from the Google Earth
Engine catalog, maps the burned area with three models, and measures each one against NASA's
MODIS burned-area product.

The question it answers: **how much better than a standard dNBR threshold can a learned model
do on a real fire, and where does each approach fail?**

## Case study: Valparaíso, Chile (February 2024)

Wildfires burned through the hills around Viña del Mar, Quilpué and Villa Alemana on
2–3 February 2024.

| | |
|---|---|
| Imagery | `COPERNICUS/S2_SR_HARMONIZED` (Earth Engine), bands B4, B8, B12 at 20 m |
| Pre-fire | Median of cloud-masked scenes, 2023-12-01 to 2024-02-01 |
| Post-fire | Median of cloud-masked scenes, 2024-02-05 to 2024-03-15 |
| Ground truth | `MODIS/061/MCD64A1` burned area for February 2024 (500 m) |
| Split | 125 × 125 px tiles (2.5 km); 70 % train, 30 % test, whole tiles only |
| Scoring | Per 20 m pixel, and per 500 m cell (the reference's own scale) |

### Results

<!-- Run scripts/run_valparaiso.sh, then paste results/valparaiso_500m/results.md and
     results/valparaiso_20m/results.md here. -->

![Valparaíso](docs/valparaiso.png)

## How it works

```
Earth Engine: Sentinel-2 SR ──► SCL cloud mask ──► median composite (pre, post)
Earth Engine: MODIS MCD64A1 ──► burned (any burn date) + mapped (land, valid data)
        │
        ▼  computed directly on one 20 m UTM grid (ee.data.computePixels)
        │
125 px tiles ──► train/test split by tile ──► fit 3 models ──► precision / recall / F1 / IoU
                                                              per pixel and per 500 m cell
```

| Model | What it is |
|---|---|
| `dnbr_0.10` | dNBR > 0.10, the USGS lower bound for low-severity burns. No training. |
| `dnbr_tuned` | dNBR threshold chosen to maximise F1 on the training tiles. |
| `random_forest` | Per-pixel random forest on pre/post bands, NBR, NDVI and their differences. |

### Design choices

- **Composites instead of single dates.** Every clear observation in each window is combined
  (median), so clouds on one date don't leave holes. Pixels with no clear observation at all
  are excluded from training and metrics, not counted as unburned.
- **One grid for everything.** Earth Engine computes imagery and reference directly on the same
  20 m UTM grid, so pre, post and ground truth line up pixel by pixel.
- **Reflectance.** The harmonized collection already removes the +1000 DN offset added from
  processing baseline 04.00 (2022), so reflectance = DN / 10 000.
- **Only mapped land is scored.** MODIS QA flags water and pixels without valid data; those are
  excluded so the sea and data gaps don't count as correct "unburned" answers.
- **Scoring at two scales.** MODIS labels are 500 m blocks on a 20 m grid. Per-pixel scores
  punish every unburned street or patch inside a burned block, so results are also reported on
  500 m cells (`--eval-block 25`), where a cell is burned if most of its pixels are.
- **Split by tile, not by pixel.** Random pixels would put near-identical neighbours in both
  train and test. Tiles are better, but adjacent tiles still share a border, so the random
  forest's numbers are somewhat optimistic. Testing on a *different fire* is the next step.

### Caveats

- **The reference is coarse and imperfect.** MODIS misses small and low-severity burns, so
  some "false positives" at 20 m may be real burns MODIS didn't see. The random forest also
  learns from these coarse labels (label noise), which caps how sharp its maps can get.
- **One fire, one region.** The results describe this fire, not burned-area mapping in general.
- **Independent, finer references exist.** Copernicus EMS mapped this fire (activation EMSR715)
  from very-high-resolution imagery. `burnscan fetch` (Earth Search + any perimeter file)
  supports it once the polygons are downloaded.

## Usage

```bash
pip install -e ".[dev]"
earthengine authenticate                        # one time, opens a browser
GEE_PROJECT=my-project-id scripts/run_valparaiso.sh
```

`my-project-id` is a Google Cloud project registered for Earth Engine (free for
non-commercial use). Or step by step, for any fire:

```bash
burnscan fetch-gee --bbox W S E N --pre 2023-12-01/2024-02-01 --post 2024-02-05/2024-03-15 \
  --truth-dates 2024-02-01/2024-03-01 --project my-project-id --out data/myfire
burnscan benchmark-real --data data/myfire --tile 125 --eval-block 25 --out results/myfire

# With your own reference polygons instead (imagery from AWS Earth Search, no login)
burnscan fetch --truth perimeter.shp --aoi aoi.shp \
  --pre 2023-12-01/2024-02-01 --post 2024-02-05/2024-03-15 --out data/myfire

# Map burned area from any two GeoTIFFs (B04, B08, B12) on the same grid
burnscan predict --pre pre.tif --post post.tif --out burned.tif
```

## Synthetic data (tests only)

The test suite and CI run offline, so they use synthetic scenes (`synthetic.py`) in place of
downloads, with Earth Engine mocked. These exercise the whole real-data path: cloud masking,
reflectance scaling, grid alignment, reference decoding, tiling and scoring. They include
known failure modes (harvested fields, low-severity burns, clouds), see
[results/synthetic](results/synthetic/results.md). Synthetic results are not a claim about
real-world accuracy.

## Code layout

```
src/burnscan/
├── gee.py           # Earth Engine: S2 composites + MODIS burned area on one grid
├── stac.py          # AWS Earth Search alternative: search, windowed reads, SCL mask
├── groundtruth.py   # rasterize reference polygons, bbox around them
├── real.py          # save/load a fire folder, cut a scene into tiles
├── scene.py         # Scene: pre/post stacks (B04, B08, B12), ground truth, valid mask
├── indices.py       # NDVI, NBR, dNBR
├── features.py      # per-pixel features for the random forest
├── models.py        # DNBRThreshold (fixed / tuned), PixelRandomForest: one interface
├── split.py         # train/test split by whole scene or tile
├── evaluate.py      # confusion counts, precision/recall/F1/IoU per region
├── benchmark.py     # split → fit → predict → evaluate for every model
├── synthetic.py     # synthetic scenes for tests
├── io.py, viz.py    # GeoTIFF I/O, figures
└── cli.py           # burnscan fetch-gee | fetch | benchmark-real | predict | benchmark | figure
```

## Development

```bash
pre-commit install   # ruff + mypy before every commit
pytest               # 63 tests, ~98% coverage, no network or Earth Engine account needed
mypy src tests       # strict mode
```

CI runs lint and type checks, and tests on Python 3.11–3.13. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the PR and code-review process.

## Next steps

1. **More fires, more regions.** Add fires from other biomes (e.g. Argentine grasslands,
   Amazon edge) and report metrics per fire. Train on some fires, test on others.
2. **Finer ground truth:** Copernicus EMS or national perimeters where available.
3. **U-Net** (PyTorch) as a fourth model in `models.py`, using spatial context that per-pixel
   models ignore, compared on the same split.
4. **Low-severity burns:** relative dNBR (RdNBR) or per-biome thresholds.
5. **Other sensors:** Landsat 8/9 for longer records; VIIRS/MODIS hotspots as weak labels.

## License

MIT
