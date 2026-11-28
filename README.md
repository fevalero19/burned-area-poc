# burnscan: burned-area mapping from Sentinel-2, checked against official perimeters

![CI](https://github.com/fevalero19/burned-area-poc/actions/workflows/ci.yml/badge.svg)

burnscan downloads a real pre-fire / post-fire pair of Sentinel-2 L2A images, maps the burned
area with three models, and measures each one against an official burned-area perimeter from
Copernicus Emergency Management Service (EMS).

The question it answers: **how much better than a standard dNBR threshold can a learned model
do on a real fire, and where does each approach fail?**

## Case study: Valparaíso, Chile (February 2024)

Wildfires burned through the hills around Viña del Mar and Quilpué on 2–3 February 2024.
Copernicus EMS mapped the burned area under activation
[EMSR715](https://mapping.emergency.copernicus.eu/activations/EMSR715).

| | |
|---|---|
| Imagery | Sentinel-2 L2A from [Earth Search](https://earth-search.aws.element84.com/v1) (AWS Open Data), bands B04, B08, B12 at 20 m |
| Pre-fire window | 2023-12-01 to 2024-02-01, least cloudy scene covering the area |
| Post-fire window | 2024-02-05 to 2024-03-15, least cloudy scene covering the area |
| Ground truth | Copernicus EMS EMSR715 burned-area polygons, evaluated only inside the EMS area of interest |
| Split | 128 × 128 px tiles (2.56 km); 70 % train, 30 % test, whole tiles only |

### Results

<!-- Run scripts/run_valparaiso.sh, then paste results/valparaiso/results.md here. -->

![Valparaíso](docs/valparaiso.png)

## How it works

```
Earth Search STAC ──► least-cloudy pre & post scenes covering the fire
        │
        ▼
read only the fire's window from the COGs ──► common 20 m grid ──► SCL cloud mask
        │
        ▼
EMS polygons ──► rasterized ground truth (+ area of interest)
        │
        ▼
128 px tiles ──► train/test split by tile ──► fit 3 models ──► precision / recall / F1 / IoU
```

| Model | What it is |
|---|---|
| `dnbr_0.10` | dNBR > 0.10, the USGS lower bound for low-severity burns. No training. |
| `dnbr_tuned` | dNBR threshold chosen to maximise F1 on the training tiles. |
| `random_forest` | Per-pixel random forest on pre/post bands, NBR, NDVI and their differences. |

### Design choices

- **Only the fire's pixels are downloaded.** The images are Cloud Optimized GeoTIFFs, so
  rasterio reads just the blocks inside the area of interest over HTTP.
- **One grid for everything.** Red and NIR (10 m) are averaged onto the 20 m grid of SWIR-2,
  so pre, post and ground truth line up pixel by pixel.
- **Clouds are excluded, not counted as unburned.** Pixels flagged by the Scene Classification
  layer (cloud, shadow, cirrus, saturated, no data) in either image are left out of training and
  metrics.
- **Reflectance offset.** Products from processing baseline 04.00 (2022) onwards add a +1000 DN
  offset; it is removed before computing indices. `meta.json` records what was applied.
- **Only mapped areas are scored.** Pixels outside the EMS area of interest are excluded, so a
  burn EMS didn't map isn't counted as a false positive.
- **Split by tile, not by pixel.** Random pixels would put near-identical neighbours in both
  train and test. Tiles are better, but adjacent tiles still share a border, so the random
  forest's numbers are somewhat optimistic. Testing on a *different fire* is the next step.

### Caveats

- **One fire, one region.** The results describe this fire, not burned-area mapping in general.
- **Ground truth independence.** EMS made some EMSR715 maps from Sentinel-2 itself. If the
  polygons come from a Sentinel-2-based product, agreement with a Sentinel-2 model is partly
  built in. Products from very-high-resolution imagery (e.g. WorldView-2, SPOT) are the more
  independent reference.

## Usage

```bash
pip install -e ".[dev]"

# 1. Download the EMSR715 vector package from the EMS activation page, unzip into data/ems/
# 2. Fetch the imagery and run the benchmark
TRUTH=data/ems/<burned-area>.shp AOI=data/ems/<area-of-interest>.shp scripts/run_valparaiso.sh
```

Or step by step, for any fire with a reference perimeter:

```bash
burnscan fetch --truth perimeter.shp --aoi aoi.shp \
  --pre 2023-12-01/2024-02-01 --post 2024-02-05/2024-03-15 --out data/myfire
burnscan benchmark-real --data data/myfire --out results/myfire --figure docs/myfire.png

# Map burned area from any two GeoTIFFs (B04, B08, B12) on the same grid
burnscan predict --pre pre.tif --post post.tif --out burned.tif
```

## Synthetic data (tests only)

The test suite and CI run offline, so they use synthetic scenes (`synthetic.py`) written as
fake Sentinel-2 files in UTM coordinates. These exercise the whole real-data path: STAC search,
reflectance correction, reprojection, cloud masking and rasterizing the perimeter. They include
known failure modes (harvested fields, low-severity burns, clouds), see
[results/synthetic](results/synthetic/results.md). Synthetic results are not a claim about
real-world accuracy.

## Code layout

```
src/burnscan/
├── stac.py          # search Earth Search, read a window onto a common grid, SCL mask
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
└── cli.py           # burnscan fetch | benchmark-real | predict | benchmark | figure
```

## Development

```bash
pre-commit install   # ruff + mypy before every commit
pytest               # 51 tests, ~99% coverage, no network needed
mypy src tests       # strict mode
```

CI runs lint and type checks, and tests on Python 3.11–3.13. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the PR and code-review process.

## Next steps

1. **More fires, more regions.** Add fires from other biomes (e.g. Argentine grasslands,
   Amazon edge) and report metrics per fire. Train on some fires, test on others.
2. **U-Net** (PyTorch) as a fourth model in `models.py`, using spatial context that per-pixel
   models ignore, compared on the same split.
3. **Low-severity burns:** relative dNBR (RdNBR) or per-biome thresholds.
4. **Other sensors:** Landsat 8/9 for longer records; VIIRS/MODIS hotspots as weak labels.

## License

MIT
