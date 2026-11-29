# burnscan: burned-area mapping from Sentinel-2, checked against a reference product

![CI](https://github.com/fevalero19/burned-area-poc/actions/workflows/ci.yml/badge.svg)

burnscan downloads a real pre-fire / post-fire pair of Sentinel-2 images from the Google Earth
Engine catalog, maps the burned area with spectral thresholds, a random forest and four U-Net
architectures, and measures each one against NASA's MODIS burned-area product.

The question it answers: **how much better than a standard dNBR threshold can a learned model
do on a real fire, and where does each approach fail?**

**Findings in short** (Valparaíso, Chile, February 2024):

- **No model is reliably better on F1.** Threshold, random forest and four U-Nets all land
  between 0.80 and 0.86, and a paired bootstrap over the test tiles can't separate them.
- **What differs is the kind of error.** The random forest is precise (0.96) but misses burns
  (recall 0.72); the best U-Net finds almost every burned cell (recall 0.96 [0.90–0.99]).
  That recall gap holds up in the bootstrap.
- **Part of the U-Net's gain is copying the reference.** It fills gaps inside the scar and
  smooths its edges into the 500 m blocks of the MODIS labels. With a coarse reference, the
  metric rewards imitation.
- **The bottleneck is the evaluation, not the model.** One fire, 37 test tiles and a 500 m
  reference limit what can be concluded. Finer, independent ground truth and more fires come
  before bigger networks.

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

Pre and post composites each combine 4 Sentinel-2 scenes (100 % clear pixels). MODIS marks
11.1 % of mapped land as burned. 121 tiles: 84 train, 37 test.

**Scored on 500 m cells** (the reference's own scale, 922 test cells):

| model | precision | recall | F1 | IoU |
|---|---|---|---|---|
| dnbr_0.10 | 0.772 | **0.882** | 0.824 | 0.700 |
| dnbr_tuned | 0.918 | 0.709 | 0.800 | 0.667 |
| random_forest | **0.958** | 0.724 | **0.825** | **0.702** |

**Scored on 20 m pixels** (576,017 test pixels):

| model | precision | recall | F1 | IoU |
|---|---|---|---|---|
| dnbr_0.10 | 0.551 | **0.806** | 0.655 | 0.487 |
| dnbr_tuned | 0.787 | 0.680 | 0.730 | 0.574 |
| random_forest | **0.866** | 0.680 | **0.762** | **0.616** |

**What this says:**

- **At the reference's scale, the learned model doesn't beat the baseline on F1** (0.825 vs
  0.824). It shifts the trade-off instead: precision 0.77 → 0.96, recall 0.88 → 0.72.
- **Training on MODIS labels makes models conservative.** MODIS tends to miss low-severity and
  small burns; both the tuned threshold and the random forest learn that, and lose recall.
  The fixed threshold, which never saw the labels, keeps the highest recall.
- **Which model is "best" depends on the use.** For alerts where a missed fire is the costly
  error, the fixed threshold is the better pick here; for a clean burned-area map with few
  false alarms, the random forest is.
- **At 20 m the random forest gains more** (F1 0.76 vs 0.73), but part of every model's 20 m
  error is the reference itself: 500 m blocks can't follow the edge of a burn.
- **The test set is small** (37 tiles). The bootstrap below puts F1 intervals at about ±0.1, so
  the differences between these three models are within the noise.

![Valparaíso](docs/valparaiso.png)

### Neural networks: does spatial context help?

The per-pixel models above judge each pixel alone. A U-Net sees the neighbourhood: a scar's
shape, edges and surroundings. Four architectures are trained on the **same train/test tiles**
as the baselines, each changing one thing from a reference:

| Variant | Depth | Filters | Inputs | Question it tests |
|---|---|---|---|---|
| `unet_d3_f16_bands` | 3 | 16 | pre + post bands (6) | reference |
| `unet_d2_f16_bands` | 2 | 16 | bands | does a smaller receptive field hurt? |
| `unet_d3_f32_bands` | 3 | 32 | bands | does 4x the parameters help with ~70 training tiles? |
| `unet_d3_f16_idx` | 3 | 16 | bands + NBR/NDVI/dNBR (12) | do hand-made indices still help a CNN? |

Training: masked loss (clouds and unmapped pixels ignored), class-weighted for the ~11 %
burned share, flips and 90° rotations, early stopping on validation tiles taken from the
training tiles, decision threshold chosen on those validation tiles. Every variant is trained
with 3 seeds and reported as mean ± standard deviation, so differences smaller than the spread
across seeds aren't read as real. On top of that, a paired bootstrap over the test tiles gives
95 % intervals for every metric and for each model's F1 difference from the random forest
(`bootstrap.md`), covering the uncertainty that comes from having only ~37 test tiles.

**Results, scored on 500 m cells** (922 test cells; U-Nets: mean ± std over 3 seeds;
`fit_s` = training seconds on an Apple Silicon GPU):

| model | params | fit_s | precision | recall | F1 | IoU |
|---|---|---|---|---|---|---|
| dnbr_0.10 | – | 0.0 | 0.772 | 0.882 | 0.824 | 0.700 |
| dnbr_tuned | – | 0.2 | 0.918 | 0.709 | 0.800 | 0.667 |
| random_forest | – | 12.9 | **0.958** | 0.724 | 0.825 | 0.702 |
| **unet_d2_f16_bands** | 117,793 | 11.3 | 0.779 ± 0.005 | **0.963 ± 0.012** | **0.861 ± 0.008** | **0.757 ± 0.012** |
| unet_d3_f16_bands | 483,169 | 7.2 | 0.728 ± 0.022 | 0.919 ± 0.032 | 0.812 ± 0.022 | 0.684 ± 0.031 |
| unet_d3_f16_idx | 484,033 | 7.8 | 0.779 ± 0.038 | 0.916 ± 0.057 | 0.841 ± 0.023 | 0.726 ± 0.035 |
| unet_d3_f32_bands | 1,927,873 | 13.4 | 0.770 ± 0.010 | 0.950 ± 0.020 | 0.851 ± 0.003 | 0.740 ± 0.005 |

**Bootstrap over the 37 test tiles** (2,000 resamples; [95 % interval]; ΔF1 is paired: every
model scored on the same resamples as the random forest):

| model | recall | F1 | ΔF1 vs random_forest | P(better) |
|---|---|---|---|---|
| dnbr_0.10 | 0.882 [0.766, 0.951] | 0.824 [0.622, 0.909] | −0.002 [−0.129, +0.075] | 0.51 |
| dnbr_tuned | 0.709 [0.535, 0.854] | 0.800 [0.641, 0.890] | −0.025 [−0.099, +0.031] | 0.19 |
| random_forest | 0.724 [0.521, 0.854] | 0.825 [0.667, 0.909] | – | – |
| **unet_d2_f16_bands** | **0.963 [0.901, 0.991]** | 0.861 [0.672, 0.955] | +0.036 [−0.110, +0.145] | 0.73 |
| unet_d3_f16_bands | 0.919 [0.822, 0.970] | 0.812 [0.608, 0.914] | −0.013 [−0.151, +0.078] | 0.44 |
| unet_d3_f16_idx | 0.916 [0.824, 0.974] | 0.841 [0.665, 0.931] | +0.016 [−0.109, +0.105] | 0.65 |
| unet_d3_f32_bands | 0.950 [0.888, 0.986] | 0.851 [0.668, 0.946] | +0.026 [−0.112, +0.126] | 0.69 |

![U-Net comparison](docs/valparaiso_nn.png)

**What this says:**

- **No U-Net is reliably better than the random forest on F1.** The best one gains +0.036, but
  the interval runs from −0.11 to +0.15 and it wins in only 73 % of resamples. The spread over
  seeds (±0.008) only shows that it trains consistently; the test set is the bigger source of
  uncertainty, by about ten times.
- **The recall gain is real.** Every U-Net finds more burned cells than the random forest, and
  for the best ones the intervals don't overlap (0.96 [0.90–0.99] vs 0.72 [0.52–0.85]). The
  models trade precision for recall rather than being better overall.
- **But part of that recall is the U-Net copying the reference.** In the figure, the U-Net
  fills the unburned patches inside the scar and smooths its edges into the blocky outline of
  the 500 m MODIS labels; the threshold and random forest keep the real texture. Scored against
  MODIS, imitating MODIS pays off. Telling a better burn map from a better copy needs an
  independent, finer reference.
- **The reference misses burns too.** All models map a long scar in the east that MODIS doesn't
  have, most likely a burn MODIS missed; there it counts as a false positive for every model.
- **Architecture: smaller and wider beat the reference, but within the noise.** The shallow
  U-Net (118k parameters) and the wide one (1.9M) are the most stable across seeds; the
  reference and the spectral-index variant are the least stable. With ~70 training tiles, none of these
  differences is significant in the bootstrap, so no architecture choice is justified yet.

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
| `unet_*` | Convolutional U-Net (PyTorch); see *Neural networks* above for the variants. |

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
  some "false positives" may be real burns MODIS didn't see (see the eastern scar). Every
  trained model learns from these coarse labels (label noise), and a U-Net can learn their
  shape, which a score against the same reference rewards.
- **One fire, one region.** The results describe this fire, not burned-area mapping in general.
- **Independent, finer references exist.** Copernicus EMS mapped this fire (activation EMSR715)
  from very-high-resolution imagery. `burnscan fetch` (Earth Search + any perimeter file)
  supports it once the polygons are downloaded.

## Usage

```bash
pip install -e ".[dev]"
earthengine authenticate                        # one time, opens a browser
GEE_PROJECT=my-project-id scripts/run_valparaiso.sh   # fetch once + baselines
scripts/run_valparaiso_nn.sh                           # U-Nets + bootstrap, local files only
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
├── nn.py            # U-Net (PyTorch), training loop, architecture variants
├── split.py         # train/test split by whole scene or tile
├── evaluate.py      # confusion counts, precision/recall/F1/IoU per region
├── benchmark.py     # split → fit → predict → evaluate for every model
├── bootstrap.py     # paired bootstrap over test tiles: intervals and ΔF1 vs a baseline
├── synthetic.py     # synthetic scenes for tests
├── io.py, viz.py    # GeoTIFF I/O, figures
└── cli.py           # fetch-gee | fetch | benchmark-real | compare-nn | bootstrap | predict | …
```

## Development

```bash
pre-commit install   # ruff + mypy before every commit
pytest               # 86 tests, ~98% coverage, no network or Earth Engine account needed
mypy src tests       # strict mode
```

CI runs lint and type checks, and tests on Python 3.11–3.13. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the PR and code-review process.

## Next steps

1. **Finer, independent ground truth** for this fire: Copernicus EMS EMSR715 polygons mapped from
   very-high-resolution imagery (`burnscan fetch --truth ...`). This is what can tell whether the
   U-Net maps burns better or just copies MODIS better.
2. **More fires, more biomes** (e.g. Argentine grasslands, Amazon edge): more test tiles for
   narrower intervals, and models trained on some fires and tested on others.
3. **Low-severity burns:** relative dNBR (RdNBR) or per-biome thresholds.
4. **Other sensors:** Landsat 8/9 for longer records; VIIRS/MODIS hotspots as weak labels.

## License

MIT
