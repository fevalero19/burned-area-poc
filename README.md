# burnscan: burned-area detection from Sentinel-2

![CI](https://github.com/fevalero19/burned-area-poc/actions/workflows/ci.yml/badge.svg)

A proof of concept for mapping burned areas from a pre-fire / post-fire pair of Sentinel-2
images, built around one question: **how much better than a simple dNBR threshold can a learned
model do, and where does each approach fail?**

The focus is on the evaluation, not on a big model: whole-scene train/test splits to avoid
spatial leakage, a baseline to beat, and precision/recall reported **per region** instead of a
single headline number.

![Example scene](docs/example_cropland.png)

*Cropland test scene. Harvested fields (the square patches) lose vegetation like a burn does, so
both dNBR thresholds flag them as burned. The random forest uses the post-fire spectrum to tell
bare soil from char and avoids them. Grey = cloud, excluded from training and metrics.*

## Results (synthetic data)

`burnscan benchmark` — 10 scenes per region, 30% of scenes held out, seed 0:

| model | region | precision | recall | f1 | iou |
|---|---|---|---|---|---|
| dnbr_0.10 | cropland | 0.410 | 0.999 | 0.581 | 0.409 |
| dnbr_0.10 | forest | 0.424 | 1.000 | 0.595 | 0.424 |
| dnbr_0.10 | savanna | 0.422 | 0.955 | 0.585 | 0.414 |
| dnbr_tuned | cropland | 0.574 | 0.971 | 0.722 | 0.564 |
| dnbr_tuned | forest | 0.813 | 0.993 | 0.894 | 0.808 |
| dnbr_tuned | savanna | 0.879 | 0.735 | 0.801 | 0.667 |
| random_forest | cropland | 0.989 | 0.994 | 0.992 | 0.984 |
| random_forest | forest | 0.993 | 1.000 | 0.996 | 0.993 |
| random_forest | savanna | 0.943 | 0.840 | 0.888 | 0.799 |

**What the table says:**

- The fixed threshold (0.10, the USGS lower bound for low severity) catches almost every burned
  pixel but more than half of its detections are false positives.
- Tuning the threshold on training scenes fixes most false positives in forest and savanna, but
  **costs recall in savanna** (0.96 → 0.74): low-severity grass fires barely change NBR, and one
  global threshold can't serve every biome. In cropland it can't separate harvest from fire.
- The random forest removes the cropland confusion. **Savanna recall (0.84) is still the weak
  spot** for every model, so low-severity burns are where the next iteration should focus.

**Honest caveat:** these scenes are synthetic (see `synthetic.py`). They reproduce known failure
modes — harvest confusion, low-severity burns, clouds, natural brightness variation — but the
absolute numbers are optimistic and say nothing about real-world accuracy. The point of this
stage is a tested pipeline and an evaluation design that can be pointed at real data.

## How it works

```
src/burnscan/
├── scene.py       # Scene: pre/post stacks (B04, B08, B12), ground truth, valid-pixel mask
├── indices.py     # NDVI, NBR, dNBR
├── synthetic.py   # synthetic scenes with burns, harvests and clouds
├── io.py          # read Sentinel-2 GeoTIFFs (DN → reflectance, L2A offset), write masks
├── features.py    # per-pixel features for the ML model
├── models.py      # DNBRThreshold (fixed / tuned) and PixelRandomForest, one interface
├── split.py       # train/test split by whole scene, stratified by region
├── evaluate.py    # confusion counts, precision/recall/F1/IoU, per-region summary
├── benchmark.py   # split → fit → predict → evaluate for every model
├── viz.py         # comparison figure
└── cli.py         # burnscan benchmark | predict | figure
```

Design choices:

- **Split by scene, not by pixel.** Neighbouring pixels are nearly identical; a random pixel
  split would leak them into the test set and inflate every metric. `tests/test_split.py`
  checks that no scene ends up on both sides.
- **Metrics per region.** A model that is great in forest and poor in savanna has a fine
  average. Breaking results down shows where it fails.
- **Clouds are excluded, not counted as unburned.** Invalid pixels are masked out of training
  and evaluation.
- **One model interface.** Every model has `fit(scenes)` and `predict(pre, post)`, so adding a
  U-Net means writing one class; the benchmark doesn't change.

## Usage

```bash
pip install -e ".[dev]"

burnscan benchmark --out results          # synthetic benchmark → results/results.{md,csv}
burnscan figure --region cropland         # docs/example_cropland.png

# Real imagery: two GeoTIFFs on the same grid, bands B04, B08, B12 in that order
burnscan predict --pre pre.tif --post post.tif --out burned.tif --offset -1000
```

`--offset -1000` applies the L2A `BOA_ADD_OFFSET` for products from processing baseline 04.00
(2022) onwards. The output mask keeps the input CRS and transform: 1 = burned, 0 = not burned,
255 = no data.

## Development

```bash
pre-commit install   # ruff + mypy before every commit
pytest               # 36 tests, ~99% coverage
mypy src tests       # strict mode
```

CI runs lint and type checks, and tests on Python 3.11–3.13. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the PR and code-review process.

## Next steps

1. **Real data:** download Sentinel-2 L2A pairs for a few fires and evaluate against official
   perimeters (Copernicus EMS rapid mapping, FIRED), with the same per-region table.
2. **Cloud masking from the SCL band** instead of synthetic masks.
3. **U-Net** (PyTorch) as a fourth model in `models.py`, to use spatial context that per-pixel
   models ignore; compare against the random forest on the same split.
4. **Low-severity burns:** per-biome thresholds or relative dNBR (RdNBR) to recover savanna recall.

## License

MIT
