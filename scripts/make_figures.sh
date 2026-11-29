#!/usr/bin/env bash
# Redraw the two README figures from data/valparaiso, without rerunning any benchmark.
# The U-Net figure trains one network (seed 0), so it shows a fresh training of the same
# architecture rather than the exact runs behind the results tables.
set -euo pipefail

burnscan figure-real --data data/valparaiso --region valparaiso \
  --models dnbr_0.10 dnbr_tuned random_forest \
  --out docs/valparaiso.png \
  --caption "Valparaíso fire, February 2024, 20 m pixels. Row 1: Sentinel-2 false colour \
(SWIR-2/NIR/red) before and after the fire; burned land turns dark brown. Row 2: dNBR (drop in \
the Normalized Burn Ratio; red = large drop, likely burned) and the reference, MODIS MCD64A1 \
burned area at 500 m. Rows 3-4: burned-area maps (dark red = burned) from the fixed dNBR \
threshold (0.10), the threshold tuned on the training tiles, and the random forest. \
Grey: sea or no data."

burnscan figure-real --data data/valparaiso --region valparaiso \
  --models dnbr_0.10 random_forest unet_d2_f16_bands \
  --out docs/valparaiso_nn.png \
  --caption "Same fire with the best U-Net (unet_d2_f16_bands). Rows 1-2 as in the previous \
figure. Rows 3-4: maps from the fixed dNBR threshold, the random forest and the U-Net. The \
threshold and random forest keep the texture of the burn, including unburned patches inside the \
scar; the U-Net fills those patches and smooths the edges into the blocky outline of the 500 m \
MODIS labels. All three map a long scar in the east that MODIS does not include. \
Grey: sea or no data."
