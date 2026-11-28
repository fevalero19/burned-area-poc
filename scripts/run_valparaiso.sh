#!/usr/bin/env bash
# Valparaíso, Chile wildfire, 2-3 February 2024.
# Imagery and reference both come from the Google Earth Engine catalog.
#
# One-time setup:
#   pip install -e ".[dev]"
#   earthengine authenticate
# Then run with your Earth Engine-enabled Google Cloud project:
#   GEE_PROJECT=my-project-id scripts/run_valparaiso.sh
set -euo pipefail

PROJECT="${GEE_PROJECT:?set GEE_PROJECT to your Google Cloud project id}"

# Viña del Mar, Quilpué, Villa Alemana and the Lago Peñuelas reserve (W S E N).
BBOX="-71.62 -33.20 -71.28 -32.95"

# shellcheck disable=SC2086
burnscan fetch-gee \
  --bbox $BBOX \
  --pre 2023-12-01/2024-02-01 \
  --post 2024-02-05/2024-03-15 \
  --truth-dates 2024-02-01/2024-03-01 \
  --project "$PROJECT" \
  --out data/valparaiso

# Scored on 20 m pixels: strict, penalises detail the 500 m reference can't see.
burnscan benchmark-real --data data/valparaiso --region valparaiso \
  --tile 125 --out results/valparaiso_20m --figure docs/valparaiso.png

# Scored on 500 m cells (25 x 25 px), the scale of the MODIS reference.
burnscan benchmark-real --data data/valparaiso --region valparaiso \
  --tile 125 --eval-block 25 --out results/valparaiso_500m
