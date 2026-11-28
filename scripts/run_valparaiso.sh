#!/usr/bin/env bash
# Valparaíso, Chile wildfire, 2-3 February 2024 (Copernicus EMS activation EMSR715).
#
# Before running: download the EMSR715 vector package for the Viña del Mar / Quilpué area from
# https://mapping.emergency.copernicus.eu/activations/EMSR715 and unzip it into data/ems/.
# Then set the two paths below to the burned-area layer and the area-of-interest layer.
set -euo pipefail

TRUTH="${TRUTH:-data/ems/observedEventA.shp}"   # burned-area polygons
AOI="${AOI:-data/ems/areaOfInterestA.shp}"      # area the map covers

burnscan fetch \
  --truth "$TRUTH" \
  --aoi "$AOI" \
  --pre 2023-12-01/2024-02-01 \
  --post 2024-02-05/2024-03-15 \
  --out data/valparaiso

burnscan benchmark-real \
  --data data/valparaiso \
  --region valparaiso \
  --tile 128 \
  --out results/valparaiso \
  --figure docs/valparaiso.png
