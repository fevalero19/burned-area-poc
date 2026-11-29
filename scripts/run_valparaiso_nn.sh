#!/usr/bin/env bash
# Compare U-Net architectures on the Valparaíso fire, next to the baselines.
# Uses only the local files written by run_valparaiso.sh: no Earth Engine calls.
#
#   pip install -e ".[dev]"     # includes PyTorch
#   scripts/run_valparaiso_nn.sh
#
# Same tiles and split (--split-seed 0) as benchmark-real. Every U-Net is trained with 3 seeds;
# bootstrap.md adds 95 % intervals from resampling the test tiles.
# Uses an NVIDIA GPU or Apple Silicon GPU automatically when available, otherwise the CPU.
set -euo pipefail

# Scored on 500 m cells (the MODIS reference's scale), with the comparison figure.
burnscan compare-nn --data data/valparaiso --region valparaiso \
  --tile 125 --eval-block 25 --seeds 0 1 2 \
  --out results/valparaiso_nn_500m --figure docs/valparaiso_nn.png

# Optional, retrains everything: scored on 20 m pixels instead.
# burnscan compare-nn --data data/valparaiso --region valparaiso \
#   --tile 125 --seeds 0 1 2 --out results/valparaiso_nn_20m
