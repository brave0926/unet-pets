#!/usr/bin/env bash
# Stage 4: U-Net with vs. without skip connections on Oxford-IIIT Pet (same budget).
# Same data, size, epochs, batch, optimizer, seed and parameter count; only the skips differ.
#
# Usage:
#   ./run_all.sh                          # full run (EPOCHS=50), results in runs/
#   EPOCHS=1 OUT=runs_test ./run_all.sh   # quick check
set -e
export PYTHONUNBUFFERED=1                 # print progress immediately, also through tee

EPOCHS="${EPOCHS:-50}"
OUT="${OUT:-runs}"
WORKERS="${WORKERS:-8}"
echo "EPOCHS=$EPOCHS OUT=$OUT WORKERS=$WORKERS"

python train.py --model unet        --epochs "$EPOCHS" --workers "$WORKERS" --out "$OUT"
python train.py --model unet_noskip --epochs "$EPOCHS" --workers "$WORKERS" --out "$OUT"
python plot.py --runs "$OUT"
