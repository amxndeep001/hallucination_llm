#!/usr/bin/env bash
# End-to-end resumable GPU pipeline for PRM800K extraction, packaging, and training/evaluation.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

N_TRAIN="${N_TRAIN:-200}"
N_TEST="${N_TEST:-100}"
DEVICE="${DEVICE:-cuda}"

export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1
mkdir -p results/packages results/logs

if [ ! -f data/processed/prm800k_train_pb.jsonl ] || [ ! -f data/processed/prm800k_test_pb.jsonl ]; then
    .venv/bin/python -u src/prm800k_extract.py prepare --n-train "$N_TRAIN" --n-test "$N_TEST" --seed 0
fi

for split in prm800k_train prm800k_test; do
    .venv/bin/python -u src/prm800k_extract.py forward --split "$split" --device "$DEVICE"
    .venv/bin/python -u src/prm800k_extract.py samples --split "$split"
    .venv/bin/python -u src/prm800k_extract.py derive --split "$split"
done

.venv/bin/python -u src/prm800k_extract.py package --out results/packages/prm800k_features.tar.gz
.venv/bin/python -u src/prm800k_train_eval.py
