#!/usr/bin/env bash
# Download and organize external datasets (PRM800K via Kaggle, Math-Shepherd via Hugging Face).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export HF_HUB_DISABLE_XET=1

# 1. PRM800K (Kaggle: mseaman/prm800k -> data/external/prm800k/data/phase2_{train,test}.jsonl)
if [ ! -f data/external/prm800k/data/phase2_train.jsonl ]; then
    echo "Downloading PRM800K from Kaggle (mseaman/prm800k)..."
    mkdir -p data/external/prm800k
    .venv/bin/kaggle datasets download -d mseaman/prm800k -p data/external/prm800k --unzip
    if [ -d data/external/prm800k/prm800k ]; then
        rm -f data/external/prm800k/data
        mv data/external/prm800k/prm800k/* data/external/prm800k/
        rmdir data/external/prm800k/prm800k
    fi
fi

# 2. Math-Shepherd (Hugging Face: peiyi9979/Math-Shepherd -> data/external/math-shepherd/math-shepherd.jsonl)
if [ ! -f data/external/math-shepherd/math-shepherd.jsonl ]; then
    echo "Downloading Math-Shepherd from Hugging Face (peiyi9979/Math-Shepherd)..."
    mkdir -p data/external/math-shepherd
    .venv/bin/python -c '
from huggingface_hub import snapshot_download
snapshot_download(repo_id="peiyi9979/Math-Shepherd", repo_type="dataset", local_dir="data/external/math-shepherd")
'
    rm -rf data/external/math-shepherd/.cache
fi

echo "Verified external datasets:"
wc -l data/external/prm800k/data/phase2_train.jsonl \
      data/external/prm800k/data/phase2_test.jsonl \
      data/external/math-shepherd/math-shepherd.jsonl
