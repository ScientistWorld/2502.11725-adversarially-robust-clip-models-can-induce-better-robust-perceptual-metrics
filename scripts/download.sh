#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE submitting compute jobs.
# Idempotent: files already present are skipped.
#
# Estimated download size:
#   NIGHTS val + test splits (evaluation):   ~9 GB  (3544 triplets)
#   NIGHTS train split (for fine-tuning):    ~43 GB (13900 triplets)
#   three ConvNeXt-B OpenCLIP checkpoints:   ~4 GB
# Set NIGHTS_SPLITS=val,test to skip the train split.
#
# NIGHTS images are fetched from the public archive
# https://data.csail.mit.edu/nights/nights.zip with HTTP range reads
# (data/fetch_nights.py), falling back to the full zip if ranges fail.
# data/downloads/nights/data.csv is written WITHOUT the rows of the `test`
# split: the test split is the gym's hidden test, whose labels live in
# eval/test/ only. Its images are fetched because the hidden test reads them.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads/models

download_hf_snapshot() {
  repo_id="$1"
  cache_name="models--${repo_id//\//--}"
  if [ -d "data/downloads/models/${cache_name}/snapshots" ] && \
     ls data/downloads/models/${cache_name}/snapshots/*/open_clip_config.json >/dev/null 2>&1; then
    return
  fi
  if command -v hf >/dev/null 2>&1; then
    hf download "${repo_id}" --cache-dir data/downloads/models
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "${repo_id}" --cache-dir data/downloads/models
  else
    python3 - "${repo_id}" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(repo_id=sys.argv[1], cache_dir="data/downloads/models")
PY
  fi
}

# Paper's reproduced method (R-CLIP_F), R-CLIP_T, and the clean CLIP baseline.
# The hidden test also uses all three as fixed transfer-attack surrogates.
download_hf_snapshot chs20/FARE4-convnext_base_w-laion2B-s13B-b82K-augreg
download_hf_snapshot chs20/TeCoA4-convnext_base_w-laion2B-s13B-b82K-augreg
download_hf_snapshot laion/CLIP-convnext_base_w-laion2B-s13B-b82K-augreg

python3 data/fetch_nights.py data/downloads --splits "${NIGHTS_SPLITS:-train,val,test}"
