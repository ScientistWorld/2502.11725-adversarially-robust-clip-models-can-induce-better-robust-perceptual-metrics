#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: about 59 GB for NIGHTS plus 2.1 GB for the
# three ConvNeXt-B OpenCLIP model snapshots.
# Estimated disk usage after extraction: about 60-65 GB for NIGHTS plus models.
#
# This script intentionally writes to workspace-local data/downloads paths so a
# future user with just this repository can repopulate all required assets.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads/models data/downloads/hf_cache

download_hf_snapshot() {
  repo_id="$1"
  cache_name="models--${repo_id//\//--}"
  if [ -d "data/downloads/models/${cache_name}" ]; then
    return
  fi
  if command -v hf >/dev/null 2>&1; then
    HF_HOME="$PWD/data/downloads/hf_cache" hf download \
      "${repo_id}" \
      --cache-dir data/downloads/models
  elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_HOME="$PWD/data/downloads/hf_cache" huggingface-cli download \
      "${repo_id}" \
      --cache-dir data/downloads/models
  else
    HF_HOME="$PWD/data/downloads/hf_cache" python3 - "${repo_id}" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(repo_id=sys.argv[1], cache_dir="data/downloads/models")
PY
  fi
}

if [ ! -d data/downloads/nights ]; then
  wget -q --show-progress -c -O data/downloads/nights.zip https://data.csail.mit.edu/nights/nights.zip
  unzip -q data/downloads/nights.zip -d data/downloads
fi

download_hf_snapshot chs20/FARE4-convnext_base_w-laion2B-s13B-b82K-augreg

download_hf_snapshot chs20/TeCoA4-convnext_base_w-laion2B-s13B-b82K-augreg

download_hf_snapshot laion/CLIP-convnext_base_w-laion2B-s13B-b82K-augreg
