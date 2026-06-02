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
# Estimated total download size: about 59 GB for NIGHTS plus 1.4 GB for the
# two ConvNeXt-B OpenCLIP model snapshots.
# Estimated disk usage after extraction: about 60-65 GB for NIGHTS plus models.
#
# This script intentionally writes to workspace-local data/downloads paths so a
# future user with just this repository can repopulate all required assets.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads/models data/downloads/hf_cache

if [ ! -d data/downloads/nights ]; then
  wget -q --show-progress -c -O data/downloads/nights.zip https://data.csail.mit.edu/nights/nights.zip
  unzip -q data/downloads/nights.zip -d data/downloads
fi

HF_HOME="$PWD/data/downloads/hf_cache" hf download \
  chs20/FARE4-convnext_base_w-laion2B-s13B-b82K-augreg \
  --cache-dir data/downloads/models

HF_HOME="$PWD/data/downloads/hf_cache" hf download \
  laion/CLIP-convnext_base_w-laion2B-s13B-b82K-augreg \
  --cache-dir data/downloads/models
