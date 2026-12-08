#!/bin/bash
# Fetch the OpenCLIP checkpoints used by the audit into a Hugging Face cache
# layout (models--org--name/{refs/main,snapshots/<sha>/...}) so open_clip can
# load them with HF_HUB_OFFLINE=1 on the compute nodes. Idempotent.
#
# Usage: bash fetch_hf_models.sh OUT_DIR repo_id [repo_id ...]
set -e
OUT="$1"; shift
for repo in "$@"; do
  cache="${OUT}/models--${repo//\//--}"
  sha=$(curl -sf "https://huggingface.co/api/models/${repo}" | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["sha"])')
  mkdir -p "${cache}/refs" "${cache}/snapshots/${sha}"
  printf '%s' "${sha}" > "${cache}/refs/main"
  for f in open_clip_config.json open_clip_model.safetensors open_clip_pytorch_model.bin; do
    dest="${cache}/snapshots/${sha}/${f}"
    if [ ! -s "${dest}" ]; then
      curl -sfL -o "${dest}.part" "https://huggingface.co/${repo}/resolve/${sha}/${f}" && mv "${dest}.part" "${dest}" || echo "skip ${repo}/${f}"
    fi
  done
  echo "${repo} -> ${sha}"; ls -la "${cache}/snapshots/${sha}"
done
