#!/usr/bin/env bash
# Google Colab CLI orchestration script for RGMRES-IR5 GPU benchmarks.
# Reference: https://developers.googleblog.com/introducing-the-google-colab-cli/
set -euo pipefail

GPU_TYPE="${1:-A100}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "=== Packaging experiments/ for Google Colab GPU (${GPU_TYPE}) ==="
tar -czf "${ROOT_DIR}/experiments_bundle.tar.gz" -C "${ROOT_DIR}" experiments/requirements.txt experiments/src experiments/tests experiments/scripts

echo "=== Provisioning Colab GPU runtime via Google Colab CLI ==="
colab new --gpu "${GPU_TYPE}"

echo "=== Installing dependencies & running full benchmark suite ==="
colab run --gpu "${GPU_TYPE}" -- bash -c "
  pip install -q mpmath requests scipy pytest
  python3 experiments/scripts/run_all_colab.py
"
