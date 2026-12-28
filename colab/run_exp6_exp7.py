"""Run Exp 6 (Sparse Baselines + Naturally Dense Scientific Benchmarks) and Exp 7 (Restart m vs Recycling) on Colab T4."""
from __future__ import annotations

import os
import subprocess
import sys
import tarfile
from pathlib import Path

os.chdir("/content")
subprocess.check_call(["tar", "-xzf", "/content/experiments_exp67_bundle.tar.gz", "-C", "/content"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mpmath", "requests", "scipy", "ninja"])

sys.path.insert(0, "/content/experiments")
sys.path.insert(0, "/content/experiments/scripts")

out_dir = Path("/content/experiments/results")
out_dir.mkdir(parents=True, exist_ok=True)

from exp6_sparse_baselines_and_dense_sci import run_exp6
from exp7_restart_vs_recycling import run_exp7

run_exp6(out_dir, seed=42)
run_exp7(out_dir, seed=42)

with tarfile.open("/content/exp67_results.tar.gz", "w:gz") as tar:
    tar.add(out_dir / "exp6_sparse_and_dense_sci.json", arcname="exp6_sparse_and_dense_sci.json")
    tar.add(out_dir / "exp7_restart_vs_recycling.json", arcname="exp7_restart_vs_recycling.json")

print("\n=== EXP 6 & EXP 7 COMPLETED & PACKAGED TO /content/exp67_results.tar.gz ===", flush=True)
