"""Master orchestrator for Google Colab GPU execution: env probe -> unit tests -> Exp 1..4."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_ROOT))
sys.path.insert(0, str(EXP_ROOT / "tests"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from src.timing import collect_env_metadata
from test_solvers import (
    test_dd_residual_accuracy_vs_mpmath,
    test_power_of_two_equilibration,
    test_small_ill_conditioned_solvers_and_orthogonality,
    test_tf32_disabled,
)
from exp1_synthetic_cond import run_exp1
from exp2_spectral_deflation import run_exp2
from exp3_suitesparse import run_exp3
from exp4_sensitivity_ablation import run_exp4


def main():
    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Capture hardware & software environment fingerprint
    print("=== [Step 1] Collecting Environment Metadata ===", flush=True)
    meta = collect_env_metadata()
    with open(out_dir / "env_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2), flush=True)

    # 2. Run unit tests before any benchmark
    print("\n=== [Step 2] Running Unit Tests ===", flush=True)
    test_tf32_disabled()
    test_power_of_two_equilibration()
    test_dd_residual_accuracy_vs_mpmath()
    test_small_ill_conditioned_solvers_and_orthogonality()
    print("ALL UNIT TESTS PASSED!", flush=True)

    # 3. Run Experiments 1..4 sequentially with checkpointing
    for name, fn in [
        ("Experiment 1 (Synthetic Conditioning)", run_exp1),
        ("Experiment 2 (Spectral Deflation)", run_exp2),
        ("Experiment 3 (SuiteSparse Benchmarks)", run_exp3),
        ("Experiment 4 (Sensitivity & Equilibration Ablation)", run_exp4),
    ]:
        print(f"\n=== Running {name} ===", flush=True)
        try:
            fn(out_dir)
        except Exception as e:
            print(f"ERROR in {name}: {e}", flush=True)
            traceback.print_exc()
            raise

    print("\n=== ALL EXPERIMENTS COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
