"""Unified full SISC benchmark suite orchestrator for Google Colab GPU.

Runs all experiments cleanly from scratch with unified block_size=128 (n<=4096)
and compiled warp-parallel FMA CUDA double-double residual kernel:
  1. Environment metadata + Unit tests
  2. Exp 1: Controlled synthetic conditioning (n=1024, 4096; outlier & mode3)
  3. Exp 2: Spectral deflation & non-normal diagnostics (n=1024, kappa_2=1e6)
  4. Exp 3: 8 core SuiteSparse + 4 multi-step sweet-spot SuiteSparse (12 total)
  5. Exp 4: m_rec sensitivity (with CUDA DD kernel) + equilibration ablation
  6. Exp 5: Large-n dense scaling & 4-way profiling (n=1024, 2048, 4096, 8192)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

os.chdir("/content")
subprocess.check_call(["tar", "-xzf", "/content/experiments_full_bundle.tar.gz", "-C", "/content"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mpmath", "requests", "scipy", "pytest", "ninja"])

out_dir = Path("/content/experiments/results")
if out_dir.exists():
    shutil.rmtree(out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, "/content/experiments")
sys.path.insert(0, "/content/experiments/scripts")
sys.path.insert(0, "/content/experiments/tests")

import numpy as np
import torch
from src.timing import collect_env_metadata, benchmark_callable
from src.precision import LATTICE_IR5, enforce_strict_ieee_fp32, get_device
from src.datasets import SUITESPARSE_MATRICES, download_suitesparse_matrix, generate_randsvd
from src.dd_residual import dd_residual_csr_torch
from src.equilibration import apply_equilibration_csr, compute_equilibration
from src.solvers import prepare_shared_preconditioner, solve_fp64_lu, solve_gmres_ir

# 1. Environment metadata
print("\n=== [1/7] Environment Metadata ===", flush=True)
enforce_strict_ieee_fp32()
meta = collect_env_metadata()
(out_dir / "env_metadata.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2), flush=True)

# 2. Unit tests (also triggers JIT compilation of warp-parallel FMA CUDA DD kernel)
print("\n=== [2/7] Unit Tests & CUDA DD Kernel Verification ===", flush=True)
from test_solvers import (
    test_tf32_disabled,
    test_power_of_two_equilibration,
    test_dd_residual_accuracy_vs_mpmath,
    test_small_ill_conditioned_solvers_and_orthogonality,
)
test_tf32_disabled()
test_power_of_two_equilibration()
test_dd_residual_accuracy_vs_mpmath()
test_small_ill_conditioned_solvers_and_orthogonality()
print("ALL UNIT TESTS PASSED!", flush=True)

# 3. Exp 1: Synthetic conditioning
print("\n=== [3/7] Experiment 1: Synthetic Conditioning ===", flush=True)
from exp1_synthetic_cond import run_exp1
run_exp1(out_dir, seed=42)

# 4. Exp 2: Spectral deflation + non-normal diagnostics
print("\n=== [4/7] Experiment 2: Spectral Deflation & Non-Normal Diagnostics ===", flush=True)
from exp2_spectral_deflation import run_exp2
from exp2_spectral_diagnostics import run_exp2_diagnostics
run_exp2(out_dir, seed=42)
run_exp2_diagnostics(out_dir, seed=42)

# 5. Exp 3: 8 core SuiteSparse + 4 sweet-spot SuiteSparse
print("\n=== [5/7] Experiment 3: 12 SuiteSparse Benchmarks ===", flush=True)
from exp3_suitesparse import run_exp3, estimate_kappa_inf_sparse
run_exp3(out_dir, seed=42)

SUITESPARSE_MATRICES.update({
    "olm5000": ("Bai", "olm5000"),
    "olm2000": ("Bai", "olm2000"),
    "utm5940": ("TOKAMAK", "utm5940"),
    "utm3060": ("TOKAMAK", "utm3060"),
})
device = get_device()
rng = np.random.default_rng(42)
sweet_records = []
for name in ["olm5000", "olm2000", "utm5940", "utm3060"]:
    print(f"[Exp3-SweetSpot] Benchmarking {name} ...", flush=True)
    A_csr, _ = download_suitesparse_matrix(name)
    n, nnz = int(A_csr.shape[0]), int(A_csr.nnz)
    kappa_A = estimate_kappa_inf_sparse(A_csr)
    eq_tmp = compute_equilibration(A_csr, device=device, mode="ruiz", theta_shift=0.1)
    A_s_csr = apply_equilibration_csr(A_csr, eq_tmp)
    kappa_As = estimate_kappa_inf_sparse(A_s_csr)
    eq_ratio = float(kappa_A / kappa_As) if (np.isfinite(kappa_A) and np.isfinite(kappa_As) and kappa_As > 0) else None

    x_true = torch.from_numpy(rng.standard_normal(n)).to(device=device, dtype=torch.float64)
    indptr_t = torch.from_numpy(A_csr.indptr.astype(np.int64)).to(device)
    indices_t = torch.from_numpy(A_csr.indices.astype(np.int64)).to(device)
    data_t = torch.from_numpy(A_csr.data.astype(np.float64)).to(device)
    zeros_t = torch.zeros(n, dtype=torch.float64, device=device)
    b_hi, b_lo = dd_residual_csr_torch(indptr_t, indices_t, -data_t, x_true, zeros_t, None)

    trials = 3 if n <= 6000 else 2
    A_dense = torch.from_numpy(A_csr.toarray()).to(device=device, dtype=torch.float64)
    b_lu = benchmark_callable(lambda: solve_fp64_lu(A_dense, b_hi, x_true=x_true), device, warmup=1, trials=trials)
    del A_dense
    torch.cuda.empty_cache()

    sh = prepare_shared_preconditioner(A_csr, device=device, equil_mode="ruiz", theta_shift=0.1, block_size=128)
    b_ir5 = benchmark_callable(
        lambda: solve_gmres_ir(sh, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5, enable_recycling=False, m=60, m_rec=0, tau_in=1e-4, i_max=20),
        device, warmup=1, trials=trials,
    )
    b_rg = benchmark_callable(
        lambda: solve_gmres_ir(sh, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5, enable_recycling=True, m=60, m_rec=15, tau_in=1e-4, i_max=20),
        device, warmup=1, trials=trials,
    )
    t_lu = b_lu["median_s"]
    t_ir5_e2e = sh["t_equil"] + sh["t_fact"] + b_ir5["median_s"]
    t_rg_e2e = sh["t_equil"] + sh["t_fact"] + b_rg["median_s"]
    r_lu, r_ir5, r_rg = b_lu["result"], b_ir5["result"], b_rg["result"]
    t_ir5_in = r_ir5.t_matvec + r_ir5.t_orth + r_ir5.t_rec
    t_rg_in = r_rg.t_matvec + r_rg.t_orth + r_rg.t_rec
    sweet_records.append({
        "matrix": name, "n": n, "nnz": nnz,
        "kappa_inf_A": kappa_A, "kappa_inf_As": kappa_As, "equil_ratio": eq_ratio, "lu_status": "OK",
        "t_equil_s": sh["t_equil"], "t_fp16_lu_s": sh["t_fact"],
        "fp64_lu": {"status": r_lu.status, "final_eta": r_lu.final_eta, "final_fwd_err": r_lu.final_fwd_err, "median_time_s": t_lu},
        "gmres_ir5": {"status": r_ir5.status, "outer_iters": r_ir5.outer_iters, "total_inner_iters": r_ir5.total_inner_iters, "final_eta": r_ir5.final_eta, "final_fwd_err": r_ir5.final_fwd_err, "median_time_s": t_ir5_e2e, "t_dd_res_s": r_ir5.t_res, "t_inner_krylov_s": t_ir5_in},
        "rgmres_ir5": {
            "status": r_rg.status, "outer_iters": r_rg.outer_iters, "total_inner_iters": r_rg.total_inner_iters,
            "final_eta": r_rg.final_eta, "final_fwd_err": r_rg.final_fwd_err,
            "median_time_s": t_rg_e2e, "t_dd_res_s": r_rg.t_res, "t_inner_krylov_s": t_rg_in,
            "bypassed": r_rg.bypassed, "max_orth_loss": r_rg.max_orth_loss,
            "speedup_vs_fp64_lu": float(t_lu / t_rg_e2e) if t_rg_e2e > 0 else None,
            "speedup_vs_ir5": float(t_ir5_e2e / t_rg_e2e) if t_rg_e2e > 0 else None,
            "inner_speedup_vs_ir5": float(t_ir5_in / t_rg_in) if t_rg_in > 0 else None,
            "iter_reduction_vs_ir5": float(r_ir5.total_inner_iters / r_rg.total_inner_iters) if r_rg.total_inner_iters > 0 else None,
        },
    })
    (out_dir / "exp3_sweetspot.json").write_text(json.dumps(sweet_records, indent=2))
    del sh, x_true, b_hi, b_lo
    torch.cuda.empty_cache()

# 6. Exp 4: Sensitivity & Equilibration Ablation + Exp4a detailed CUDA sweep
print("\n=== [6/7] Experiment 4: Sensitivity & Equilibration Ablation ===", flush=True)
from exp4_sensitivity_ablation import run_exp4
run_exp4(out_dir, seed=42)

A, x_true, b_hi, b_lo = generate_randsvd(n=1024, kappa=1e6, mode="outlier", k_out=10, seed=42, device=device)
sh4 = prepare_shared_preconditioner(A, device=device, equil_mode="ruiz", block_size=128)
sweep4 = []
for m_rec in [0, 5, 10, 15, 20, 30, 40]:
    _ = solve_gmres_ir(sh4, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5, enable_recycling=(m_rec > 0), m=60, m_rec=m_rec, tau_in=1e-4, i_max=20, mgs_passes=2, use_filter=False, use_guard=True, enable_bypass=False)
    r2 = solve_gmres_ir(sh4, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5, enable_recycling=(m_rec > 0), m=60, m_rec=m_rec, tau_in=1e-4, i_max=20, mgs_passes=2, use_filter=False, use_guard=True, enable_bypass=False)
    if m_rec > 0:
        r1 = solve_gmres_ir(sh4, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5, enable_recycling=True, m=60, m_rec=m_rec, tau_in=1e-4, i_max=20, mgs_passes=1, use_filter=False, use_guard=False, enable_bypass=False)
        orth1, st1 = r1.max_orth_loss, r1.status
    else:
        orth1, st1 = 0.0, r2.status
    sweep4.append({
        "m_rec": m_rec, "status": r2.status, "outer_iters": r2.outer_iters, "total_inner_iters": r2.total_inner_iters,
        "t_total_s": r2.total_time, "t_equil_s": r2.t_equil, "t_fp16_lu_s": r2.t_fact, "t_dd_res_s": r2.t_res,
        "t_matvec_s": r2.t_matvec, "t_orth_and_rec_s": r2.t_orth + r2.t_rec,
        "orth_loss_mgs2_guarded": r2.max_orth_loss, "guard_triggered": r2.guard_triggered,
        "orth_loss_mgs1_unguarded": orth1, "status_mgs1_unguarded": st1,
    })
(out_dir / "exp4a_cuda_sweep.json").write_text(json.dumps(sweep4, indent=2))
del A, x_true, b_hi, b_lo, sh4
torch.cuda.empty_cache()

# 7. Exp 5: Large-n dense scaling & 4-way profiling
print("\n=== [7/7] Experiment 5: Large-n Dense Scaling & 4-Way Profiling ===", flush=True)
from exp5_scaling_profile import run_scaling_profile
run_scaling_profile(out_dir, seed=42)

# Generate backfill summary and package all results
from backfill_paper import generate_summary
summary_txt = generate_summary(out_dir)
(out_dir / "latex_backfill_summary.txt").write_text(summary_txt)

with tarfile.open("/content/all_results.tar.gz", "w:gz") as tar:
    tar.add(out_dir, arcname="results")

print("\n=== ALL 7 STAGES COMPLETED & PACKAGED TO /content/all_results.tar.gz ===", flush=True)
