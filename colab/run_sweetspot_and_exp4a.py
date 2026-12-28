"""Quick 90s run on active Colab L4:
1. Benchmark 3 more sweet-spot SuiteSparse matrices (utm5940, utm3060, olm2000, dw8192, goodwin, mhd4800a, ck656, dw2048)
2. Re-run Exp 4 Part A (m_rec sweep) with compiled warp-parallel FMA CUDA DD kernel for clean 4-way breakdown.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch

os.chdir("/content")
sys.path.insert(0, "/content/experiments")
sys.path.insert(0, "/content/experiments/scripts")

from src.datasets import SUITESPARSE_MATRICES, download_suitesparse_matrix, generate_randsvd
from src.dd_residual import dd_residual_csr_torch
from src.equilibration import apply_equilibration_csr, compute_equilibration
from src.precision import LATTICE_IR5, enforce_strict_ieee_fp32, get_device
from src.solvers import prepare_shared_preconditioner, solve_fp64_lu, solve_gmres_ir
from src.timing import benchmark_callable
from exp3_suitesparse import estimate_kappa_inf_sparse

# Register extra sweet-spot SuiteSparse candidates
SUITESPARSE_MATRICES.update({
    "olm2000": ("Bai", "olm2000"),
    "utm5940": ("TOKAMAK", "utm5940"),
    "utm3060": ("TOKAMAK", "utm3060"),
    "utm1700b": ("TOKAMAK", "utm1700b"),
    "mhd4800a": ("Bai", "mhd4800a"),
    "dw2048": ("Bai", "dw2048"),
    "dw8192": ("Bai", "dw8192"),
    "goodwin": ("Goodwin", "goodwin"),
})

enforce_strict_ieee_fp32()
device = get_device()
out_dir = Path("/content/experiments/results")
out_path = out_dir / "exp3_sweetspot.json"

existing = json.loads(out_path.read_text()) if out_path.exists() else []
done_names = {r["matrix"] for r in existing}
rng = np.random.default_rng(42)

for name in ["olm2000", "utm5940", "utm3060", "utm1700b", "dw8192", "goodwin", "mhd4800a", "dw2048"]:
    if name in done_names or len(existing) >= 4:
        continue
    print(f"[SweetSpot-2] Probing {name} ...", flush=True)
    try:
        A_csr, _ = download_suitesparse_matrix(name)
    except Exception as e:
        print(f"  download failed: {e}", flush=True)
        continue
    n, nnz = int(A_csr.shape[0]), int(A_csr.nnz)
    x_true = torch.from_numpy(rng.standard_normal(n)).to(device=device, dtype=torch.float64)
    indptr_t = torch.from_numpy(A_csr.indptr.astype(np.int64)).to(device)
    indices_t = torch.from_numpy(A_csr.indices.astype(np.int64)).to(device)
    data_t = torch.from_numpy(A_csr.data.astype(np.float64)).to(device)
    zeros_t = torch.zeros(n, dtype=torch.float64, device=device)
    b_hi, b_lo = dd_residual_csr_torch(indptr_t, indices_t, -data_t, x_true, zeros_t, None)

    sh = prepare_shared_preconditioner(A_csr, device=device, equil_mode="ruiz", theta_shift=0.1, block_size=128)
    if sh["lu"].status != "OK":
        print(f"  {name}: LU {sh['lu'].status}", flush=True)
        del sh; torch.cuda.empty_cache(); continue

    r_ir5_p = solve_gmres_ir(sh, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5, enable_recycling=False, m=60, m_rec=0, tau_in=1e-4, i_max=20)
    r_rg_p = solve_gmres_ir(sh, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5, enable_recycling=True, m=60, m_rec=15, tau_in=1e-4, i_max=20)
    print(f"  {name} (n={n}, nnz={nnz}): IR5={r_ir5_p.status}({r_ir5_p.outer_iters}/{r_ir5_p.total_inner_iters}) | RG={r_rg_p.status}({r_rg_p.outer_iters}/{r_rg_p.total_inner_iters}, bypass={r_rg_p.bypassed})", flush=True)

    # Accept if both converge, multi-step (N_outer >= 4), and RGMRES-IR5 achieves genuine inner iter reduction
    if r_ir5_p.status == "Conv" and r_rg_p.status == "Conv" and r_ir5_p.outer_iters >= 4 and r_rg_p.total_inner_iters < r_ir5_p.total_inner_iters and r_ir5_p.total_inner_iters >= 50:
        print(f"  >>> SWEET-SPOT HIT: {name}! Benchmarking...", flush=True)
        kappa_A = estimate_kappa_inf_sparse(A_csr)
        eq_tmp = compute_equilibration(A_csr, device=device, mode="ruiz", theta_shift=0.1)
        A_s_csr = apply_equilibration_csr(A_csr, eq_tmp)
        kappa_As = estimate_kappa_inf_sparse(A_s_csr)
        eq_ratio = float(kappa_A / kappa_As) if (np.isfinite(kappa_A) and np.isfinite(kappa_As) and kappa_As > 0) else None

        trials = 3 if n <= 6000 else 2
        A_dense = torch.from_numpy(A_csr.toarray()).to(device=device, dtype=torch.float64)
        b_lu = benchmark_callable(lambda: solve_fp64_lu(A_dense, b_hi, x_true=x_true), device, warmup=1, trials=trials)
        del A_dense; torch.cuda.empty_cache()

        b_ir5 = benchmark_callable(lambda: solve_gmres_ir(sh, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5, enable_recycling=False, m=60, m_rec=0, tau_in=1e-4, i_max=20), device, warmup=1, trials=trials)
        b_rg = benchmark_callable(lambda: solve_gmres_ir(sh, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5, enable_recycling=True, m=60, m_rec=15, tau_in=1e-4, i_max=20), device, warmup=1, trials=trials)

        t_lu = b_lu["median_s"]
        t_ir5_e2e = sh["t_equil"] + sh["t_fact"] + b_ir5["median_s"]
        t_rg_e2e = sh["t_equil"] + sh["t_fact"] + b_rg["median_s"]
        r_lu, r_ir5, r_rg = b_lu["result"], b_ir5["result"], b_rg["result"]
        t_ir5_in = r_ir5.t_matvec + r_ir5.t_orth + r_ir5.t_rec
        t_rg_in = r_rg.t_matvec + r_rg.t_orth + r_rg.t_rec

        existing.append({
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
        out_path.write_text(json.dumps(existing, indent=2))
    del sh, x_true, b_hi, b_lo
    torch.cuda.empty_cache()

print(f"\n[SweetSpot-2] Total sweet-spot matrices: {len(existing)}", flush=True)

# Part 2: Re-run Exp 4a m_rec sweep with compiled FMA CUDA DD kernel for clean 4-way breakdown
print("\n[Exp4a-CUDA] Re-timing m_rec sweep with compiled FMA CUDA DD kernel...", flush=True)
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
    print(f"  m_rec={m_rec:2d}: iters={r2.total_inner_iters:3d}, total={r2.total_time:.3f}s (lu={r2.t_fact:.3f}, dd={r2.t_res:.4f}, mv={r2.t_matvec:.3f}, orth={r2.t_orth+r2.t_rec:.3f}), orth2={r2.max_orth_loss:.2e}, orth1={orth1:.2e}({st1})", flush=True)

(out_dir / "exp4a_cuda_sweep.json").write_text(json.dumps(sweep4, indent=2))
print("DONE!", flush=True)
