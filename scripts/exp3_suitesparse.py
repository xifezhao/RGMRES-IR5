"""Experiment 3: Real-World Ill-Conditioned Benchmarks (SuiteSparse Matrix Collection).

Benchmarks all 8 matrices:
orsirr_1, sherman3, cavity16, west2021, fidapm37, circuit_2, memplus, rajat19.
Measures: n, nnz, kappa_inf(A), kappa_inf(A)/kappa_inf(A_s), iterations, backward/forward error,
and synchronized end-to-end GPU wall-clock speedup over FP64 LU and GMRES-IR5.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets import SUITESPARSE_MATRICES, download_suitesparse_matrix
from src.dd_residual import dd_residual_csr_torch
from src.equilibration import apply_equilibration_csr, compute_equilibration
from src.precision import LATTICE_IR5, enforce_strict_ieee_fp32, get_device
from src.solvers import prepare_shared_preconditioner, solve_fp64_lu, solve_gmres_ir
from src.timing import benchmark_callable


def estimate_kappa_inf_sparse(A_csr: sp.csr_matrix) -> float:
    """Compute/estimate kappa_inf(A) via sparse LU + Higham 1-norm/inf-norm estimator."""
    A_csc = A_csr.tocsc().astype(np.float64)
    A_inf = float(sp.linalg.norm(A_csc, ord=np.inf))
    try:
        lu = spla.splu(A_csc)
        n = A_csc.shape[0]
        # ||A^{-1}||_inf = ||(A^T)^{-1}||_1
        op_AT_inv = spla.LinearOperator(
            (n, n),
            matvec=lambda v: lu.solve(v, trans="T"),
            rmatvec=lambda v: lu.solve(v, trans="N"),
            dtype=np.float64,
        )
        inv_inf = float(spla.onenormest(op_AT_inv, t=2))
        return A_inf * inv_inf
    except Exception:
        return float("inf")


def run_exp3(out_dir: Path, seed: int = 42):
    enforce_strict_ieee_fp32()
    device = get_device()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp3_suitesparse.json"

    rng = np.random.default_rng(seed)
    records = []

    for name in SUITESPARSE_MATRICES.keys():
        print(f"[Exp3] Loading SuiteSparse matrix: {name} ...", flush=True)
        try:
            A_csr, _ = download_suitesparse_matrix(name)
        except Exception as e:
            print(f"[Exp3] ERROR downloading {name}: {e}", flush=True)
            records.append({"matrix": name, "error": str(e)})
            continue

        n = int(A_csr.shape[0])
        nnz = int(A_csr.nnz)
        print(f"[Exp3] {name}: n={n}, nnz={nnz}", flush=True)

        # Estimate kappa_inf(A) and kappa_inf(A_s)
        kappa_A = estimate_kappa_inf_sparse(A_csr)
        eq_tmp = compute_equilibration(A_csr, device=device, mode="ruiz", theta_shift=0.1)
        A_s_csr = apply_equilibration_csr(A_csr, eq_tmp)
        kappa_As = estimate_kappa_inf_sparse(A_s_csr)
        eq_ratio = float(kappa_A / kappa_As) if (np.isfinite(kappa_A) and np.isfinite(kappa_As) and kappa_As > 0) else None

        # Construct ground-truth x_true ~ N(0, 1) and DD right-hand side b = A x_true
        x_np = rng.standard_normal(n)
        x_true = torch.from_numpy(x_np).to(device=device, dtype=torch.float64)
        indptr_t = torch.from_numpy(A_csr.indptr.astype(np.int64)).to(device)
        indices_t = torch.from_numpy(A_csr.indices.astype(np.int64)).to(device)
        data_t = torch.from_numpy(A_csr.data.astype(np.float64)).to(device)
        zeros_t = torch.zeros(n, dtype=torch.float64, device=device)
        # dd_residual_csr_torch computes b - A x, so passing -data and b=0 yields +A x in DD!
        b_hi, b_lo = dd_residual_csr_torch(indptr_t, indices_t, -data_t, x_true, zeros_t, None)

        # Dense GPU FP64 LU reference (check VRAM safety for large n)
        A_dense = torch.from_numpy(A_csr.toarray()).to(device=device, dtype=torch.float64)
        trials = 3 if n <= 6000 else 2
        b_lu = benchmark_callable(
            lambda: solve_fp64_lu(A_dense, b_hi, x_true=x_true), device, warmup=1, trials=trials
        )
        del A_dense
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Shared equilibrated FP16 LU preconditioner (with theta_shift=0.1 range shift)
        shared = prepare_shared_preconditioner(
            A_csr, device=device, equil_mode="ruiz", theta_shift=0.1, block_size=128
        )

        b_ir5 = benchmark_callable(
            lambda: solve_gmres_ir(
                shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5,
                enable_recycling=False, m=60, m_rec=0, tau_in=1e-4, i_max=20,
            ),
            device, warmup=1, trials=trials,
        )
        b_rg = benchmark_callable(
            lambda: solve_gmres_ir(
                shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5,
                enable_recycling=True, m=60, m_rec=15, tau_in=1e-4, i_max=20,
            ),
            device, warmup=1, trials=trials,
        )

        t_lu = b_lu["median_s"]
        t_ir5 = b_ir5["median_s"] + shared["t_equil"] + shared["t_fact"]
        t_rg = b_rg["median_s"] + shared["t_equil"] + shared["t_fact"]

        r_ir5 = b_ir5["result"]
        r_rg = b_rg["result"]
        r_lu = b_lu["result"]

        rec = {
            "matrix": name,
            "n": n,
            "nnz": nnz,
            "kappa_inf_A": kappa_A,
            "kappa_inf_As": kappa_As,
            "equil_ratio": eq_ratio,
            "lu_status": shared["lu"].status,
            "fp64_lu": {
                "status": r_lu.status,
                "final_eta": r_lu.final_eta,
                "final_fwd_err": r_lu.final_fwd_err,
                "median_time_s": t_lu,
            },
            "gmres_ir5": {
                "status": r_ir5.status,
                "outer_iters": r_ir5.outer_iters,
                "total_inner_iters": r_ir5.total_inner_iters,
                "final_eta": r_ir5.final_eta,
                "final_fwd_err": r_ir5.final_fwd_err,
                "median_time_s": t_ir5,
            },
            "rgmres_ir5": {
                "status": r_rg.status,
                "outer_iters": r_rg.outer_iters,
                "total_inner_iters": r_rg.total_inner_iters,
                "final_eta": r_rg.final_eta,
                "final_fwd_err": r_rg.final_fwd_err,
                "median_time_s": t_rg,
                "bypassed": r_rg.bypassed,
                "max_orth_loss": r_rg.max_orth_loss,
                "speedup_vs_fp64_lu": float(t_lu / t_rg) if (r_rg.status == "Conv" and t_rg > 0) else None,
                "speedup_vs_ir5": float(t_ir5 / t_rg) if (r_rg.status == "Conv" and r_ir5.status == "Conv" and t_rg > 0) else None,
            },
        }
        records.append(rec)
        with open(out_path, "w") as f:
            json.dump(records, f, indent=2)

        del shared, x_true, b_hi, b_lo
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"[Exp3] Saved {len(records)} SuiteSparse results to {out_path}", flush=True)


if __name__ == "__main__":
    run_exp3(Path("experiments/results"))
