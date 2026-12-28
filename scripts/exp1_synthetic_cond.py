"""Experiment 1: Controlled Conditioning Study (Dense Synthetic randsvd Matrices).

Tests:
- n = 1024 (strict deterministic FP16 n u_f < 1) and n = 4096 (probabilistic regime n > 2048)
- kappa_2(A) in {10^2, 10^4, 10^6, 10^8, 10^10, 10^12}
- Modes: 'outlier' (k_out = 10) and 'mode3' (geometrically graded)
- Measures: kappa_inf(A_s), c_prec_hat, kappa_inf(A_tilde), outer/inner iters,
  forward/backward errors for GMRES-IR3, GMRES-IR5, RGMRES-IR5 (DD & FP64 res), and FP64 LU timing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets import generate_randsvd
from src.precision import (
    LATTICE_IR3,
    LATTICE_IR5,
    LATTICE_IR5_FP64RES,
    enforce_strict_ieee_fp32,
    get_device,
)
from src.solvers import prepare_shared_preconditioner, solve_fp64_lu, solve_gmres_ir
from src.timing import benchmark_callable


def compute_exact_conditioning_metrics(A_s: torch.Tensor, lu) -> dict:
    """Directly compute kappa_inf(A_s), c_prec_hat, and kappa_inf(A_tilde) in FP64 (for n=1024)."""
    n = A_s.shape[0]
    A_s_inf = float(torch.linalg.norm(A_s, ord=float("inf")).item())
    A_s_inv = torch.linalg.inv(A_s)
    A_s_inv_inf = float(torch.linalg.norm(A_s_inv, ord=float("inf")).item())
    kappa_inf_As = A_s_inf * A_s_inv_inf

    if lu.status != "OK":
        return {
            "kappa_inf_As": kappa_inf_As,
            "c_prec_hat": None,
            "kappa_inf_Atilde": None,
        }

    # Explicit (L_hat U_hat)^{-1} via triangular solves in FP64 on identity matrix
    L64 = lu.L.to(torch.float64)
    U64 = lu.U.to(torch.float64)
    I_n = torch.eye(n, dtype=torch.float64, device=A_s.device)
    # Factorized: (mu * P A_s) ≈ L_hat U_hat => (P^T L_hat U_hat / mu)^{-1} = mu * U_hat^{-1} L_hat^{-1} P
    inv_piv = torch.argsort(lu.piv)
    P_mat = I_n[lu.piv, :]
    Y = torch.linalg.solve_triangular(L64, P_mat, upper=False, unitriangular=True)
    LU_inv = torch.linalg.solve_triangular(U64, Y, upper=True, unitriangular=False) * lu.mu

    LU_inv_inf = float(torch.linalg.norm(LU_inv, ord=float("inf")).item())
    c_prec_hat = LU_inv_inf / A_s_inv_inf

    A_tilde = LU_inv @ A_s
    A_tilde_inv = A_s_inv @ (P_mat.T @ (L64 @ U64) / lu.mu)
    kappa_inf_Atilde = float(
        torch.linalg.norm(A_tilde, ord=float("inf")).item()
        * torch.linalg.norm(A_tilde_inv, ord=float("inf")).item()
    )
    return {
        "kappa_inf_As": kappa_inf_As,
        "c_prec_hat": c_prec_hat,
        "kappa_inf_Atilde": kappa_inf_Atilde,
    }


def run_exp1(out_dir: Path, seed: int = 42):
    enforce_strict_ieee_fp32()
    device = get_device()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp1_synthetic_cond.json"

    kappas = [1e2, 1e4, 1e6, 1e8, 1e10, 1e12]
    configs = [
        (1024, "outlier"),
        (1024, "mode3"),
        (4096, "outlier"),
        (4096, "mode3"),
    ]

    records = []
    done_keys = set()
    if out_path.exists():
        try:
            records = json.loads(out_path.read_text())
            done_keys = {(r["n"], r["mode"], float(r["kappa_2_target"])) for r in records}
            print(f"[Exp1] Resuming with {len(records)} cached records", flush=True)
        except Exception:
            records = []

    for n, mode in configs:
        for kap in kappas:
            if (n, mode, float(kap)) in done_keys:
                print(f"[Exp1] Skipping cached n={n}, mode={mode}, kappa={kap:.0e}", flush=True)
                continue
            print(f"[Exp1] n={n}, mode={mode}, kappa={kap:.0e} ...", flush=True)
            A, x_true, b_hi, b_lo = generate_randsvd(
                n=n, kappa=kap, mode=mode, k_out=10, seed=seed, device=device
            )
            shared = prepare_shared_preconditioner(A, device=device, equil_mode="ruiz", block_size=128)

            if n == 1024:
                cond_metrics = compute_exact_conditioning_metrics(shared["A_s_dense"], shared["lu"])
            else:
                A_s_inf = float(torch.linalg.norm(shared["A_s_dense"], ord=float("inf")).item())
                cond_metrics = {"kappa_inf_As": None, "c_prec_hat": None, "kappa_inf_Atilde": None, "A_s_inf": A_s_inf}

            # Benchmark solvers (warmup=1, trials=3 for n=1024; warmup=1, trials=2 for n=4096)
            trials = 3 if n == 1024 else 2
            b_lu = benchmark_callable(lambda: solve_fp64_lu(A, b_hi, x_true=x_true), device, warmup=1, trials=trials)
            b_ir3 = benchmark_callable(
                lambda: solve_gmres_ir(
                    shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR3,
                    enable_recycling=False, m=60, m_rec=0, tau_in=1e-4, i_max=20,
                ),
                device, warmup=1, trials=trials,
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
            b_rg_fp64res = benchmark_callable(
                lambda: solve_gmres_ir(
                    shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5_FP64RES,
                    enable_recycling=True, m=60, m_rec=15, tau_in=1e-4, i_max=20,
                ),
                device, warmup=0, trials=1,
            )

            def pack(bench, include_shared_t: bool = True):
                r = bench["result"]
                t_med = bench["median_s"] + (shared["t_equil"] + shared["t_fact"] if include_shared_t else 0.0)
                return {
                    "status": r.status,
                    "outer_iters": r.outer_iters,
                    "total_inner_iters": r.total_inner_iters,
                    "final_eta": r.final_eta,
                    "final_fwd_err": r.final_fwd_err,
                    "median_time_s": t_med,
                    "max_orth_loss": r.max_orth_loss,
                    "bypassed": r.bypassed,
                }

            rec = {
                "n": n,
                "mode": mode,
                "kappa_2_target": kap,
                "seed": seed,
                "lu_status": shared["lu"].status,
                "t_equil_s": shared["t_equil"],
                "t_fact_s": shared["t_fact"],
                **cond_metrics,
                "fp64_lu": pack(b_lu, include_shared_t=False),
                "gmres_ir3": pack(b_ir3),
                "gmres_ir5": pack(b_ir5),
                "rgmres_ir5": pack(b_rg),
                "rgmres_ir5_fp64res": pack(b_rg_fp64res),
            }
            records.append(rec)
            # Incremental checkpoint save
            with open(out_path, "w") as f:
                json.dump(records, f, indent=2)

            del A, x_true, b_hi, b_lo, shared
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print(f"[Exp1] Saved {len(records)} records to {out_path}", flush=True)


if __name__ == "__main__":
    run_exp1(Path("experiments/results"))
