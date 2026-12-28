"""Experiment 4: Sensitivity to m_rec (Runtime Breakdown + Orthogonality) & Equilibration Ablation.

Part A: Sweep m_rec in {0, 5, 10, 15, 20, 30, 40} at fixed m = 60 on ill-conditioned n=2048/1024 system:
  - Stacked runtime breakdown: (equil + fact + DD res), (FP32 matvecs), (MGS2 + recycling)
  - Cumulative inner iterations
  - FP32 orthogonality loss ||W^T W - I||_2 comparing RGMRES-IR5 (MGS2 + FP64 extract + guard)
    vs. unguarded single-pass FP32 MGS (mgs_passes=1, use_guard=False).

Part B: Equilibration ablation on 4 poorly scaled SuiteSparse matrices:
  west2021, circuit_2, rajat19, fidapm37
  comparing Unscaled (D_R=D_C=I) vs Equilibrated (D_R A D_C) vs Equil. + Shift (mu = theta * x_max).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets import download_suitesparse_matrix, generate_randsvd
from src.dd_residual import dd_residual_csr_torch
from src.precision import LATTICE_IR5, enforce_strict_ieee_fp32, get_device
from src.solvers import prepare_shared_preconditioner, solve_gmres_ir


def run_exp4(out_dir: Path, seed: int = 42):
    enforce_strict_ieee_fp32()
    device = get_device()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp4_sensitivity_ablation.json"

    # Part A: m_rec sweep on n=1024, kappa_2=1e6 (kappa_inf(A_s) ~ 1e7-1e8) outlier system (m = 60)
    print("[Exp4] Part A: m_rec sweep {0,5,10,15,20,30,40} (m=60)...", flush=True)
    A, x_true, b_hi, b_lo = generate_randsvd(n=1024, kappa=1e6, mode="outlier", k_out=10, seed=seed, device=device)
    shared = prepare_shared_preconditioner(A, device=device, equil_mode="ruiz", block_size=128)

    mrec_sweep = []
    for m_rec in [0, 5, 10, 15, 20, 30, 40]:
        # Warm-up run
        _ = solve_gmres_ir(
            shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5,
            enable_recycling=(m_rec > 0), m=60, m_rec=m_rec, tau_in=1e-4, i_max=20,
            mgs_passes=2, use_filter=False, use_guard=True, enable_bypass=False,
        )
        # Timed guarded MGS2 run
        res_mgs2 = solve_gmres_ir(
            shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5,
            enable_recycling=(m_rec > 0), m=60, m_rec=m_rec, tau_in=1e-4, i_max=20,
            mgs_passes=2, use_filter=False, use_guard=True, enable_bypass=False,
        )
        # Unguarded single-pass FP32 MGS ablation (for m_rec > 0)
        if m_rec > 0:
            res_mgs1 = solve_gmres_ir(
                shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5,
                enable_recycling=True, m=60, m_rec=m_rec, tau_in=1e-4, i_max=20,
                mgs_passes=1, use_filter=False, use_guard=False, enable_bypass=False,
            )
            orth_mgs1 = res_mgs1.max_orth_loss
            status_mgs1 = res_mgs1.status
        else:
            orth_mgs1 = 0.0
            status_mgs1 = res_mgs2.status

        mrec_sweep.append({
            "m_rec": m_rec,
            "status": res_mgs2.status,
            "outer_iters": res_mgs2.outer_iters,
            "total_inner_iters": res_mgs2.total_inner_iters,
            "t_total_s": res_mgs2.total_time,
            "t_fact_and_res_s": res_mgs2.t_equil + res_mgs2.t_fact + res_mgs2.t_res,
            "t_matvec_s": res_mgs2.t_matvec,
            "t_orth_and_rec_s": res_mgs2.t_orth + res_mgs2.t_rec,
            "orth_loss_mgs2_guarded": res_mgs2.max_orth_loss,
            "max_kappa_Rr_guarded": res_mgs2.max_kappa_Rr,
            "guard_triggered": res_mgs2.guard_triggered,
            "orth_loss_mgs1_unguarded": orth_mgs1,
            "status_mgs1_unguarded": status_mgs1,
        })

    del A, x_true, b_hi, b_lo, shared
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Part B: Equilibration ablation on 4 poorly scaled SuiteSparse matrices
    print("[Exp4] Part B: Equilibration ablation on west2021, circuit_2, rajat19, fidapm37...", flush=True)
    ablation_matrices = ["west2021", "circuit_2", "rajat19", "fidapm37"]
    rng = np.random.default_rng(seed)
    equil_ablation = []

    for name in ablation_matrices:
        print(f"[Exp4] Ablation on {name} ...", flush=True)
        A_csr, _ = download_suitesparse_matrix(name)
        n = A_csr.shape[0]
        x_true = torch.from_numpy(rng.standard_normal(n)).to(device=device, dtype=torch.float64)
        indptr_t = torch.from_numpy(A_csr.indptr.astype(np.int64)).to(device)
        indices_t = torch.from_numpy(A_csr.indices.astype(np.int64)).to(device)
        data_t = torch.from_numpy(A_csr.data.astype(np.float64)).to(device)
        zeros_t = torch.zeros(n, dtype=torch.float64, device=device)
        b_hi, b_lo = dd_residual_csr_torch(indptr_t, indices_t, -data_t, x_true, zeros_t, None)

        row_entry = {"matrix": name, "n": int(n)}
        for cfg_name, eq_mode, theta in [
            ("unscaled", "none", 0.0),
            ("equilibrated", "ruiz", 0.0),
            ("equil_shift", "ruiz", 0.1),
        ]:
            sh = prepare_shared_preconditioner(
                A_csr, device=device, equil_mode=eq_mode, theta_shift=theta, block_size=128
            )
            res = solve_gmres_ir(
                sh, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5,
                enable_recycling=True, m=60, m_rec=15, tau_in=1e-4, i_max=20,
            )
            row_entry[cfg_name] = {
                "status": res.status,
                "outer_iters": res.outer_iters,
                "total_inner_iters": res.total_inner_iters,
                "final_eta": res.final_eta,
                "final_fwd_err": res.final_fwd_err,
            }
            del sh
            if device.type == "cuda":
                torch.cuda.empty_cache()

        equil_ablation.append(row_entry)
        with open(out_path, "w") as f:
            json.dump({"mrec_sweep": mrec_sweep, "equil_ablation": equil_ablation}, f, indent=2)

    print(f"[Exp4] Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    run_exp4(Path("experiments/results"))
