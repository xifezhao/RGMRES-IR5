"""Experiment 2: Spectral Deflation and Inner Iteration Reduction.

1. Complex-plane eigenvalue distribution of A_tilde before (m_rec = 0) and after
   harmonic Ritz deflation (m_rec in {5, 10, 20, 30}) on n=1024, kappa=10^8 outlier system.
   Computes eps_cluster = max_{lambda != 0} |lambda - 1| and min_{lambda != 0} |lambda|.
2. Inner GMRES residual history at outer step i = 1 and cumulative inner iterations
   across outer steps i = 0, 1, 2, ... comparing GMRES-IR5 (m_rec=0) vs RGMRES-IR5 (m_rec=10, 20)
   for both 'outlier' and 'mode3' spectra.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets import generate_randsvd
from src.fp16_lu import PreconditionerOperator
from src.gcro_dr import RecycledSubspace, gcro_dr_solve
from src.precision import LATTICE_IR5, enforce_strict_ieee_fp32, get_device
from src.solvers import prepare_shared_preconditioner, solve_gmres_ir


def run_exp2(out_dir: Path, seed: int = 42):
    enforce_strict_ieee_fp32()
    device = get_device()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp2_spectral_deflation.json"

    n = 1024
    kap = 1e6  # yields kappa_inf(A_s) ~ 1e7-1e8 on n=1024 randsvd

    # Part A: Exact spectrum & harmonic Ritz deflation on outlier system
    print("[Exp2] Part A: Spectrum & deflation on n=1024, kappa=1e8 (outlier)...", flush=True)
    A_out, x_out, bh_out, bl_out = generate_randsvd(n=n, kappa=kap, mode="outlier", k_out=10, seed=seed, device=device)
    shared_out = prepare_shared_preconditioner(A_out, device=device, equil_mode="ruiz", block_size=128)
    lu = shared_out["lu"]
    A_s = shared_out["A_s_dense"]

    # Build explicit A_tilde in FP64 for exact eigendecomposition
    L64 = lu.L.to(torch.float64)
    U64 = lu.U.to(torch.float64)
    P_As = A_s[lu.piv, :] * lu.mu
    Y = torch.linalg.solve_triangular(L64, P_As, upper=False, unitriangular=True)
    A_tilde = torch.linalg.solve_triangular(U64, Y, upper=True, unitriangular=False)
    A_tilde_np = A_tilde.detach().cpu().numpy()

    eigs_raw = np.linalg.eigvals(A_tilde_np)

    # Run outer step i=0 for each m_rec in {0, 5, 10, 20, 30} to extract W_{m_rec}
    # Use use_filter=False here specifically to probe all m_rec values up to 30 as in Fig. 2
    op = PreconditionerOperator(A_s.to(torch.float32), lu, torch.float32)
    r_s0 = shared_out["eq"].d_r * bh_out
    r_s0 = (r_s0 / torch.linalg.norm(r_s0)).to(torch.float32)
    r_tilde0 = op.apply_prec(r_s0)

    spectral_sweep = []
    deflated_eigs_store = {}
    for m_rec in [0, 5, 10, 20, 30]:
        if m_rec == 0:
            nz_eigs = eigs_raw
        else:
            sub = RecycledSubspace()
            gcro_dr_solve(
                op=op, r_tilde=r_tilde0, subspace=sub, m=60, m_rec_target=m_rec,
                tol=1e-4, max_cycles=1, u_g_dtype=torch.float32, u_g_val=2.0**-24,
                enable_recycling=True, mgs_passes=2, use_filter=False, use_guard=True,
                outer_step=0, enable_bypass=False,
            )
            W_np = sub.W.to(torch.float64).detach().cpu().numpy()
            # Restrict (I - W W^T) A_tilde to W^perp via orthonormal complement Q_perp
            Q_full, _ = np.linalg.qr(W_np, mode="complete")
            Q_perp = Q_full[:, W_np.shape[1] :]
            A_defl = Q_perp.T @ (A_tilde_np @ Q_perp)
            nz_eigs = np.linalg.eigvals(A_defl)

        eps_cluster = float(np.max(np.abs(nz_eigs - 1.0)))
        min_eig = float(np.min(np.abs(nz_eigs)))
        spectral_sweep.append({
            "m_rec": m_rec,
            "eps_cluster": eps_cluster,
            "min_abs_lambda": min_eig,
        })
        if m_rec in (0, 5, 20):
            # Store sorted eigenvalues (real, imag) for exact TikZ plotting
            order = np.argsort(np.abs(nz_eigs))
            deflated_eigs_store[str(m_rec)] = [
                [float(nz_eigs[idx].real), float(nz_eigs[idx].imag)] for idx in order
            ]

    # Part B: Inner residual history & cumulative inner iterations across outer steps
    print("[Exp2] Part B: Convergence traces on outlier & mode3...", flush=True)
    A_m3, x_m3, bh_m3, bl_m3 = generate_randsvd(n=n, kappa=kap, mode="mode3", seed=seed, device=device)
    shared_m3 = prepare_shared_preconditioner(A_m3, device=device, equil_mode="ruiz", block_size=128)

    traces = {}
    for label, sh, bh, bl, xt, rec, mrec in [
        ("outlier_mrec0", shared_out, bh_out, bl_out, x_out, False, 0),
        ("outlier_mrec10", shared_out, bh_out, bl_out, x_out, True, 10),
        ("outlier_mrec20", shared_out, bh_out, bl_out, x_out, True, 20),
        ("mode3_mrec0", shared_m3, bh_m3, bl_m3, x_m3, False, 0),
        ("mode3_mrec20", shared_m3, bh_m3, bl_m3, x_m3, True, 20),
    ]:
        res = solve_gmres_ir(
            sh, bh, bl, x_true=xt, lattice=LATTICE_IR5,
            enable_recycling=rec, m=60, m_rec=mrec, tau_in=1e-4, i_max=20,
            enable_bypass=False,
        )
        cum_iters = np.cumsum(res.inner_iters_per_outer).tolist()
        traces[label] = {
            "status": res.status,
            "outer_iters": res.outer_iters,
            "total_inner_iters": res.total_inner_iters,
            "inner_iters_per_outer": res.inner_iters_per_outer,
            "cumulative_inner_iters": cum_iters,
            "inner_res_histories": res.inner_res_histories,
        }

    payload = {
        "n": n,
        "kappa_2_target": kap,
        "seed": seed,
        "spectral_sweep": spectral_sweep,
        "eigenvalues_sample": deflated_eigs_store,
        "traces": traces,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[Exp2] Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    run_exp2(Path("experiments/results"))
