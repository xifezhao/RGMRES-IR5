"""Task 3: Non-normal spectral deflation diagnostics for Experiment 2.

For m_rec in {0, 5, 10, 15, 20, 30} on n=1024, kappa_2=1e6 (outlier):
- Top 15 smallest-magnitude eigenvalues |lambda_1| <= ... <= |lambda_15|
- Minimum singular value sigma_min((I - W W^T) A_tilde|_{W^perp})
- Outlier counts N_out(|lambda - 1| > 0.25) and N_out(|lambda| < 0.5)
- Outer step i=1 inner iterations k_in(m_rec) and effective Krylov contraction factor
  rho_eff = (||r^{(k)}|| / ||r^{(0)}||)^{1/k}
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


def run_exp2_diagnostics(out_dir: Path, seed: int = 42):
    enforce_strict_ieee_fp32()
    device = get_device()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp2_spectral_diagnostics.json"

    n = 1024
    kap = 1e6
    A, x_true, b_hi, b_lo = generate_randsvd(n=n, kappa=kap, mode="outlier", k_out=10, seed=seed, device=device)
    shared = prepare_shared_preconditioner(A, device=device, equil_mode="ruiz", block_size=128)
    lu = shared["lu"]
    A_s = shared["A_s_dense"]

    # Explicit A_tilde in FP64
    L64 = lu.L.to(torch.float64)
    U64 = lu.U.to(torch.float64)
    P_As = A_s[lu.piv, :] * lu.mu
    Y = torch.linalg.solve_triangular(L64, P_As, upper=False, unitriangular=True)
    A_tilde = torch.linalg.solve_triangular(U64, Y, upper=True, unitriangular=False)
    A_tilde_np = A_tilde.detach().cpu().numpy()

    op = PreconditionerOperator(A_s.to(torch.float32), lu, torch.float32)
    r_s0 = shared["eq"].d_r * b_hi
    r_s0 = (r_s0 / torch.linalg.norm(r_s0)).to(torch.float32)
    r_tilde0 = op.apply_prec(r_s0)

    diagnostics = []
    for m_rec in [0, 5, 10, 15, 20, 30]:
        print(f"[Task3-Exp2] Computing non-normal spectral diagnostics for m_rec={m_rec} ...", flush=True)
        # 1. Run full RGMRES-IR5 to get step i=1 residual history and k_in(m_rec)
        res = solve_gmres_ir(
            shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5,
            enable_recycling=(m_rec > 0), m=60, m_rec=m_rec, tau_in=1e-4, i_max=20,
            use_filter=False, use_guard=True, enable_bypass=False,
        )
        h1 = res.inner_res_histories[1] if len(res.inner_res_histories) > 1 else [1.0]
        k_in = res.inner_iters_per_outer[1] if len(res.inner_iters_per_outer) > 1 else 0
        # Effective per-iteration Krylov contraction factor at outer step i=1 (including initial projection)
        rho_eff_total = float((h1[-1] / 1.0) ** (1.0 / max(1, k_in))) if k_in > 0 else 0.0
        # Pure Arnoldi contraction factor after projection
        rho_eff_arn = float((h1[-1] / max(h1[0], 1e-30)) ** (1.0 / max(1, k_in))) if k_in > 0 else 0.0

        # 2. Extract W_{m_rec} at end of step i=0 and analyze deflated operator on W^perp
        if m_rec == 0:
            A_defl = A_tilde_np
            actual_dim = 0
        else:
            sub = RecycledSubspace()
            gcro_dr_solve(
                op=op, r_tilde=r_tilde0, subspace=sub, m=60, m_rec_target=m_rec,
                tol=1e-4, max_cycles=1, u_g_dtype=torch.float32, u_g_val=2.0**-24,
                enable_recycling=True, mgs_passes=2, use_filter=False, use_guard=True,
                outer_step=0, enable_bypass=False,
            )
            W_np = sub.W.to(torch.float64).detach().cpu().numpy()
            actual_dim = int(W_np.shape[1])
            Q_full, _ = np.linalg.qr(W_np, mode="complete")
            Q_perp = Q_full[:, actual_dim:]
            A_defl = Q_perp.T @ (A_tilde_np @ Q_perp)

        eigs = np.linalg.eigvals(A_defl)
        abs_eigs = np.sort(np.abs(eigs))
        svals = np.linalg.svd(A_defl, compute_uv=False)
        sigma_min = float(svals[-1])
        sigma_15 = [float(x) for x in svals[-15:][::-1]]

        n_out_025 = int(np.sum(np.abs(eigs - 1.0) > 0.25))
        n_out_050 = int(np.sum(np.abs(eigs) < 0.5))
        eps_cluster = float(np.max(np.abs(eigs - 1.0)))

        rec = {
            "m_rec_target": m_rec,
            "m_rec_retained": actual_dim,
            "n_out_dist_gt_025": n_out_025,
            "n_out_abs_lt_050": n_out_050,
            "eps_cluster_full": eps_cluster,
            "sigma_min": sigma_min,
            "smallest_15_abs_eigs": [float(x) for x in abs_eigs[:15]],
            "smallest_15_svals": sigma_15,
            "step1_init_proj_res": float(h1[0]),
            "step1_final_res": float(h1[-1]),
            "step1_inner_iters": int(k_in),
            "rho_eff_total": rho_eff_total,
            "rho_eff_arnoldi": rho_eff_arn,
            "total_inner_iters": int(res.total_inner_iters),
            "outer_iters": int(res.outer_iters),
        }
        diagnostics.append(rec)
        print(
            f"  m_rec={m_rec:2d} (retained={actual_dim:2d}): N_out(>0.25)={n_out_025:2d}, "
            f"sigma_min={sigma_min:.2e}, k_in(i=1)={k_in:2d}, rho_eff={rho_eff_total:.3f}, "
            f"init_proj={h1[0]:.3e}, total_in={res.total_inner_iters}",
            flush=True,
        )

    out_path.write_text(json.dumps(diagnostics, indent=2))
    print(f"[Task3-Exp2] Saved diagnostics to {out_path}", flush=True)


if __name__ == "__main__":
    run_exp2_diagnostics(Path("experiments/results"))
