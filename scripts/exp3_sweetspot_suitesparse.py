"""Task 2: Screen and benchmark 'Sweet-Spot' nonsymmetric SuiteSparse matrices.

Criteria:
- Equilibrated FP16 LU succeeds (lu_status == 'OK')
- GMRES-IR5 converges with multi-step refinement (N_outer >= 4) and substantial inner work
  (no bypass in RGMRES-IR5, testing real GCRO-DR recycling gains & FP32 orthogonality).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.datasets import download_suitesparse_matrix
from src.dd_residual import dd_residual_csr_torch
from src.equilibration import apply_equilibration_csr, compute_equilibration
from src.precision import LATTICE_IR5, enforce_strict_ieee_fp32, get_device
from src.solvers import prepare_shared_preconditioner, solve_fp64_lu, solve_gmres_ir
from src.timing import benchmark_callable
from exp3_suitesparse import estimate_kappa_inf_sparse


CANDIDATES = [
    "sherman2",
    "cavity26",
    "cavity10",
    "saylr4",
    "orsreg_1",
    "watt_2",
    "dw8192",
    "olm5000",
    "cryg2500",
    "cryg10000",
    "rdb3200l",
    "ex31",
    "ex36",
    "ex40",
    "ex19",
    "goodwin",
    "raefsky2",
    "bayer02",
    "bayer10",
]


def run_sweetspot_screening(out_dir: Path, seed: int = 42):
    enforce_strict_ieee_fp32()
    device = get_device()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp3_sweetspot.json"

    rng = np.random.default_rng(seed)
    screened = []

    for name in CANDIDATES:
        print(f"[Task2-Screen] Probing {name} ...", flush=True)
        try:
            A_csr, _ = download_suitesparse_matrix(name)
        except Exception as e:
            print(f"  download failed for {name}: {e}", flush=True)
            continue

        n = int(A_csr.shape[0])
        nnz = int(A_csr.nnz)
        if n > 20000:
            print(f"  skipping {name} (n={n} > 20000)", flush=True)
            continue

        x_true = torch.from_numpy(rng.standard_normal(n)).to(device=device, dtype=torch.float64)
        indptr_t = torch.from_numpy(A_csr.indptr.astype(np.int64)).to(device)
        indices_t = torch.from_numpy(A_csr.indices.astype(np.int64)).to(device)
        data_t = torch.from_numpy(A_csr.data.astype(np.float64)).to(device)
        zeros_t = torch.zeros(n, dtype=torch.float64, device=device)
        b_hi, b_lo = dd_residual_csr_torch(indptr_t, indices_t, -data_t, x_true, zeros_t, None)

        shared = prepare_shared_preconditioner(
            A_csr, device=device, equil_mode="ruiz", theta_shift=0.1, block_size=128
        )
        if shared["lu"].status != "OK":
            print(f"  {name} (n={n}): LU {shared['lu'].status}", flush=True)
            del shared
            torch.cuda.empty_cache()
            continue

        r_ir5_probe = solve_gmres_ir(
            shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5,
            enable_recycling=False, m=60, m_rec=0, tau_in=1e-4, i_max=20,
        )
        r_rg_probe = solve_gmres_ir(
            shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5,
            enable_recycling=True, m=60, m_rec=15, tau_in=1e-4, i_max=20,
        )
        print(
            f"  {name} (n={n}, nnz={nnz}): IR5={r_ir5_probe.status}({r_ir5_probe.outer_iters}/{r_ir5_probe.total_inner_iters}) | "
            f"RG={r_rg_probe.status}({r_rg_probe.outer_iters}/{r_rg_probe.total_inner_iters}, bypass={r_rg_probe.bypassed})",
            flush=True,
        )

        is_sweet = (
            r_ir5_probe.status == "Conv"
            and r_rg_probe.status == "Conv"
            and r_ir5_probe.outer_iters >= 4
            and not r_rg_probe.bypassed
            and r_ir5_probe.total_inner_iters >= 60
        )

        if is_sweet:
            print(f"  >>> SWEET-SPOT HIT: {name}! Running full timed benchmark...", flush=True)
            kappa_A = estimate_kappa_inf_sparse(A_csr)
            eq_tmp = compute_equilibration(A_csr, device=device, mode="ruiz", theta_shift=0.1)
            A_s_csr = apply_equilibration_csr(A_csr, eq_tmp)
            kappa_As = estimate_kappa_inf_sparse(A_s_csr)
            eq_ratio = float(kappa_A / kappa_As) if (np.isfinite(kappa_A) and np.isfinite(kappa_As) and kappa_As > 0) else None

            trials = 3 if n <= 6000 else 2
            A_dense = torch.from_numpy(A_csr.toarray()).to(device=device, dtype=torch.float64)
            b_lu = benchmark_callable(lambda: solve_fp64_lu(A_dense, b_hi, x_true=x_true), device, warmup=1, trials=trials)
            del A_dense
            torch.cuda.empty_cache()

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
            t_ir5_e2e = shared["t_equil"] + shared["t_fact"] + b_ir5["median_s"]
            t_rg_e2e = shared["t_equil"] + shared["t_fact"] + b_rg["median_s"]
            r_lu, r_ir5, r_rg = b_lu["result"], b_ir5["result"], b_rg["result"]
            t_ir5_in = r_ir5.t_matvec + r_ir5.t_orth + r_ir5.t_rec
            t_rg_in = r_rg.t_matvec + r_rg.t_orth + r_rg.t_rec

            rec = {
                "matrix": name,
                "n": n,
                "nnz": nnz,
                "kappa_inf_A": kappa_A,
                "kappa_inf_As": kappa_As,
                "equil_ratio": eq_ratio,
                "lu_status": "OK",
                "t_equil_s": shared["t_equil"],
                "t_fp16_lu_s": shared["t_fact"],
                "fp64_lu": {"status": r_lu.status, "final_eta": r_lu.final_eta, "final_fwd_err": r_lu.final_fwd_err, "median_time_s": t_lu},
                "gmres_ir5": {
                    "status": r_ir5.status, "outer_iters": r_ir5.outer_iters, "total_inner_iters": r_ir5.total_inner_iters,
                    "final_eta": r_ir5.final_eta, "final_fwd_err": r_ir5.final_fwd_err,
                    "median_time_s": t_ir5_e2e, "t_dd_res_s": r_ir5.t_res, "t_inner_krylov_s": t_ir5_in,
                },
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
            }
            screened.append(rec)
            out_path.write_text(json.dumps(screened, indent=2))
            if len(screened) >= 4:
                print("[Task2-Screen] Collected 4 sweet-spot SuiteSparse matrices; stopping search.", flush=True)
                break

        del shared, x_true, b_hi, b_lo
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"[Task2-Screen] Saved {len(screened)} sweet-spot matrices to {out_path}", flush=True)


if __name__ == "__main__":
    run_sweetspot_screening(Path("experiments/results"))
