"""Task 1: Large-n dense scaling & 4-way profiling (t_equil, t_fp16_lu, t_dd_res, t_inner_krylov).

Evaluates n in {1024, 2048, 4096, 8192} at kappa_2(A) = 1e6 (outlier, k_out=10),
reporting both End-to-End Speedup and Inner-Solve Speedup for RGMRES-IR5 vs GMRES-IR5 & FP64 LU.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets import generate_randsvd
from src.precision import LATTICE_IR5, enforce_strict_ieee_fp32, get_device
from src.solvers import prepare_shared_preconditioner, solve_fp64_lu, solve_gmres_ir
from src.timing import benchmark_callable


def run_scaling_profile(out_dir: Path, seed: int = 42):
    enforce_strict_ieee_fp32()
    device = get_device()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp5_scaling_profile.json"

    records = []
    for n in [1024, 2048, 4096, 8192]:
        bs = 128 if n <= 4096 else 256
        trials = 3 if n <= 4096 else 2
        print(f"[Task1-Scaling] n={n}, kappa_2=1e6 (outlier), block_size={bs} ...", flush=True)
        A, x_true, b_hi, b_lo = generate_randsvd(
            n=n, kappa=1e6, mode="outlier", k_out=10, seed=seed, device=device
        )

        # Benchmark FP64 LU (cuSOLVER)
        b_lu = benchmark_callable(lambda: solve_fp64_lu(A, b_hi, x_true=x_true), device, warmup=1, trials=trials)

        # Warm up FP16 LU + DD kernel once, then time fresh shared preconditioner
        _ = prepare_shared_preconditioner(A, device=device, equil_mode="ruiz", block_size=bs)
        shared = prepare_shared_preconditioner(A, device=device, equil_mode="ruiz", block_size=bs)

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

        r_lu = b_lu["result"]
        r_ir5 = b_ir5["result"]
        r_rg = b_rg["result"]

        t_lu = b_lu["median_s"]
        t_ir5_e2e = shared["t_equil"] + shared["t_fact"] + b_ir5["median_s"]
        t_rg_e2e = shared["t_equil"] + shared["t_fact"] + b_rg["median_s"]

        t_ir5_inner = r_ir5.t_matvec + r_ir5.t_orth + r_ir5.t_rec
        t_rg_inner = r_rg.t_matvec + r_rg.t_orth + r_rg.t_rec

        rec = {
            "n": n,
            "kappa_2_target": 1e6,
            "block_size": bs,
            "t_equil_s": shared["t_equil"],
            "t_fp16_lu_s": shared["t_fact"],
            "fp64_lu": {
                "status": r_lu.status,
                "median_time_s": t_lu,
                "final_fwd_err": r_lu.final_fwd_err,
            },
            "gmres_ir5": {
                "status": r_ir5.status,
                "outer_iters": r_ir5.outer_iters,
                "total_inner_iters": r_ir5.total_inner_iters,
                "t_e2e_s": t_ir5_e2e,
                "t_dd_res_s": r_ir5.t_res,
                "t_inner_krylov_s": t_ir5_inner,
                "t_matvec_s": r_ir5.t_matvec,
                "t_orth_s": r_ir5.t_orth,
                "final_fwd_err": r_ir5.final_fwd_err,
            },
            "rgmres_ir5": {
                "status": r_rg.status,
                "outer_iters": r_rg.outer_iters,
                "total_inner_iters": r_rg.total_inner_iters,
                "t_e2e_s": t_rg_e2e,
                "t_dd_res_s": r_rg.t_res,
                "t_inner_krylov_s": t_rg_inner,
                "t_matvec_s": r_rg.t_matvec,
                "t_orth_s": r_rg.t_orth,
                "t_rec_s": r_rg.t_rec,
                "final_fwd_err": r_rg.final_fwd_err,
                "max_orth_loss": r_rg.max_orth_loss,
                "e2e_speedup_vs_fp64_lu": float(t_lu / t_rg_e2e) if t_rg_e2e > 0 else None,
                "e2e_speedup_vs_ir5": float(t_ir5_e2e / t_rg_e2e) if t_rg_e2e > 0 else None,
                "inner_speedup_vs_ir5": float(t_ir5_inner / t_rg_inner) if t_rg_inner > 0 else None,
                "iter_reduction_vs_ir5": float(r_ir5.total_inner_iters / r_rg.total_inner_iters) if r_rg.total_inner_iters > 0 else None,
            },
        }
        records.append(rec)
        out_path.write_text(json.dumps(records, indent=2))
        print(
            f"  n={n}: FP64_LU={t_lu:.3f}s | IR5_e2e={t_ir5_e2e:.3f}s (in={t_ir5_inner:.3f}s, {r_ir5.outer_iters}/{r_ir5.total_inner_iters}) | "
            f"RG_e2e={t_rg_e2e:.3f}s (in={t_rg_inner:.3f}s, {r_rg.outer_iters}/{r_rg.total_inner_iters}) | "
            f"DD_res={r_rg.t_res:.3f}s | FP16_LU={shared['t_fact']:.3f}s | "
            f"e2e_vs_LU={rec['rgmres_ir5']['e2e_speedup_vs_fp64_lu']:.2f}x | "
            f"inner_vs_IR5={rec['rgmres_ir5']['inner_speedup_vs_ir5']:.2f}x",
            flush=True,
        )

        del A, x_true, b_hi, b_lo, shared
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"[Task1-Scaling] Saved {len(records)} records to {out_path}", flush=True)


if __name__ == "__main__":
    run_scaling_profile(Path("experiments/results"))
