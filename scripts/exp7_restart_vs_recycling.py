"""Experiment 7: Larger Restart Length m vs. Cross-Step Krylov Subspace Recycling.

Compares non-recycled GMRES-IR5 with m in {60, 100, 150} against RGMRES-IR5 (m=60, m_rec=15)
on:
  1. Synthetic n=1024, kappa_2=1e6 (outlier, b=128, seed=42)
  2. Naturally dense 2D BEM / Fredholm integral equation (n=1024, b=128, seed=42)
Reports: outer/total inner iterations, inner Krylov time, end-to-end time, and FP32 Krylov workspace memory (KB).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.datasets import generate_randsvd
from src.precision import LATTICE_IR5, enforce_strict_ieee_fp32, get_device
from src.solvers import prepare_shared_preconditioner, solve_gmres_ir
from src.timing import benchmark_callable
from exp6_sparse_baselines_and_dense_sci import make_dense_scientific_matrix


def run_exp7(out_dir: Path, seed: int = 42):
    print("\n=== [Exp7] Larger Restart Length m in {60, 100, 150} vs. RGMRES-IR5 (m=60, m_rec=15) ===", flush=True)
    enforce_strict_ieee_fp32()
    device = get_device()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp7_restart_vs_recycling.json"

    benchmarks = [
        ("randsvd_outlier_1024", 1024),
        ("bem_2d_1024", 1024),
        ("fredholm_ns_1024", 1024),
    ]
    records = []

    for bname, n in benchmarks:
        if bname == "randsvd_outlier_1024":
            A, x_true, b_hi, b_lo = generate_randsvd(n=n, kappa=1e6, mode="outlier", k_out=10, seed=seed, device=device)
        elif bname == "bem_2d_1024":
            A, x_true, b_hi, b_lo = make_dense_scientific_matrix("bem_2d", n, device, seed=seed)
        else:
            A, x_true, b_hi, b_lo = make_dense_scientific_matrix("fredholm_ns", n, device, seed=seed)

        shared = prepare_shared_preconditioner(A, device=device, equil_mode="ruiz", block_size=128)
        rows = []
        for label, enable_rec, m, m_rec in [
            ("GMRES-IR5 (m=60)", False, 60, 0),
            ("GMRES-IR5 (m=100)", False, 100, 0),
            ("GMRES-IR5 (m=150)", False, 150, 0),
            ("RGMRES-IR5 (m=60, m_rec=15)", True, 60, 15),
        ]:
            bench = benchmark_callable(
                lambda er=enable_rec, mm=m, mr=m_rec: solve_gmres_ir(
                    shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5,
                    enable_recycling=er, m=mm, m_rec=mr, tau_in=1e-4, i_max=20,
                ),
                device, warmup=1, trials=3,
            )
            r = bench["result"]
            t_in = r.t_matvec + r.t_orth + r.t_rec
            t_e2e = shared["t_equil"] + shared["t_fact"] + bench["median_s"]
            # FP32 Krylov workspace bytes: 4 * (m + m_rec + 1) * n
            ws_kb = 4.0 * (m + m_rec + 1) * n / 1024.0
            row = {
                "method": label, "m": m, "m_rec": m_rec, "status": r.status,
                "outer_iters": r.outer_iters, "total_inner_iters": r.total_inner_iters,
                "t_inner_s": t_in, "t_e2e_s": t_e2e, "workspace_kb": ws_kb,
                "final_fwd_err": r.final_fwd_err,
            }
            rows.append(row)
            print(
                f"  [{bname}] {label:28s}: {r.status} {r.outer_iters:2d}/{r.total_inner_iters:3d} | "
                f"t_in={t_in:.3f}s | t_e2e={t_e2e:.3f}s | ws={ws_kb:.1f}KB | fwd={r.final_fwd_err:.1e}",
                flush=True,
            )
        records.append({"benchmark": bname, "n": n, "runs": rows})
        del A, x_true, b_hi, b_lo, shared
        torch.cuda.empty_cache()

    out_path.write_text(json.dumps(records, indent=2))
    print(f"[Exp7] Saved to {out_path}", flush=True)


if __name__ == "__main__":
    run_exp7(Path("experiments/results"))
