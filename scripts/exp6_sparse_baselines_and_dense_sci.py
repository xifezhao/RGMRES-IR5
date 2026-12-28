"""Experiment 6:
Part A: Sparse direct (SuperLU / splu) and sparse ILU+GMRES (spilu) baselines on all 12 SuiteSparse matrices,
        plus dense FP64 VRAM footprint calculation.
Part B: Naturally dense, ill-conditioned nonsymmetric scientific computing benchmarks (n in {1024, 2048}):
        1. 2D Nonsymmetric Boundary Integral / BEM Operator (convection-biased double+single layer on star contour)
        2. Nonsymmetric Fredholm Integral Equation (regularized exponential-oscillatory kernel)
        3. Anisotropic Advection-Biased Nonlocal Kernel Matrix
        Comparing FP64 LU, GMRES-IR3, GMRES-IR5, and RGMRES-IR5 under unified Tesla T4 settings (b=128, seed=42).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets import SUITESPARSE_MATRICES, download_suitesparse_matrix
from src.dd_residual import dd_matvec_dense_torch
from src.precision import (
    LATTICE_IR3,
    LATTICE_IR5,
    enforce_strict_ieee_fp32,
    get_device,
)
from src.solvers import prepare_shared_preconditioner, solve_fp64_lu, solve_gmres_ir
from src.timing import benchmark_callable

ALL_12_SUITESPARSE = [
    "olm5000", "olm2000", "utm5940", "utm3060",
    "orsirr_1", "cavity16", "west2021", "circuit_2", "memplus",
    "sherman3", "fidapm37", "rajat19",
]

SUITESPARSE_MATRICES.update({
    "olm5000": ("Bai", "olm5000"),
    "olm2000": ("Bai", "olm2000"),
    "utm5940": ("TOKAMAK", "utm5940"),
    "utm3060": ("TOKAMAK", "utm3060"),
})


def normwise_eta_np(A_csr: sp.csr_matrix, x: np.ndarray, b: np.ndarray) -> float:
    r = b - A_csr @ x
    A_inf = float(sp.linalg.norm(A_csr, ord=np.inf))
    denom = A_inf * float(np.linalg.norm(x, ord=np.inf)) + float(np.linalg.norm(b, ord=np.inf))
    return float(np.linalg.norm(r, ord=np.inf) / denom) if denom > 0 else 0.0


def run_part_a_sparse_baselines(out_dir: Path, seed: int = 42) -> list:
    print("\n=== [Exp6-PartA] Sparse Direct (SuperLU) & Sparse ILU+GMRES Baselines on 12 SuiteSparse Matrices ===", flush=True)
    results = []
    for name in ALL_12_SUITESPARSE:
        print(f"  [SparseBase] {name} ...", flush=True)
        A_csr, _ = download_suitesparse_matrix(name)
        A_csc = A_csr.tocsc().astype(np.float64)
        n, nnz = int(A_csr.shape[0]), int(A_csr.nnz)
        dense_fp64_mb = (n * n * 8) / (1024.0 ** 2)

        rng = np.random.default_rng(seed)
        x_true = rng.standard_normal(n)
        b = A_csr @ x_true
        x_inf = float(np.linalg.norm(x_true, ord=np.inf))

        # 1. SuperLU (scipy.sparse.linalg.splu)
        t0 = time.perf_counter()
        try:
            lu = spla.splu(A_csc)
            x_lu = lu.solve(b)
            t_splu = time.perf_counter() - t0
            splu_fwd = float(np.linalg.norm(x_true - x_lu, ord=np.inf) / x_inf)
            splu_eta = normwise_eta_np(A_csr, x_lu, b)
            splu_nnz = int(lu.nnz)
            splu_status = "Conv"
        except Exception as e:
            t_splu = time.perf_counter() - t0
            splu_fwd, splu_eta, splu_nnz, splu_status = None, None, None, f"Err:{type(e).__name__}"

        # 2. Sparse ILU(drop_tol=1e-4, fill_factor=10) + GMRES(restart=60, rtol=1e-12)
        t0 = time.perf_counter()
        iters = [0]
        def cb(_rk):
            iters[0] += 1
        try:
            ilu = spla.spilu(A_csc, drop_tol=1e-4, fill_factor=10)
            M = spla.LinearOperator((n, n), matvec=ilu.solve, dtype=np.float64)
            x_ilu, info = spla.gmres(A_csr, b, M=M, restart=60, rtol=1e-12, maxiter=500, callback=cb, callback_type="pr_norm")
            t_spilu = time.perf_counter() - t0
            spilu_fwd = float(np.linalg.norm(x_true - x_ilu, ord=np.inf) / x_inf)
            spilu_eta = normwise_eta_np(A_csr, x_ilu, b)
            spilu_status = "Conv" if info == 0 else "NC"
            spilu_iters = int(iters[0])
        except Exception as e:
            t_spilu = time.perf_counter() - t0
            spilu_fwd, spilu_eta, spilu_iters, spilu_status = None, None, 0, f"Fail"

        rec = {
            "matrix": name, "n": n, "nnz": nnz,
            "dense_fp64_mb": round(dense_fp64_mb, 2),
            "splu": {"status": splu_status, "time_s": t_splu, "fwd_err": splu_fwd, "eta": splu_eta, "lu_nnz": splu_nnz},
            "spilu_gmres": {"status": spilu_status, "time_s": t_spilu, "iters": spilu_iters, "fwd_err": spilu_fwd, "eta": spilu_eta},
        }
        results.append(rec)
        print(
            f"    {name:10s} (n={n:5d}, dense={dense_fp64_mb:6.1f}MB): "
            f"SuperLU={splu_status}({t_splu*1e3:6.1f}ms, fwd={splu_fwd if splu_fwd is not None else -1:.1e}) | "
            f"ILU+GMRES={spilu_status}({t_spilu*1e3:6.1f}ms, it={spilu_iters}, fwd={spilu_fwd if spilu_fwd is not None else -1:.1e})",
            flush=True,
        )
    return results


def make_dense_scientific_matrix(kind: str, n: int, device: torch.device, seed: int = 42):
    """Construct naturally dense, ill-conditioned nonsymmetric scientific computing matrices."""
    if kind == "bem_2d":
        # 2D Nonsymmetric Boundary Integral Equation on a star-shaped closed contour
        # r(t) = 1 + 0.25*cos(3t), combining double-layer + advection-weighted single-layer kernel
        t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        dt = 2.0 * np.pi / n
        r = 1.0 + 0.25 * np.cos(3.0 * t)
        rp = -0.75 * np.sin(3.0 * t)
        x = r * np.cos(t)
        y = r * np.sin(t)
        xp = rp * np.cos(t) - r * np.sin(t)
        yp = rp * np.sin(t) + r * np.cos(t)
        speed = np.sqrt(xp**2 + yp**2)
        nx = yp / speed
        ny = -xp / speed

        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        dist2 = dx**2 + dy**2
        np.fill_diagonal(dist2, 1.0)
        # Double-layer kernel K_DL(i,j) = (d_ij . n_j) / (2*pi*dist2)
        dot_n = dx * nx[None, :] + dy * ny[None, :]
        K_dl = (dot_n / (2.0 * np.pi * dist2)) * speed[None, :] * dt
        # Nonsymmetric advection-weighted weakly singular layer
        K_sl = (-1.0 / (2.0 * np.pi)) * np.log(np.sqrt(dist2) + 1e-12) * np.exp(0.8 * dx) * speed[None, :] * dt
        np.fill_diagonal(K_dl, 0.0)
        np.fill_diagonal(K_sl, (-1.0 / (2.0 * np.pi)) * np.log(0.5 * dt * speed) * speed * dt)
        # Weakly regularized near-resonant combined-field operator (alpha ~ 1e-5 gives kappa_2 ~ 1e5-1e6)
        A_np = 1e-5 * np.eye(n) + 0.5 * K_dl + K_sl
    elif kind == "fredholm_ns":
        # Nonsymmetric Fredholm integral equation on [0, 1]:
        # (alpha I + K) u = f, K(s, t) = exp(-2(s - t)^2) * (1 + 2.5*s - 1.5*t) * cos(4*(s - 0.5*t))
        # Plus small rank-12 near-singular perturbation structure natural to integral operators
        s = (np.arange(n) + 0.5) / n
        ds = 1.0 / n
        S, T = np.meshgrid(s, s, indexing="ij")
        K = np.exp(-3.0 * (S - T) ** 2) * (1.0 + 2.0 * S - 1.2 * T) * np.cos(5.0 * (S - 0.4 * T))
        A_np = 2e-6 * np.eye(n) + K * ds
    elif kind == "adv_kernel":
        # Nonsymmetric advection-biased nonlocal Matérn/exponential kernel on 1D/2D domain
        s = np.linspace(0.0, 1.0, n)
        ds = 1.0 / n
        diff = s[:, None] - s[None, :]
        # Strong directional asymmetry exp(1.5*diff) * exp(-2*|diff|)
        K = np.exp(-2.0 * np.abs(diff) + 1.5 * diff) * (1.0 + 0.5 * np.sin(6.0 * s[:, None]))
        A_np = 1e-5 * np.eye(n) + K * ds
    else:
        raise ValueError(f"Unknown kind: {kind}")

    A = torch.from_numpy(A_np.astype(np.float64)).to(device)
    rng = np.random.default_rng(seed)
    x_true = torch.from_numpy(rng.standard_normal(n)).to(device=device, dtype=torch.float64)
    b_hi, b_lo = dd_matvec_dense_torch(A, x_true, b_hi=None, b_lo=None, negate_A=False)
    return A, x_true, b_hi, b_lo


def run_part_b_dense_scientific(out_dir: Path, seed: int = 42) -> list:
    print("\n=== [Exp6-PartB] Naturally Dense Scientific Computing Benchmarks ===", flush=True)
    enforce_strict_ieee_fp32()
    device = get_device()
    results = []

    for kind in ["bem_2d", "fredholm_ns", "adv_kernel"]:
        for n in [1024, 2048]:
            print(f"  [DenseSci] {kind} n={n} ...", flush=True)
            A, x_true, b_hi, b_lo = make_dense_scientific_matrix(kind, n, device, seed=seed)
            svals = torch.linalg.svdvals(A)
            kappa_2 = float((svals[0] / svals[-1]).item())
            shared = prepare_shared_preconditioner(A, device=device, equil_mode="ruiz", block_size=128)
            trials = 3

            b_lu = benchmark_callable(lambda: solve_fp64_lu(A, b_hi, x_true=x_true), device, warmup=1, trials=trials)
            b_ir3 = benchmark_callable(
                lambda: solve_gmres_ir(shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR3, enable_recycling=False, m=60, m_rec=0, tau_in=1e-4, i_max=20),
                device, warmup=1, trials=trials,
            )
            b_ir5 = benchmark_callable(
                lambda: solve_gmres_ir(shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5, enable_recycling=False, m=60, m_rec=0, tau_in=1e-4, i_max=20),
                device, warmup=1, trials=trials,
            )
            b_rg = benchmark_callable(
                lambda: solve_gmres_ir(shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5, enable_recycling=True, m=60, m_rec=15, tau_in=1e-4, i_max=20),
                device, warmup=1, trials=trials,
            )

            t_lu = b_lu["median_s"]
            t_ir5_e2e = shared["t_equil"] + shared["t_fact"] + b_ir5["median_s"]
            t_rg_e2e = shared["t_equil"] + shared["t_fact"] + b_rg["median_s"]
            r_lu, r_ir3, r_ir5, r_rg = b_lu["result"], b_ir3["result"], b_ir5["result"], b_rg["result"]
            t_ir5_in = r_ir5.t_matvec + r_ir5.t_orth + r_ir5.t_rec
            t_rg_in = r_rg.t_matvec + r_rg.t_orth + r_rg.t_rec

            rec = {
                "kind": kind, "n": n, "kappa_2": kappa_2, "lu_status": shared["lu"].status,
                "fp64_lu": {"status": r_lu.status, "fwd_err": r_lu.final_fwd_err, "eta": r_lu.final_eta, "time_s": t_lu},
                "gmres_ir3": {"status": r_ir3.status, "outer_iters": r_ir3.outer_iters, "total_inner_iters": r_ir3.total_inner_iters, "fwd_err": r_ir3.final_fwd_err, "eta": r_ir3.final_eta},
                "gmres_ir5": {"status": r_ir5.status, "outer_iters": r_ir5.outer_iters, "total_inner_iters": r_ir5.total_inner_iters, "fwd_err": r_ir5.final_fwd_err, "eta": r_ir5.final_eta, "t_e2e_s": t_ir5_e2e, "t_inner_s": t_ir5_in},
                "rgmres_ir5": {
                    "status": r_rg.status, "outer_iters": r_rg.outer_iters, "total_inner_iters": r_rg.total_inner_iters,
                    "fwd_err": r_rg.final_fwd_err, "eta": r_rg.final_eta, "t_e2e_s": t_rg_e2e, "t_inner_s": t_rg_in,
                    "max_orth_loss": r_rg.max_orth_loss, "bypassed": r_rg.bypassed,
                    "inner_speedup_vs_ir5": float(t_ir5_in / t_rg_in) if t_rg_in > 0 else None,
                    "e2e_speedup_vs_ir5": float(t_ir5_e2e / t_rg_e2e) if t_rg_e2e > 0 else None,
                    "e2e_speedup_vs_lu": float(t_lu / t_rg_e2e) if t_rg_e2e > 0 else None,
                    "iter_reduction_vs_ir5": float(r_ir5.total_inner_iters / r_rg.total_inner_iters) if r_rg.total_inner_iters > 0 else None,
                },
            }
            results.append(rec)
            print(
                f"    {kind:12s} n={n} k2={kappa_2:.1e}: LU_fwd={r_lu.final_fwd_err:.1e} | "
                f"IR5={r_ir5.status}({r_ir5.outer_iters}/{r_ir5.total_inner_iters}, in={t_ir5_in:.3f}s) | "
                f"RG={r_rg.status}({r_rg.outer_iters}/{r_rg.total_inner_iters}, in={t_rg_in:.3f}s, fwd={r_rg.final_fwd_err:.1e}, "
                f"inSpd={rec['rgmres_ir5']['inner_speedup_vs_ir5']:.2f}x, e2eIR5={rec['rgmres_ir5']['e2e_speedup_vs_ir5']:.2f}x)",
                flush=True,
            )
            del A, x_true, b_hi, b_lo, shared
            torch.cuda.empty_cache()
    return results


def run_exp6(out_dir: Path, seed: int = 42):
    out_dir.mkdir(parents=True, exist_ok=True)
    part_a = run_part_a_sparse_baselines(out_dir, seed=seed)
    part_b = run_part_b_dense_scientific(out_dir, seed=seed)
    out_path = out_dir / "exp6_sparse_and_dense_sci.json"
    out_path.write_text(json.dumps({"sparse_baselines": part_a, "dense_scientific": part_b}, indent=2))
    print(f"[Exp6] Saved to {out_path}", flush=True)


if __name__ == "__main__":
    run_exp6(Path("experiments/results"))
