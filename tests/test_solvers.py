"""Unit tests verifying precision contracts, DD residual accuracy, equilibration, and solver parity."""

from __future__ import annotations

import sys
from pathlib import Path
import mpmath as mp
import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dd_residual import dd_matvec_dense_torch, dd_residual_csr_torch
from src.equilibration import compute_equilibration, round_to_power_of_two
from src.precision import (
    LATTICE_IR3,
    LATTICE_IR5,
    LATTICE_IR5_FP64RES,
    enforce_strict_ieee_fp32,
    get_device,
)
from src.datasets import generate_randsvd
from src.solvers import prepare_shared_preconditioner, solve_fp64_lu, solve_gmres_ir


def test_tf32_disabled():
    status = enforce_strict_ieee_fp32()
    assert status["cuda_matmul_allow_tf32"] is False
    assert status["cudnn_allow_tf32"] is False


def test_power_of_two_equilibration():
    rng = np.random.default_rng(123)
    A = rng.standard_normal((32, 32)) * np.logspace(-6, 6, 32)[:, None]
    device = get_device()
    eq = compute_equilibration(A, device=device, mode="ruiz", theta_shift=0.1)
    for vec in (eq.d_r.cpu().numpy(), eq.d_c.cpu().numpy()):
        log2_vals = np.log2(vec)
        assert np.allclose(log2_vals, np.round(log2_vals), atol=0.0, rtol=0.0), "Not exact power of 2!"
    assert np.log2(eq.mu).is_integer(), "Range shift mu must be exact power of 2!"


def test_dd_residual_accuracy_vs_mpmath():
    """Verify Double-Double residual matches 50-digit mpmath to ~1e-30..1e-31 on dense & CSR."""
    mp.mp.dps = 50
    device = get_device()
    rng = np.random.default_rng(7)
    n = 32
    A_np = rng.standard_normal((n, n))
    x_np = rng.standard_normal(n)
    # Perturb x by 1e-14 to trigger catastrophic cancellation in FP64
    x_hat_np = x_np + 1e-14 * rng.standard_normal(n)

    # Exact b = A x_true in mpmath, rounded to DD (b_hi, b_lo)
    b_hi_np = np.zeros(n, dtype=np.float64)
    b_lo_np = np.zeros(n, dtype=np.float64)
    r_exact = np.zeros(n, dtype=object)
    for i in range(n):
        s_b = mp.fsum(mp.mpf(float(A_np[i, j])) * mp.mpf(float(x_np[j])) for j in range(n))
        bh = float(s_b)
        bl = float(s_b - mp.mpf(bh))
        b_hi_np[i] = bh
        b_lo_np[i] = bl
        s_r = mp.mpf(bh) + mp.mpf(bl) - mp.fsum(
            mp.mpf(float(A_np[i, j])) * mp.mpf(float(x_hat_np[j])) for j in range(n)
        )
        r_exact[i] = s_r

    A_t = torch.from_numpy(A_np).to(device=device, dtype=torch.float64)
    x_t = torch.from_numpy(x_hat_np).to(device=device, dtype=torch.float64)
    bh_t = torch.from_numpy(b_hi_np).to(device=device, dtype=torch.float64)
    bl_t = torch.from_numpy(b_lo_np).to(device=device, dtype=torch.float64)

    denom_norm = float(np.linalg.norm(A_np, ord=np.inf) * np.linalg.norm(x_hat_np, ord=np.inf) + np.linalg.norm(b_hi_np, ord=np.inf))

    r_hi_d, r_lo_d = dd_matvec_dense_torch(A_t, x_t, b_hi=bh_t, b_lo=bl_t, negate_A=True)
    r_dd_dense = [mp.mpf(float(h)) + mp.mpf(float(l)) for h, l in zip(r_hi_d.cpu(), r_lo_d.cpu())]
    abs_err_dense = float(max(abs(a - b) for a, b in zip(r_dd_dense, r_exact)))
    norm_err_dense = abs_err_dense / denom_norm
    rel_err_dense = abs_err_dense / float(max(abs(b) for b in r_exact))
    assert norm_err_dense < 1e-30, f"Dense DD normalized residual error too large: {norm_err_dense}"
    assert rel_err_dense < 1e-16, f"Dense DD relative residual error too large: {rel_err_dense}"

    # CSR sparse test
    A_csr = sp.csr_matrix(A_np)
    r_hi_s, r_lo_s = dd_residual_csr_torch(
        torch.from_numpy(A_csr.indptr.astype(np.int64)).to(device),
        torch.from_numpy(A_csr.indices.astype(np.int64)).to(device),
        torch.from_numpy(A_csr.data.astype(np.float64)).to(device),
        x_t,
        bh_t,
        bl_t,
    )
    r_dd_csr = [mp.mpf(float(h)) + mp.mpf(float(l)) for h, l in zip(r_hi_s.cpu(), r_lo_s.cpu())]
    abs_err_csr = float(max(abs(a - b) for a, b in zip(r_dd_csr, r_exact)))
    norm_err_csr = abs_err_csr / denom_norm
    rel_err_csr = abs_err_csr / float(max(abs(b) for b in r_exact))
    assert norm_err_csr < 1e-30, f"CSR DD normalized residual error too large: {norm_err_csr}"
    assert rel_err_csr < 1e-16, f"CSR DD relative residual error too large: {rel_err_csr}"
    print(f"DD Dense norm_err={norm_err_dense:.2e}, rel_err={rel_err_dense:.2e}; CSR norm_err={norm_err_csr:.2e}")


def test_small_ill_conditioned_solvers_and_orthogonality():
    """Verify RGMRES-IR5 achieves full FP64 forward accuracy (~1e-15) & O(u_g) orthogonality."""
    enforce_strict_ieee_fp32()
    device = get_device()
    A, x_true, b_hi, b_lo = generate_randsvd(n=128, kappa=1e6, mode="outlier", k_out=6, seed=42, device=device)

    shared = prepare_shared_preconditioner(A, device=device, equil_mode="ruiz", block_size=32)
    assert shared["lu"].status == "OK"

    res_rg = solve_gmres_ir(
        shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5,
        enable_recycling=True, m=40, m_rec=10, tau_in=1e-4, i_max=20,
    )
    res_ir5 = solve_gmres_ir(
        shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5,
        enable_recycling=False, m=40, m_rec=0, tau_in=1e-4, i_max=20,
    )
    res_fp64res = solve_gmres_ir(
        shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5_FP64RES,
        enable_recycling=True, m=40, m_rec=10, tau_in=1e-4, i_max=20,
    )
    res_lu = solve_fp64_lu(A, b_hi, x_true=x_true)

    assert res_rg.status == "Conv"
    assert res_ir5.status == "Conv"
    assert res_rg.final_fwd_err < 1e-13, f"DD RGMRES-IR5 fwd err too high: {res_rg.final_fwd_err}"
    assert res_rg.final_fwd_err < res_fp64res.final_fwd_err * 1e-3, (
        f"DD ({res_rg.final_fwd_err}) should dramatically beat FP64 res ({res_fp64res.final_fwd_err})"
    )
    assert res_rg.max_orth_loss < 1e-5, f"FP32 orthogonality loss too large: {res_rg.max_orth_loss}"
    assert res_lu.status == "Conv"


if __name__ == "__main__":
    test_tf32_disabled()
    test_power_of_two_equilibration()
    test_dd_residual_accuracy_vs_mpmath()
    test_small_ill_conditioned_solvers_and_orthogonality()
    print("ALL UNIT TESTS PASSED!")
