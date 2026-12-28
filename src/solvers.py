"""Unified solver interfaces sharing identical equilibrated FP16 LU and DD residual kernels.

Solvers:
- solve_fp64_lu: Standard IEEE FP64 LU with partial pivoting (1.0x reference).
- solve_gmres_ir: Unified implementation of GMRES-IR3, GMRES-IR5, RGMRES-IR5,
  and FP64-residual ablation, guaranteeing identical (L_hat, U_hat) and DD kernels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
import scipy.sparse as sp
import torch

from .dd_residual import dd_residual
from .equilibration import (
    EquilibrationResult,
    apply_equilibration_csr,
    apply_equilibration_dense,
    compute_equilibration,
)
from .fp16_lu import FP16LUFactor, PreconditionerOperator, fp16_lu_factor
from .gcro_dr import RecycledSubspace, gcro_dr_solve
from .precision import LATTICE_IR5, PrecisionLattice
from .timing import sync_time


@dataclass
class SolverResult:
    x: Optional[torch.Tensor]
    status: str  # 'Conv', 'NC', 'Ovf.', 'Sing.'
    outer_iters: int = 0
    total_inner_iters: int = 0
    inner_iters_per_outer: List[int] = field(default_factory=list)
    inner_res_histories: List[List[float]] = field(default_factory=list)
    final_eta: float = float("inf")
    final_fwd_err: Optional[float] = None
    total_time: float = 0.0
    t_equil: float = 0.0
    t_fact: float = 0.0
    t_res: float = 0.0
    t_matvec: float = 0.0
    t_orth: float = 0.0
    t_rec: float = 0.0
    max_kappa_Rr: float = 1.0
    max_orth_loss: float = 0.0
    guard_triggered: int = 0
    bypassed: bool = False


def normwise_backward_error(
    r_hi: torch.Tensor,
    A_inf_norm: float,
    x: torch.Tensor,
    b_inf_norm: float,
) -> float:
    r_inf = float(torch.max(torch.abs(r_hi)).item())
    x_inf = float(torch.max(torch.abs(x)).item())
    denom = A_inf_norm * x_inf + b_inf_norm
    if denom == 0.0:
        return 0.0
    return r_inf / denom


def solve_fp64_lu(
    A_dense: torch.Tensor,
    b: torch.Tensor,
    x_true: Optional[torch.Tensor] = None,
) -> SolverResult:
    """Direct IEEE FP64 LU solve via cuSOLVER/LAPACK on target device."""
    device = A_dense.device
    t0 = sync_time(device)
    LU, pivots = torch.linalg.lu_factor(A_dense)
    x = torch.linalg.lu_solve(LU, pivots, b.unsqueeze(1)).squeeze(1)
    t_total = sync_time(device) - t0

    A_inf = float(torch.linalg.norm(A_dense, ord=float("inf")).item())
    b_inf = float(torch.max(torch.abs(b)).item())
    r_hi, _ = dd_residual(A_dense, x, b, precision="dd")
    eta = normwise_backward_error(r_hi, A_inf, x, b_inf)
    fwd = None
    if x_true is not None:
        fwd = float(
            torch.max(torch.abs(x_true - x)).item() / torch.max(torch.abs(x_true)).item()
        )
    status = "Conv" if torch.isfinite(x).all() else "NC"
    return SolverResult(
        x=x,
        status=status,
        outer_iters=0,
        total_inner_iters=0,
        final_eta=eta,
        final_fwd_err=fwd,
        total_time=t_total,
        t_fact=t_total,
    )


def prepare_shared_preconditioner(
    A_dense_or_sp,
    device: torch.device,
    equil_mode: str = "ruiz",
    theta_shift: float = 0.0,
    block_size: int = 64,
) -> Dict[str, object]:
    """Compute equilibration and FP16 LU once so all mixed-precision baselines share identical factors."""
    is_sparse = sp.issparse(A_dense_or_sp)

    t0 = sync_time(device)
    eq = compute_equilibration(A_dense_or_sp, device=device, mode=equil_mode, theta_shift=theta_shift)
    if is_sparse:
        A_sp_csr = A_dense_or_sp.tocsr().astype(np.float64)
        A_s_sp = apply_equilibration_csr(A_sp_csr, eq)
        A_s_dense = torch.from_numpy(A_s_sp.toarray()).to(device=device, dtype=torch.float64)
        A_inf_norm = float(sp.linalg.norm(A_sp_csr, ord=np.inf))
        A_res_handle = (
            torch.from_numpy(A_sp_csr.indptr.astype(np.int64)).to(device),
            torch.from_numpy(A_sp_csr.indices.astype(np.int64)).to(device),
            torch.from_numpy(A_sp_csr.data.astype(np.float64)).to(device),
        )
    else:
        A_dense = A_dense_or_sp.to(device=device, dtype=torch.float64)
        A_s_dense = apply_equilibration_dense(A_dense, eq)
        A_s_sp = None
        A_inf_norm = float(torch.linalg.norm(A_dense, ord=float("inf")).item())
        A_res_handle = A_dense
    t_equil = sync_time(device) - t0

    t1 = sync_time(device)
    lu = fp16_lu_factor(A_s_dense, mu=eq.mu, block_size=block_size)
    t_fact = sync_time(device) - t1

    return {
        "eq": eq,
        "lu": lu,
        "A_s_dense": A_s_dense,
        "A_s_sp": A_s_sp,
        "A_res_handle": A_res_handle,
        "A_inf_norm": A_inf_norm,
        "t_equil": t_equil,
        "t_fact": t_fact,
    }


def solve_gmres_ir(
    shared: Dict[str, object],
    b_hi: torch.Tensor,
    b_lo: Optional[torch.Tensor] = None,
    x_true: Optional[torch.Tensor] = None,
    lattice: PrecisionLattice = LATTICE_IR5,
    enable_recycling: bool = True,
    m: int = 60,
    m_rec: int = 15,
    tau_in: float = 1e-4,
    tau_out: Optional[float] = None,
    i_max: int = 20,
    max_inner_cycles: int = 5,
    mgs_passes: int = 2,
    theta_cut: float = 0.5,
    use_filter: bool = True,
    use_guard: bool = True,
    enable_bypass: bool = True,
) -> SolverResult:
    """Run Algorithm 1 (RGMRES-IR5 / GMRES-IR5 / GMRES-IR3) using shared FP16 LU factors."""
    eq: EquilibrationResult = shared["eq"]
    lu: FP16LUFactor = shared["lu"]
    A_s_dense: torch.Tensor = shared["A_s_dense"]
    A_s_sp = shared["A_s_sp"]
    A_res_handle = shared["A_res_handle"]
    A_inf_norm: float = shared["A_inf_norm"]

    n = b_hi.shape[0]
    device = b_hi.device
    if tau_out is None:
        tau_out = n * lattice.u

    res = SolverResult(
        x=None,
        status=lu.status,
        t_equil=float(shared["t_equil"]),
        t_fact=float(shared["t_fact"]),
    )

    if lu.status != "OK":
        res.total_time = res.t_equil + res.t_fact
        return res

    t_loop_start = sync_time(device)

    # Build A_s in precision u_p (use CSR sparse for sparse SuiteSparse matrices to reflect real SpMV)
    if A_s_sp is not None:
        A_s_up = torch.sparse_csr_tensor(
            torch.from_numpy(A_s_sp.indptr.astype(np.int64)).to(device),
            torch.from_numpy(A_s_sp.indices.astype(np.int64)).to(device),
            torch.from_numpy(A_s_sp.data).to(device=device, dtype=lattice.torch_u_p),
            size=(n, n),
            dtype=lattice.torch_u_p,
            device=device,
        )
    else:
        A_s_up = A_s_dense.to(lattice.torch_u_p)

    op = PreconditionerOperator(A_s_up, lu, lattice.torch_u_p)
    b_inf_norm = float(torch.max(torch.abs(b_hi)).item())

    # Step 3: Initial guess x_0 = D_C U^{-1} L^{-1} (P D_R b)
    r_s0 = eq.d_r * b_hi
    x_s0 = op.apply_prec(r_s0).to(torch.float64)
    x = eq.d_c * x_s0
    if not torch.isfinite(x).all():
        x = torch.zeros(n, dtype=torch.float64, device=device)

    subspace = RecycledSubspace()
    converged = False
    prev_step_rel = float("inf")

    for i in range(i_max):
        # Step 6: Evaluate unscaled residual r_i = b - A x_i in precision u_r
        t0 = sync_time(device)
        r_hi, r_lo = dd_residual(A_res_handle, x, b_hi, b_lo, precision=lattice.u_r_name)
        res.t_res += sync_time(device) - t0

        eta = normwise_backward_error(r_hi, A_inf_norm, x, b_inf_norm)
        res.final_eta = eta
        if not np.isfinite(eta):
            res.status = "NC"
            break
        # Converge when backward error <= tau_out AND (if DD residual is active, update has also stabilized)
        if eta <= tau_out and (lattice.u_r_name != "dd" or prev_step_rel <= 10.0 * lattice.u or i == 0 and eta <= lattice.u):
            converged = True
            res.status = "Conv"
            break

        # Step 11: Power-of-two scale r_{s,i} = D_R r_i and normalize in FP64 before downcasting to u_p
        r_s = eq.d_r * r_hi
        beta_i = float(torch.linalg.norm(r_s).item())
        if beta_i == 0.0 or not np.isfinite(beta_i):
            converged = (eta <= tau_out)
            res.status = "Conv" if converged else "NC"
            break

        r_s_hat = (r_s / beta_i).to(lattice.torch_u_p)

        # Step 12: Apply preconditioner r_tilde = U^{-1} L^{-1} (P r_s_hat) in u_p
        t0 = sync_time(device)
        r_tilde = op.apply_prec(r_s_hat)
        res.t_matvec += sync_time(device) - t0

        # Step 13: Solve A_tilde d_s = r_tilde via inner MGS-GMRES / GCRO-DR
        d_s, in_stats = gcro_dr_solve(
            op=op,
            r_tilde=r_tilde,
            subspace=subspace,
            m=m,
            m_rec_target=m_rec if enable_recycling else 0,
            tol=tau_in,
            max_cycles=max_inner_cycles,
            u_g_dtype=lattice.torch_u_g,
            u_g_val=lattice.u_g,
            enable_recycling=enable_recycling,
            mgs_passes=mgs_passes,
            theta_cut=theta_cut,
            use_filter=use_filter,
            use_guard=use_guard,
            outer_step=i,
            enable_bypass=enable_bypass,
        )

        res.outer_iters += 1
        res.total_inner_iters += in_stats.iters
        res.inner_iters_per_outer.append(in_stats.iters)
        res.inner_res_histories.append(in_stats.residual_history)
        res.t_matvec += in_stats.t_matvec
        res.t_orth += in_stats.t_orth
        res.t_rec += in_stats.t_rec
        res.max_kappa_Rr = max(res.max_kappa_Rr, in_stats.max_kappa_Rr)
        res.max_orth_loss = max(res.max_orth_loss, in_stats.max_orth_loss)
        res.guard_triggered += in_stats.guard_triggered
        if in_stats.bypassed:
            res.bypassed = True

        # Step 14: Unscale and accumulate x_{i+1} = x_i + beta_i D_C d_s in FP64
        d_i = (beta_i * eq.d_c) * d_s.to(torch.float64)
        if not torch.isfinite(d_i).all():
            res.status = "NC"
            break
        x_next = x + d_i
        x_norm = float(torch.max(torch.abs(x_next)).item())
        prev_step_rel = float(torch.max(torch.abs(d_i)).item()) / x_norm if x_norm > 0 else 0.0
        x = x_next

    if not converged:
        # Final backward error check after i_max updates
        t0 = sync_time(device)
        r_hi, _ = dd_residual(A_res_handle, x, b_hi, b_lo, precision=lattice.u_r_name)
        res.t_res += sync_time(device) - t0
        eta = normwise_backward_error(r_hi, A_inf_norm, x, b_inf_norm)
        res.final_eta = eta
        res.status = "Conv" if (np.isfinite(eta) and eta <= tau_out) else "NC"

    res.total_time = res.t_equil + res.t_fact + (sync_time(device) - t_loop_start)
    res.x = x
    if x_true is not None and torch.isfinite(x).all():
        res.final_fwd_err = float(
            torch.max(torch.abs(x_true - x)).item() / torch.max(torch.abs(x_true)).item()
        )
    return res
