"""Inner MGS2-GMRES and GCRO-DR Krylov Subspace Recycling in working precision u_g.

Implements:
- Deflated MGS2-Arnoldi against recycled W_{m_rec} and V_{1:j} (configurable mgs_passes=1 or 2).
- Augmented Arnoldi relation A_tilde V_hat = W_hat G_hat (Eq. 4.4).
- Small-space FP64 harmonic Ritz generalized eigenproblem (Eq. 4.5) with conjugate-pair splitting.
- Magnitude filter |theta| < theta_cut and FP32 orthogonality guard kappa_2(R_r) <= u_g^{-1/2}.
- Detailed runtime breakdown (matvec, orthogonalization, recycling extraction/update).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
import scipy.linalg as sla
import torch

from .fp16_lu import PreconditionerOperator
from .timing import sync_time


@dataclass
class RecycledSubspace:
    """Recycled Krylov pair (Y, W) stored in working precision u_g satisfying W = A_tilde Y, W^T W = I."""

    Y: Optional[torch.Tensor] = None  # (n, k) in u_g
    W: Optional[torch.Tensor] = None  # (n, k) in u_g

    @property
    def dim(self) -> int:
        return 0 if self.W is None else int(self.W.shape[1])

    def clear(self) -> None:
        self.Y = None
        self.W = None

    def orthogonality_loss(self) -> float:
        if self.W is None or self.W.shape[1] == 0:
            return 0.0
        W64 = self.W.to(torch.float64)
        G = W64.T @ W64 - torch.eye(W64.shape[1], dtype=torch.float64, device=W64.device)
        return float(torch.linalg.norm(G, ord=2).item())


@dataclass
class InnerSolveStats:
    iters: int = 0
    cycles: int = 0
    converged: bool = False
    final_rel_res: float = 1.0
    residual_history: List[float] = field(default_factory=list)
    t_matvec: float = 0.0
    t_orth: float = 0.0
    t_rec: float = 0.0
    max_kappa_Rr: float = 1.0
    max_orth_loss: float = 0.0
    guard_triggered: int = 0
    bypassed: bool = False


def _extract_harmonic_ritz_fp64(
    V_hat: torch.Tensor,      # (n, p) in u_g
    W_hat: torch.Tensor,      # (n, p+1) in u_g
    G_hat: torch.Tensor,      # (p+1, p) in fp64
    m_rec_target: int,
    u_g: float,
    theta_cut: float = 0.5,
    use_filter: bool = True,
    use_guard: bool = True,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], float, bool]:
    """Compute updated (Y_new, W_new) via FP64 harmonic Ritz GEP and thin QR.

    Returns: (Y_new, W_new, kappa_Rr, guard_triggered)
    """
    p = G_hat.shape[1]
    if m_rec_target <= 0 or p < 2:
        return None, None, 1.0, False

    k_max = min(m_rec_target, p - 1)
    # Build small matrices in FP64 on CPU for exact LAPACK QZ/QR stability
    G64 = G_hat.detach().cpu().numpy().astype(np.float64)
    # Compute M = W_hat^T V_hat in FP64
    W_t_V = (W_hat.to(torch.float64).T @ V_hat.to(torch.float64)).detach().cpu().numpy()

    # Harmonic Ritz GEP: (G^T G) g = theta (G^T W^T V) g
    A_gep = G64.T @ G64
    B_gep = G64.T @ W_t_V

    try:
        eigvals, eigvecs = sla.eig(A_gep, B_gep)
    except Exception:
        return None, None, float("inf"), True

    # Filter out infinite/NaN eigenvalues
    finite_mask = np.isfinite(eigvals)
    if not np.any(finite_mask):
        return None, None, float("inf"), True

    mags = np.where(finite_mask, np.abs(eigvals), np.inf)
    order = np.argsort(mags)

    # Assemble strictly real basis P in R^{p x k} without splitting conjugate pairs
    cols: List[np.ndarray] = []
    used = np.zeros(len(order), dtype=bool)
    for idx in order:
        if used[idx] or not finite_mask[idx]:
            continue
        if len(cols) >= k_max:
            break
        lam = eigvals[idx]
        if use_filter and abs(lam) >= theta_cut and len(cols) > 0:
            # All remaining eigenvalues have larger magnitude
            break
        v = eigvecs[:, idx]
        if abs(lam.imag) <= 1e-12 * max(1.0, abs(lam.real)):
            cols.append(np.real(v))
            used[idx] = True
        else:
            # Complex conjugate pair -> split into real and imag parts (2 columns)
            if len(cols) + 2 > p - 1:
                break
            cols.append(np.real(v))
            cols.append(np.imag(v))
            used[idx] = True
            # Mark conjugate partner as used
            conj_dists = np.abs(eigvals - np.conj(lam))
            conj_dists[used] = np.inf
            partner = int(np.argmin(conj_dists))
            if conj_dists[partner] < 1e-7 * max(1.0, abs(lam)):
                used[partner] = True

    if len(cols) == 0:
        return None, None, 1.0, False

    P = np.column_stack(cols)
    # Orthonormalize P slightly to avoid collinearity before forming G_hat @ P
    P, _ = np.linalg.qr(P, mode="reduced")

    # Thin QR of G_hat @ P = Q_r R_r in FP64 (Eq. 4.6)
    GP = G64 @ P
    Q_r, R_r = np.linalg.qr(GP, mode="reduced")

    # Conditioning guard: kappa_2(R_r) <= u_g^{-1/2}
    svals = np.linalg.svd(R_r, compute_uv=False)
    kappa_Rr = float(svals[0] / svals[-1]) if (len(svals) > 0 and svals[-1] > 0.0) else float("inf")
    guard_thresh = u_g ** (-0.5)
    guard_triggered = False

    if use_guard and (not np.isfinite(kappa_Rr) or kappa_Rr > guard_thresh):
        guard_triggered = True
        # Truncate trailing columns until kappa_2(R_r) <= u_g^{-1/2}
        k_curr = P.shape[1]
        while k_curr > 0:
            k_curr -= 1
            if k_curr == 0:
                return None, None, kappa_Rr, True
            P_sub = P[:, :k_curr]
            Q_r, R_r = np.linalg.qr(G64 @ P_sub, mode="reduced")
            sv = np.linalg.svd(R_r, compute_uv=False)
            kap = float(sv[0] / sv[-1]) if (len(sv) > 0 and sv[-1] > 0.0) else float("inf")
            if np.isfinite(kap) and kap <= guard_thresh:
                P = P_sub
                kappa_Rr = kap
                break

    # Compute P_Rinv = P @ R_r^{-1} in FP64, then form Y_new, W_new in working precision u_g
    try:
        P_Rinv = sla.solve_triangular(R_r.T, P.T, lower=True).T
    except Exception:
        return None, None, float("inf"), True

    device = V_hat.device
    u_g_dtype = V_hat.dtype
    P_Rinv_t = torch.from_numpy(P_Rinv).to(device=device, dtype=u_g_dtype)
    Q_r_t = torch.from_numpy(Q_r).to(device=device, dtype=u_g_dtype)

    Y_new = V_hat @ P_Rinv_t
    W_new = W_hat @ Q_r_t

    # Re-verify W_new is finite
    if not (torch.isfinite(Y_new).all() and torch.isfinite(W_new).all()):
        return None, None, float("inf"), True

    return Y_new, W_new, kappa_Rr, guard_triggered


def gcro_dr_solve(
    op: PreconditionerOperator,
    r_tilde: torch.Tensor,
    subspace: RecycledSubspace,
    m: int = 60,
    m_rec_target: int = 15,
    tol: float = 1e-4,
    max_cycles: int = 10,
    u_g_dtype: torch.dtype = torch.float32,
    u_g_val: float = 2.0**-24,
    enable_recycling: bool = True,
    mgs_passes: int = 2,
    theta_cut: float = 0.5,
    use_filter: bool = True,
    use_guard: bool = True,
    outer_step: int = 0,
    enable_bypass: bool = True,
) -> Tuple[torch.Tensor, InnerSolveStats]:
    """Solve A_tilde d = r_tilde in precision u_g using MGS2-GMRES or GCRO-DR."""
    device = r_tilde.device
    n = r_tilde.shape[0]
    stats = InnerSolveStats()

    r0 = r_tilde.to(u_g_dtype)
    r0_norm = float(torch.linalg.norm(r0).item())
    if r0_norm == 0.0 or not np.isfinite(r0_norm):
        return torch.zeros(n, dtype=u_g_dtype, device=device), stats

    d = torch.zeros(n, dtype=u_g_dtype, device=device)
    r_curr = r0.clone()
    stats.residual_history.append(1.0)

    # Initial projection onto existing recycled subspace (Eq. 4.7)
    if enable_recycling and subspace.dim > 0:
        t0 = sync_time(device)
        W = subspace.W
        Y = subspace.Y
        # Two-pass projection for FP32 orthogonality if mgs_passes >= 2
        c = W.T @ r_curr
        r_curr = r_curr - W @ c
        if mgs_passes >= 2:
            dc = W.T @ r_curr
            c = c + dc
            r_curr = r_curr - W @ dc
        d = d + Y @ c
        stats.t_orth += sync_time(device) - t0

        res_norm = float(torch.linalg.norm(r_curr).item())
        rel_res = res_norm / r0_norm
        stats.residual_history[-1] = rel_res
        if rel_res <= tol:
            stats.converged = True
            stats.final_rel_res = rel_res
            stats.max_orth_loss = max(stats.max_orth_loss, subspace.orthogonality_loss())
            return d, stats

    for cyc in range(max_cycles):
        stats.cycles += 1
        k_rec = subspace.dim if enable_recycling else 0
        k_arn = max(1, m - k_rec)

        beta = float(torch.linalg.norm(r_curr).item())
        if beta == 0.0 or not np.isfinite(beta):
            break

        V = torch.zeros((n, k_arn + 1), dtype=u_g_dtype, device=device)
        V[:, 0] = r_curr / beta
        H_np = np.zeros((k_arn + 1, k_arn), dtype=np.float64)
        R_giv = np.zeros((k_arn + 1, k_arn), dtype=np.float64)
        cs = np.zeros(k_arn, dtype=np.float64)
        sn = np.zeros(k_arn, dtype=np.float64)
        g_giv = np.zeros(k_arn + 1, dtype=np.float64)
        g_giv[0] = beta
        B = torch.zeros((k_rec, k_arn), dtype=torch.float64, device=device) if k_rec > 0 else None

        # Precompute column scaling D_mrec for Y so Y D has unit 2-norm columns
        if k_rec > 0:
            y_norms = torch.linalg.norm(subspace.Y, dim=0)
            y_norms = torch.where(y_norms > 0, y_norms, torch.ones_like(y_norms))
            d_scale = (1.0 / y_norms).to(u_g_dtype)
            Y_scaled = subspace.Y * d_scale.unsqueeze(0)
            W_rec = subspace.W
        else:
            d_scale = None
            Y_scaled = None
            W_rec = None

        j_done = 0
        converged_in_cycle = False

        for j in range(k_arn):
            j_done = j + 1
            stats.iters += 1

            # 1. Preconditioned matvec w = A_tilde v_j in precision u_p
            t0 = sync_time(device)
            w = op.apply_A_tilde(V[:, j]).to(u_g_dtype)
            stats.t_matvec += sync_time(device) - t0

            if not torch.isfinite(w).all():
                stats.final_rel_res = float("inf")
                return d, stats

            # 2. MGS orthogonalization against W_rec and V[:, :j+1] in working precision u_g
            t0 = sync_time(device)
            if k_rec > 0:
                b_col = torch.zeros(k_rec, dtype=u_g_dtype, device=device)
                for _ in range(mgs_passes):
                    h_w = W_rec.T @ w
                    w = w - W_rec @ h_w
                    b_col = b_col + h_w
                B[:, j] = b_col.to(torch.float64)

            h_col = torch.zeros(j + 1, dtype=u_g_dtype, device=device)
            V_prev = V[:, : j + 1]
            for _ in range(mgs_passes):
                h_v = V_prev.T @ w
                w = w - V_prev @ h_v
                h_col = h_col + h_v

            h_next = float(torch.linalg.norm(w).item())
            if h_next > 0.0:
                V[:, j + 1] = w / h_next
            stats.t_orth += sync_time(device) - t0

            # 3. Incremental Givens rotations on upper Hessenberg column (Table 1)
            h_vec = h_col.detach().cpu().numpy().astype(np.float64)
            H_np[: j + 1, j] = h_vec
            H_np[j + 1, j] = h_next

            col_r = np.empty(j + 2, dtype=np.float64)
            col_r[: j + 1] = h_vec
            col_r[j + 1] = h_next
            for k in range(j):
                tmp = cs[k] * col_r[k] + sn[k] * col_r[k + 1]
                col_r[k + 1] = -sn[k] * col_r[k] + cs[k] * col_r[k + 1]
                col_r[k] = tmp
            denom = float(np.hypot(col_r[j], col_r[j + 1]))
            if denom == 0.0:
                cs[j], sn[j] = 1.0, 0.0
            else:
                cs[j] = col_r[j] / denom
                sn[j] = col_r[j + 1] / denom
            col_r[j] = denom
            col_r[j + 1] = 0.0
            R_giv[: j + 1, j] = col_r[: j + 1]

            g_giv[j + 1] = -sn[j] * g_giv[j]
            g_giv[j] = cs[j] * g_giv[j]

            est_res = abs(float(g_giv[j + 1]))
            rel_res = est_res / r0_norm
            stats.residual_history.append(rel_res)

            if rel_res <= tol or h_next <= 1e-14 * r0_norm:
                converged_in_cycle = (rel_res <= tol)
                break

        # Reconstruct full augmented solution y = [y1; y2] via triangular solve on R_giv
        R_sub = R_giv[:j_done, :j_done]
        g_sub = g_giv[:j_done]
        try:
            y2_np = sla.solve_triangular(R_sub, g_sub, lower=False)
        except Exception:
            y2_np = np.linalg.lstsq(H_np[: j_done + 1, :j_done], np.eye(j_done + 1, 1)[:, 0] * beta, rcond=None)[0]
        y2 = torch.from_numpy(y2_np).to(device=device, dtype=torch.float64)
        H = torch.from_numpy(H_np).to(device=device, dtype=torch.float64)
        rhs_small = torch.zeros(j_done + 1, dtype=torch.float64, device=device)
        rhs_small[0] = beta
        H_sub = H[: j_done + 1, :j_done]

        if k_rec > 0:
            B_sub = B[:, :j_done]
            # D_rec y1 + B_sub y2 = 0  =>  y1 = -D_rec^{-1} B_sub y2
            y1 = -(B_sub @ y2) / d_scale.to(torch.float64)
            d = d + Y_scaled @ y1.to(u_g_dtype) + V[:, :j_done] @ y2.to(u_g_dtype)
            # Update residual in W_hat basis: r_curr = V[:, :j_done+1] @ (beta e_1 - H_sub y2)
            r_curr = V[:, : j_done + 1] @ (rhs_small - H_sub @ y2).to(u_g_dtype)
        else:
            d = d + V[:, :j_done] @ y2.to(u_g_dtype)
            r_curr = V[:, : j_done + 1] @ (rhs_small - H_sub @ y2).to(u_g_dtype)

        res_norm = float(torch.linalg.norm(r_curr).item())
        stats.final_rel_res = res_norm / r0_norm

        # Update recycled subspace via harmonic Ritz extraction if enabled
        # Bypass rule (Section 5.3): at outer_step == 0, if converged quickly in <= m_rec_target
        # without restarting, bypass extraction so well-conditioned systems incur zero overhead.
        should_bypass = (
            enable_bypass
            and outer_step == 0
            and cyc == 0
            and converged_in_cycle
            and stats.iters <= m_rec_target
        )
        # Only update (Y, W) if subspace is empty OR enough new Arnoldi directions
        # (j_done >= m_rec_target) were generated; avoids FP32 drift on short deflated solves.
        should_update = (
            enable_recycling
            and m_rec_target > 0
            and (k_rec + j_done) >= 2
            and (k_rec == 0 or j_done >= m_rec_target)
        )
        if should_bypass:
            stats.bypassed = True
        elif should_update:
            t0 = sync_time(device)
            if k_rec > 0:
                V_hat = torch.cat([Y_scaled, V[:, :j_done]], dim=1)
                W_hat = torch.cat([W_rec, V[:, : j_done + 1]], dim=1)
                p_tot = k_rec + j_done
                G_hat = torch.zeros((p_tot + 1, p_tot), dtype=torch.float64, device=device)
                G_hat[:k_rec, :k_rec] = torch.diag(d_scale.to(torch.float64))
                G_hat[:k_rec, k_rec:] = B[:, :j_done]
                G_hat[k_rec:, k_rec:] = H[: j_done + 1, :j_done]
            else:
                V_hat = V[:, :j_done]
                W_hat = V[:, : j_done + 1]
                G_hat = H[: j_done + 1, :j_done]

            Y_new, W_new, kappa_Rr, trig = _extract_harmonic_ritz_fp64(
                V_hat=V_hat,
                W_hat=W_hat,
                G_hat=G_hat,
                m_rec_target=m_rec_target,
                u_g=u_g_val,
                theta_cut=theta_cut,
                use_filter=use_filter,
                use_guard=use_guard,
            )
            stats.t_rec += sync_time(device) - t0
            stats.max_kappa_Rr = max(stats.max_kappa_Rr, kappa_Rr)
            if trig:
                stats.guard_triggered += 1
            if Y_new is not None and W_new is not None:
                subspace.Y = Y_new
                subspace.W = W_new
                stats.max_orth_loss = max(stats.max_orth_loss, subspace.orthogonality_loss())

        if converged_in_cycle or stats.final_rel_res <= tol:
            stats.converged = True
            break

    return d, stats
