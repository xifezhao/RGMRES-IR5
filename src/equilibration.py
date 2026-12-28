"""Two-sided power-of-two diagonal equilibration (Ruiz / MC64-inspired) and range shifting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np
import scipy.sparse as sp
import torch

FP16_MAX = 65504.0


@dataclass
class EquilibrationResult:
    d_r: torch.Tensor        # Row scaling vector (exact powers of two, FP64)
    d_c: torch.Tensor        # Column scaling vector (exact powers of two, FP64)
    mu: float                # Scalar range shift (1.0 if disabled, else power-of-two / theta * x_max)
    iters: int


def round_to_power_of_two(v: np.ndarray) -> np.ndarray:
    """Round positive entries to nearest exact power of two (2^k) for error-free scaling."""
    v = np.asarray(v, dtype=np.float64)
    out = np.ones_like(v)
    pos = (v > 0.0) & np.isfinite(v)
    if np.any(pos):
        exps = np.round(np.log2(v[pos]))
        # Guard against FP64 overflow/underflow of exponents
        exps = np.clip(exps, -500.0, 500.0)
        out[pos] = np.ldexp(np.ones_like(exps), exps.astype(np.int32))
    return out


def ruiz_equilibration_np(
    A,
    max_iters: int = 20,
    tol: float = 1e-2,
    power_of_two: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Iterative Ruiz infinity-norm equilibration producing (d_r, d_c)."""
    is_sparse = sp.issparse(A)
    n = A.shape[0]
    d_r = np.ones(n, dtype=np.float64)
    d_c = np.ones(n, dtype=np.float64)

    if is_sparse:
        A_abs = np.abs(A.tocsr()).astype(np.float64)
        it = 0
        for it in range(1, max_iters + 1):
            # Row max of diag(d_r) |A| diag(d_c)
            # Compute via row/col scaling
            A_scaled = A_abs.multiply(d_c[None, :]).multiply(d_r[:, None])
            r_norm = np.asarray(A_scaled.max(axis=1).toarray()).ravel()
            c_norm = np.asarray(A_scaled.max(axis=0).toarray()).ravel()
            r_norm = np.where(r_norm > 0.0, r_norm, 1.0)
            c_norm = np.where(c_norm > 0.0, c_norm, 1.0)
            r_inv = 1.0 / np.sqrt(r_norm)
            c_inv = 1.0 / np.sqrt(c_norm)
            d_r *= r_inv
            d_c *= c_inv
            if max(np.max(np.abs(1.0 - r_norm)), np.max(np.abs(1.0 - c_norm))) <= tol:
                break
    else:
        A_abs = np.abs(np.asarray(A, dtype=np.float64))
        it = 0
        for it in range(1, max_iters + 1):
            r_norm = np.max(A_abs * d_c[None, :], axis=1) * d_r
            c_norm = np.max(A_abs * d_r[:, None], axis=0) * d_c
            r_norm = np.where(r_norm > 0.0, r_norm, 1.0)
            c_norm = np.where(c_norm > 0.0, c_norm, 1.0)
            d_r /= np.sqrt(r_norm)
            d_c /= np.sqrt(c_norm)
            if max(np.max(np.abs(1.0 - r_norm)), np.max(np.abs(1.0 - c_norm))) <= tol:
                break

    if power_of_two:
        d_r = round_to_power_of_two(d_r)
        d_c = round_to_power_of_two(d_c)
    return d_r, d_c, it


def compute_equilibration(
    A_dense_or_sp,
    device: torch.device,
    mode: str = "ruiz",
    theta_shift: float = 0.0,
    max_iters: int = 20,
) -> EquilibrationResult:
    """Compute power-of-two diagonal equilibration (d_r, d_c) and optional range shift mu.

    mode:
      - 'none': D_R = D_C = I, mu = 1.0
      - 'ruiz': Power-of-two Ruiz equilibration, mu = 1.0 (or theta_shift * FP16_MAX if theta_shift > 0)
    """
    n = A_dense_or_sp.shape[0]
    if mode == "none":
        d_r = torch.ones(n, dtype=torch.float64, device=device)
        d_c = torch.ones(n, dtype=torch.float64, device=device)
        return EquilibrationResult(d_r=d_r, d_c=d_c, mu=1.0, iters=0)

    if isinstance(A_dense_or_sp, torch.Tensor):
        A_np = A_dense_or_sp.detach().cpu().numpy()
    else:
        A_np = A_dense_or_sp

    d_r_np, d_c_np, iters = ruiz_equilibration_np(A_np, max_iters=max_iters, power_of_two=True)
    # Optional scalar shift mu = theta * x_max (Higham, Pranesh, Zounon 2019)
    # Rounded to power of two to preserve exact significands
    if theta_shift > 0.0:
        raw_mu = theta_shift * FP16_MAX
        mu = float(round_to_power_of_two(np.array([raw_mu]))[0])
    else:
        mu = 1.0

    return EquilibrationResult(
        d_r=torch.from_numpy(d_r_np).to(device=device, dtype=torch.float64),
        d_c=torch.from_numpy(d_c_np).to(device=device, dtype=torch.float64),
        mu=mu,
        iters=iters,
    )


def apply_equilibration_dense(A: torch.Tensor, eq: EquilibrationResult) -> torch.Tensor:
    """Form A_s = D_R A D_C in FP64 (exact bit-preserving exponent shifts)."""
    return (A * eq.d_r.unsqueeze(1)) * eq.d_c.unsqueeze(0)


def apply_equilibration_csr(
    A_sp: sp.csr_matrix, eq: EquilibrationResult
) -> sp.csr_matrix:
    """Form sparse A_s = D_R A D_C in FP64."""
    d_r_np = eq.d_r.detach().cpu().numpy()
    d_c_np = eq.d_c.detach().cpu().numpy()
    return sp.diags(d_r_np) @ A_sp.tocsr().astype(np.float64) @ sp.diags(d_c_np)
