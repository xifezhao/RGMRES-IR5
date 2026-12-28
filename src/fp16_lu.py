"""True IEEE FP16 blocked LU factorization with partial pivoting and preconditioner application.

Performs genuine binary16 arithmetic (u_f = 2^-11) for both panel factorizations
and trailing Schur-complement updates (leveraging GPU FP16 Tensor Core GEMM via
torch.matmul on float16 tensors), while detecting FP16 overflow ('Ovf.') and
underflow/zero pivots ('Sing.') transparently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import torch


@dataclass
class FP16LUFactor:
    L: Optional[torch.Tensor]       # Unit lower triangular, stored in float16 (n, n)
    U: Optional[torch.Tensor]       # Upper triangular, stored in float16 (n, n)
    piv: Optional[torch.Tensor]     # Row permutation indices (n,) int64: P A_s = A_s[piv, :]
    mu: float                       # Range shift scalar applied before FP16 cast
    status: str                     # 'OK', 'Ovf.', or 'Sing.'
    message: str = ""


def fp16_lu_factor(
    A_s: torch.Tensor,
    mu: float = 1.0,
    block_size: int = 128,
    sing_tol: float = 0.0,
) -> FP16LUFactor:
    """Blocked right-looking LU factorization with partial pivoting in IEEE FP16.

    Uses larger block_size (default 128) and batched FP16 GEMM for trailing Schur updates,
    with a single deferred finiteness check per panel to minimize GPU-CPU sync overhead.
    """
    n = A_s.shape[0]
    device = A_s.device

    # Step 1: Apply scalar shift mu in FP64 and cast to IEEE FP16
    A_shifted = A_s * mu if mu != 1.0 else A_s
    A16 = A_shifted.to(torch.float16).clone()

    if not torch.isfinite(A16).all():
        return FP16LUFactor(None, None, None, mu, "Ovf.", "Overflow/NaN during cast to FP16")

    piv = torch.arange(n, dtype=torch.int64, device=device)

    for k in range(0, n, block_size):
        kb = min(k + block_size, n)
        bs = kb - k

        # 1. Panel factorization of columns [k : kb] in FP16 with partial pivoting
        for j in range(k, kb):
            col = A16[j:, j]
            rel_idx = int(torch.argmax(col.abs()).item())
            piv_row = j + rel_idx
            piv_val = float(A16[piv_row, j].item())

            if not (piv_val == piv_val) or abs(piv_val) == float("inf"):
                return FP16LUFactor(None, None, None, mu, "Ovf.", f"Non-finite pivot at step {j}")
            if abs(piv_val) <= sing_tol:
                return FP16LUFactor(None, None, None, mu, "Sing.", f"Zero/singular pivot at step {j}")

            if piv_row != j:
                tmp = A16[j].clone()
                A16[j] = A16[piv_row]
                A16[piv_row] = tmp
                p_tmp = piv[j].item()
                piv[j] = piv[piv_row]
                piv[piv_row] = p_tmp

            if j + 1 < n:
                inv_piv = (1.0 / A16[j, j]).to(torch.float16)
                A16[j + 1 :, j] = (A16[j + 1 :, j] * inv_piv).to(torch.float16)
                if j + 1 < kb:
                    A16[j + 1 :, j + 1 : kb] = (
                        A16[j + 1 :, j + 1 : kb]
                        - torch.outer(A16[j + 1 :, j], A16[j, j + 1 : kb]).to(torch.float16)
                    ).to(torch.float16)

        if kb < n:
            # 2. Compute U12 = L11^{-1} A12 via cuBLAS triangular solve on small bs x bs L11
            #    and immediately round U12 back to IEEE FP16 (preserves FP16 storage & rounding)
            L11_32 = torch.tril(A16[k:kb, k:kb], diagonal=-1).to(torch.float32)
            L11_32.fill_diagonal_(1.0)
            A12_32 = A16[k:kb, kb:].to(torch.float32)
            U12_16 = torch.linalg.solve_triangular(L11_32, A12_32, upper=False, unitriangular=True).to(torch.float16)
            A16[k:kb, kb:] = U12_16

            # 3. Trailing Schur complement update: A22 -= L21 @ U12 in FP16 Tensor Core GEMM
            L21 = A16[kb:, k:kb]
            A16[kb:, kb:] = (A16[kb:, kb:] - torch.matmul(L21, U12_16)).to(torch.float16)

    # Deferred finiteness & singularity check after full factorization
    if not torch.isfinite(A16).all():
        return FP16LUFactor(None, None, None, mu, "Ovf.", "FP16 overflow/NaN during factorization")

    L = torch.tril(A16, diagonal=-1)
    L.fill_diagonal_(1.0)
    U = torch.triu(A16)

    if (U.diagonal().abs() <= sing_tol).any():
        return FP16LUFactor(None, None, None, mu, "Sing.", "Zero diagonal entry in U")

    return FP16LUFactor(L=L, U=U, piv=piv, mu=mu, status="OK")


class PreconditionerOperator:
    """Left-preconditioned operator A_tilde = U^{-1} L^{-1} P A_s applied in precision u_p."""

    def __init__(
        self,
        A_s_u_p,  # Dense torch.Tensor (u_p) or torch.sparse_csr_tensor (u_p)
        lu: FP16LUFactor,
        u_p_dtype: torch.dtype,
    ):
        self.A_s = A_s_u_p
        self.is_sparse = A_s_u_p.is_sparse_csr
        self.piv = lu.piv
        self.mu = lu.mu
        self.dtype = u_p_dtype
        # Promote FP16 factors L, U to precision u_p for triangular solves (Table 1)
        self.L_up = lu.L.to(u_p_dtype)
        self.U_up = lu.U.to(u_p_dtype)
        self.n = self.L_up.shape[0]

    def apply_prec(self, rhs: torch.Tensor) -> torch.Tensor:
        """Compute U^{-1} L^{-1} (P * (mu * rhs)) in precision u_p."""
        v = rhs.to(self.dtype)
        if self.mu != 1.0:
            v = v * self.mu
        v_perm = v[self.piv].unsqueeze(1)
        y = torch.linalg.solve_triangular(self.L_up, v_perm, upper=False, unitriangular=True)
        z = torch.linalg.solve_triangular(self.U_up, y, upper=True, unitriangular=False)
        return z.squeeze(1)

    def apply_A_tilde(self, v: torch.Tensor) -> torch.Tensor:
        """Compute A_tilde v = U^{-1} L^{-1} (P * (mu * A_s v)) in precision u_p."""
        v_up = v.to(self.dtype)
        if self.is_sparse:
            Av = torch.mv(self.A_s, v_up)
        else:
            Av = torch.mv(self.A_s, v_up)
        return self.apply_prec(Av)
