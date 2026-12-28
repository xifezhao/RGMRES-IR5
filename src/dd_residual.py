"""True Double-Double (u_r = 2^-106) residual computation r = b - A x.

Implements:
1. Hardware FMA CUDA kernels (__fma_rn) for both dense (GEMV) and sparse CSR (SpMV)
   residuals compiled lazily via torch.utils.cpp_extension.load_inline.
2. Exact Dekker-Veltkamp splitting + Knuth TwoSum + FastTwoSum fallback in PyTorch/NumPy
   for CPU or environments without nvcc, yielding identical u_r = 2^-106 precision.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple
import numpy as np
import torch

_CUDA_EXT = None
_CUDA_EXT_TRIED = False

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__device__ __forceinline__ void two_prod_fma(double a, double b, double &p, double &e) {
    p = __dmul_rn(a, b);
    e = __fma_rn(a, b, -p);
}

__device__ __forceinline__ void two_sum(double a, double b, double &s, double &e) {
    s = __dadd_rn(a, b);
    double bb = __dsub_rn(s, a);
    e = __dadd_rn(__dsub_rn(a, __dsub_rn(s, bb)), __dsub_rn(b, bb));
}

__device__ __forceinline__ void fast_two_sum(double a, double b, double &s, double &e) {
    s = __dadd_rn(a, b);
    e = __dsub_rn(b, __dsub_rn(s, a));
}

__device__ __forceinline__ void dd_add_pair(double &s_hi, double &s_lo, double p, double e_p) {
    double t_hi, e_s;
    two_sum(s_hi, p, t_hi, e_s);
    double t_lo = __dadd_rn(s_lo, __dadd_rn(e_p, e_s));
    fast_two_sum(t_hi, t_lo, s_hi, s_lo);
}

__global__ void dd_residual_dense_kernel(
    const double* __restrict__ A,
    const double* __restrict__ x,
    const double* __restrict__ b_hi,
    const double* __restrict__ b_lo,
    double* __restrict__ r_hi,
    double* __restrict__ r_lo,
    int n
) {
    // One warp (32 threads) per row for coalesced HBM reads and full SM occupancy
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n) return;

    double s_hi = (lane == 0) ? b_hi[warp_id] : 0.0;
    double s_lo = (lane == 0 && b_lo != nullptr) ? b_lo[warp_id] : 0.0;

    const double* A_row = A + (size_t)warp_id * n;
    for (int k = lane; k < n; k += 32) {
        double p, e_p;
        two_prod_fma(-A_row[k], x[k], p, e_p);
        dd_add_pair(s_hi, s_lo, p, e_p);
    }

    // Warp-level Double-Double butterfly reduction (u_r = 2^-106 preserved)
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        double o_hi = __shfl_down_sync(mask, s_hi, offset);
        double o_lo = __shfl_down_sync(mask, s_lo, offset);
        dd_add_pair(s_hi, s_lo, o_hi, o_lo);
    }

    if (lane == 0) {
        r_hi[warp_id] = s_hi;
        r_lo[warp_id] = s_lo;
    }
}

__global__ void dd_residual_csr_kernel(
    const int64_t* __restrict__ indptr,
    const int64_t* __restrict__ indices,
    const double* __restrict__ data,
    const double* __restrict__ x,
    const double* __restrict__ b_hi,
    const double* __restrict__ b_lo,
    double* __restrict__ r_hi,
    double* __restrict__ r_lo,
    int n
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    double s_hi = b_hi[row];
    double s_lo = (b_lo != nullptr) ? b_lo[row] : 0.0;
    int64_t start = indptr[row];
    int64_t end = indptr[row + 1];
    for (int64_t idx = start; idx < end; ++idx) {
        double p, e_p;
        two_prod_fma(-data[idx], x[indices[idx]], p, e_p);
        dd_add_pair(s_hi, s_lo, p, e_p);
    }
    r_hi[row] = s_hi;
    r_lo[row] = s_lo;
}

std::vector<torch::Tensor> dd_residual_dense_cuda(
    torch::Tensor A, torch::Tensor x, torch::Tensor b_hi, torch::Tensor b_lo
) {
    int n = A.size(0);
    auto r_hi = torch::empty({n}, A.options());
    auto r_lo = torch::empty({n}, A.options());
    int threads = 256; // 8 warps per block
    int warps_per_block = threads / 32;
    int blocks = (n + warps_per_block - 1) / warps_per_block;
    const double* b_lo_ptr = (b_lo.numel() > 0) ? b_lo.data_ptr<double>() : nullptr;
    dd_residual_dense_kernel<<<blocks, threads>>>(
        A.data_ptr<double>(), x.data_ptr<double>(),
        b_hi.data_ptr<double>(), b_lo_ptr,
        r_hi.data_ptr<double>(), r_lo.data_ptr<double>(), n
    );
    return {r_hi, r_lo};
}

std::vector<torch::Tensor> dd_residual_csr_cuda(
    torch::Tensor indptr, torch::Tensor indices, torch::Tensor data,
    torch::Tensor x, torch::Tensor b_hi, torch::Tensor b_lo
) {
    int n = b_hi.size(0);
    auto r_hi = torch::empty({n}, data.options());
    auto r_lo = torch::empty({n}, data.options());
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    const double* b_lo_ptr = (b_lo.numel() > 0) ? b_lo.data_ptr<double>() : nullptr;
    dd_residual_csr_kernel<<<blocks, threads>>>(
        indptr.data_ptr<int64_t>(), indices.data_ptr<int64_t>(), data.data_ptr<double>(),
        x.data_ptr<double>(), b_hi.data_ptr<double>(), b_lo_ptr,
        r_hi.data_ptr<double>(), r_lo.data_ptr<double>(), n
    );
    return {r_hi, r_lo};
}
"""

_CPP_DECL = r"""
std::vector<torch::Tensor> dd_residual_dense_cuda(
    torch::Tensor A, torch::Tensor x, torch::Tensor b_hi, torch::Tensor b_lo);
std::vector<torch::Tensor> dd_residual_csr_cuda(
    torch::Tensor indptr, torch::Tensor indices, torch::Tensor data,
    torch::Tensor x, torch::Tensor b_hi, torch::Tensor b_lo);
"""


def _get_cuda_dd_ext():
    """Compile and cache the FMA Double-Double CUDA extension if available."""
    global _CUDA_EXT, _CUDA_EXT_TRIED
    if _CUDA_EXT_TRIED:
        return _CUDA_EXT
    _CUDA_EXT_TRIED = True
    if not torch.cuda.is_available():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        _CUDA_EXT = load_inline(
            name="rgmres_dd_residual_cuda",
            cpp_sources=[_CPP_DECL],
            cuda_sources=[_CUDA_SOURCE],
            functions=["dd_residual_dense_cuda", "dd_residual_csr_cuda"],
            extra_cuda_cflags=["-O3", "--fmad=false"],
            verbose=False,
        )
    except Exception:
        _CUDA_EXT = None
    return _CUDA_EXT


# Dekker-Veltkamp exact splitting constant for IEEE binary64: 2^27 + 1
_SPLIT = float((1 << 27) + 1)


def _two_sum_torch(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def _fast_two_sum_torch(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    s = a + b
    e = b - (s - a)
    return s, e


def _two_prod_dekker_torch(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact TwoProd via Dekker-Veltkamp splitting (no FMA required, u_r = 2^-106)."""
    p = a * b
    ca = _SPLIT * a
    a_hi = ca - (ca - a)
    a_lo = a - a_hi
    cb = _SPLIT * b
    b_hi = cb - (cb - b)
    b_lo = b - b_hi
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


def dd_matvec_dense_torch(
    A: torch.Tensor,
    x: torch.Tensor,
    b_hi: Optional[torch.Tensor] = None,
    b_lo: Optional[torch.Tensor] = None,
    negate_A: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (b - A x) or (A x) in true Double-Double precision (u_r = 2^-106).

    If A is on CUDA and the FMA CUDA extension compiled, uses hardware __fma_rn.
    Otherwise uses exact Dekker-Veltkamp TwoProd + Knuth TwoSum in FP64.
    """
    A = A.contiguous().to(torch.float64)
    x = x.contiguous().to(torch.float64)
    n = A.shape[0]
    if b_hi is None:
        b_hi = torch.zeros(n, dtype=torch.float64, device=A.device)
    else:
        b_hi = b_hi.contiguous().to(torch.float64)
    if b_lo is None:
        b_lo_arg = torch.empty(0, dtype=torch.float64, device=A.device)
    else:
        b_lo_arg = b_lo.contiguous().to(torch.float64)

    if A.is_cuda and negate_A:
        ext = _get_cuda_dd_ext()
        if ext is not None:
            r_hi, r_lo = ext.dd_residual_dense_cuda(A, x, b_hi, b_lo_arg)
            return r_hi, r_lo

    # Vectorized Dekker-Veltkamp TwoProd + Knuth TwoSum (chunked over columns for memory safety)
    s_hi = b_hi.clone()
    s_lo = b_lo.clone() if b_lo is not None else torch.zeros_like(s_hi)
    chunk = 64
    sign = -1.0 if negate_A else 1.0
    for c0 in range(0, A.shape[1], chunk):
        c1 = min(c0 + chunk, A.shape[1])
        A_blk = sign * A[:, c0:c1]
        x_blk = x[c0:c1]
        P, E = _two_prod_dekker_torch(A_blk, x_blk.unsqueeze(0))
        for j in range(c1 - c0):
            t_hi, e_s = _two_sum_torch(s_hi, P[:, j])
            s_hi, s_lo = _fast_two_sum_torch(t_hi, s_lo + E[:, j] + e_s)
    return s_hi, s_lo


def dd_residual_csr_torch(
    indptr: torch.Tensor,
    indices: torch.Tensor,
    data: torch.Tensor,
    x: torch.Tensor,
    b_hi: torch.Tensor,
    b_lo: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute r = b - A x for CSR sparse matrix A in true Double-Double precision."""
    indptr = indptr.contiguous().to(torch.int64)
    indices = indices.contiguous().to(torch.int64)
    data = data.contiguous().to(torch.float64)
    x = x.contiguous().to(torch.float64)
    b_hi = b_hi.contiguous().to(torch.float64)
    b_lo_arg = (
        b_lo.contiguous().to(torch.float64)
        if b_lo is not None
        else torch.empty(0, dtype=torch.float64, device=data.device)
    )

    if data.is_cuda:
        ext = _get_cuda_dd_ext()
        if ext is not None:
            r_hi, r_lo = ext.dd_residual_csr_cuda(indptr, indices, data, x, b_hi, b_lo_arg)
            return r_hi, r_lo

    # Exact CPU/fallback loop using math.fma if available (Python 3.13+) or Dekker splitting
    indptr_np = indptr.cpu().numpy()
    indices_np = indices.cpu().numpy()
    data_np = data.cpu().numpy()
    x_np = x.cpu().numpy()
    b_hi_np = b_hi.cpu().numpy()
    b_lo_np = b_lo.cpu().numpy() if b_lo is not None else np.zeros_like(b_hi_np)

    n = len(b_hi_np)
    r_hi_np = np.empty(n, dtype=np.float64)
    r_lo_np = np.empty(n, dtype=np.float64)
    has_fma = hasattr(math, "fma")
    split = _SPLIT

    for row in range(n):
        s_hi = float(b_hi_np[row])
        s_lo = float(b_lo_np[row])
        for idx in range(indptr_np[row], indptr_np[row + 1]):
            a_val = -float(data_np[idx])
            x_val = float(x_np[indices_np[idx]])
            p = a_val * x_val
            if has_fma:
                e_p = math.fma(a_val, x_val, -p)
            else:
                ca = split * a_val
                a_h = ca - (ca - a_val)
                a_l = a_val - a_h
                cb = split * x_val
                x_h = cb - (cb - x_val)
                x_l = x_val - x_h
                e_p = ((a_h * x_h - p) + a_h * x_l + a_l * x_h) + a_l * x_l
            # TwoSum(s_hi, p)
            t_hi = s_hi + p
            bb = t_hi - s_hi
            e_s = (s_hi - (t_hi - bb)) + (p - bb)
            # FastTwoSum(t_hi, s_lo + e_p + e_s)
            t_lo = s_lo + (e_p + e_s)
            s_hi = t_hi + t_lo
            s_lo = t_lo - (s_hi - t_hi)
        r_hi_np[row] = s_hi
        r_lo_np[row] = s_lo

    return (
        torch.from_numpy(r_hi_np).to(device=data.device, dtype=torch.float64),
        torch.from_numpy(r_lo_np).to(device=data.device, dtype=torch.float64),
    )


def dd_residual(
    A_dense_or_csr,
    x: torch.Tensor,
    b_hi: torch.Tensor,
    b_lo: Optional[torch.Tensor] = None,
    precision: str = "dd",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unified residual interface supporting 'dd' (u_r = 2^-106) and 'fp64' (u_r = 2^-53)."""
    if precision == "fp64":
        if isinstance(A_dense_or_csr, tuple):
            indptr, indices, data = A_dense_or_csr
            # Sparse FP64 residual via torch.sparse_csr_tensor
            n = b_hi.shape[0]
            A_csr = torch.sparse_csr_tensor(indptr, indices, data, size=(n, n), dtype=torch.float64, device=x.device)
            r = b_hi - torch.mv(A_csr, x)
        else:
            r = b_hi - torch.mv(A_dense_or_csr, x)
        return r, torch.zeros_like(r)

    if isinstance(A_dense_or_csr, tuple):
        indptr, indices, data = A_dense_or_csr
        return dd_residual_csr_torch(indptr, indices, data, x, b_hi, b_lo)
    return dd_matvec_dense_torch(A_dense_or_csr, x, b_hi=b_hi, b_lo=b_lo, negate_A=True)
