"""Synthetic Higham randsvd generators and SuiteSparse Matrix Collection downloader/cache."""

from __future__ import annotations

import gzip
import os
import shutil
import tarfile
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import requests
import scipy.io as sio
import scipy.sparse as sp
import torch

from .dd_residual import dd_matvec_dense_torch


SUITESPARSE_MATRICES: Dict[str, Tuple[str, str]] = {
    "orsirr_1": ("HB", "orsirr_1"),
    "sherman3": ("HB", "sherman3"),
    "cavity16": ("DRIVCAV", "cavity16"),
    "west2021": ("HB", "west2021"),
    "fidapm37": ("FIDAP", "fidapm37"),
    "circuit_2": ("Bomhof", "circuit_2"),
    "memplus": ("Hamm", "memplus"),
    "rajat19": ("Rajat", "rajat19"),
    # Sweet-spot screening candidates
    "sherman5": ("HB", "sherman5"),
    "sherman4": ("HB", "sherman4"),
    "raefsky1": ("Simon", "raefsky1"),
    "raefsky3": ("Simon", "raefsky3"),
    "wang3": ("Wang", "wang3"),
    "wang4": ("Wang", "wang4"),
    "e20r0000": ("DRIVCAV", "e20r0000"),
    "garon1": ("Garon", "garon1"),
    "garon2": ("Garon", "garon2"),
    "poisson3Da": ("FEMLAB", "poisson3Da"),
    "gre_1107": ("HB", "gre_1107"),
    "mahindas": ("HB", "mahindas"),
    "pores_2": ("HB", "pores_2"),
    # Hard nonsymmetric sweet-spot candidates
    "cavity10": ("DRIVCAV", "cavity10"),
    "cavity26": ("DRIVCAV", "cavity26"),
    "sherman2": ("HB", "sherman2"),
    "saylr4": ("HB", "saylr4"),
    "orsreg_1": ("HB", "orsreg_1"),
    "watt_2": ("HB", "watt_2"),
    "dw8192": ("Bai", "dw8192"),
    "olm5000": ("Bai", "olm5000"),
    "cryg2500": ("Bai", "cryg2500"),
    "cryg10000": ("Bai", "cryg10000"),
    "rdb3200l": ("Bai", "rdb3200l"),
    "ex19": ("FIDAP", "ex19"),
    "ex31": ("FIDAP", "ex31"),
    "ex36": ("FIDAP", "ex36"),
    "ex40": ("FIDAP", "ex40"),
    "goodwin": ("Goodwin", "goodwin"),
    "raefsky2": ("Simon", "raefsky2"),
    "bayer02": ("Grund", "bayer02"),
    "bayer10": ("Grund", "bayer10"),
}


def generate_randsvd(
    n: int,
    kappa: float,
    mode: str = "outlier",
    k_out: int = 10,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate dense nonsymmetric A = U Sigma V^T via Higham's randsvd construction.

    Modes:
      - 'outlier': k_out small singular values clustered near kappa^{-1}
                   (linearly spaced in [kappa^{-1}, 1.5*kappa^{-1}]), rest equal to 1.0.
      - 'mode3':   geometrically graded sigma_k = kappa^{-(k-1)/(n-1)}.

    Returns (A, x_true, b_hi, b_lo) in FP64 where (b_hi, b_lo) = A @ x_true in true Double-Double.
    """
    if device is None:
        device = torch.device("cpu")

    rng = np.random.default_rng(seed)
    # Generate Haar-distributed random orthogonal U and V via QR with sign normalization
    G1 = rng.standard_normal((n, n))
    U, R1 = np.linalg.qr(G1)
    U *= np.sign(np.diag(R1))[None, :]

    G2 = rng.standard_normal((n, n))
    V, R2 = np.linalg.qr(G2)
    V *= np.sign(np.diag(R2))[None, :]

    if mode == "outlier":
        sigma = np.ones(n, dtype=np.float64)
        # k_out isolated small singular values clustered near 1/kappa
        sigma[-k_out:] = np.linspace(1.5 / kappa, 1.0 / kappa, k_out)
    elif mode == "mode3":
        exps = np.linspace(0.0, -1.0, n)
        sigma = kappa**exps
    else:
        raise ValueError(f"Unknown randsvd mode: {mode}")

    A_np = (U * sigma[None, :]) @ V.T
    x_np = rng.standard_normal(n)

    A = torch.from_numpy(A_np).to(device=device, dtype=torch.float64)
    x_true = torch.from_numpy(x_np).to(device=device, dtype=torch.float64)
    # Form b = A @ x_true in true Double-Double precision to avoid initial data truncation
    b_hi, b_lo = dd_matvec_dense_torch(A, x_true, negate_A=False)
    return A, x_true, b_hi, b_lo


def download_suitesparse_matrix(
    name: str, cache_dir: str = "experiments/data/suitesparse"
) -> Tuple[sp.csr_matrix, Optional[np.ndarray]]:
    """Download and cache a Matrix Market matrix from the SuiteSparse Matrix Collection."""
    if name not in SUITESPARSE_MATRICES:
        raise ValueError(f"Unknown SuiteSparse matrix: {name}")

    group, mat_name = SUITESPARSE_MATRICES[name]
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    mtx_file = cache_path / mat_name / f"{mat_name}.mtx"
    rhs_file = cache_path / mat_name / f"{mat_name}_b.mtx"

    if not mtx_file.exists():
        if name == "fidapm37":
            # Official NIST Matrix Market mirror for SPARSKIT/fidap/fidapm37
            mtx_file.parent.mkdir(parents=True, exist_ok=True)
            gz_path = cache_path / "fidapm37.mtx.gz"
            url = "https://math.nist.gov/pub/MatrixMarket2/SPARSKIT/fidap/fidapm37.mtx.gz"
            resp = requests.get(url, stream=True, timeout=60)
            resp.raise_for_status()
            with open(gz_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    f.write(chunk)
            with gzip.open(gz_path, "rb") as f_in, open(mtx_file, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            os.remove(gz_path)
        else:
            tar_path = cache_path / f"{mat_name}.tar.gz"
            urls = [
                f"https://suitesparse-collection-website.herokuapp.com/MM/{group}/{mat_name}.tar.gz",
                f"https://sparse.tamu.edu/MM/{group}/{mat_name}.tar.gz",
            ]
            last_err = None
            for url in urls:
                try:
                    resp = requests.get(url, stream=True, timeout=60)
                    resp.raise_for_status()
                    with open(tar_path, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=1 << 16):
                            f.write(chunk)
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
            if last_err is not None:
                raise RuntimeError(f"Failed to download {group}/{mat_name}: {last_err}")

            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(path=cache_path)
            if tar_path.exists():
                os.remove(tar_path)

    A = sio.mmread(str(mtx_file)).tocsr().astype(np.float64)
    b_rhs = None
    if rhs_file.exists():
        b_raw = sio.mmread(str(rhs_file))
        b_rhs = np.asarray(b_raw, dtype=np.float64).ravel()
    return A, b_rhs
