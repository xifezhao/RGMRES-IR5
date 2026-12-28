"""Patch script to run fidapm37 for Exp 3 and Exp 4 and merge into existing JSON checkpoints."""
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch

os.chdir("/content")
sys.path.insert(0, "/content/experiments")
sys.path.insert(0, "/content/experiments/scripts")

from src.datasets import download_suitesparse_matrix
from src.dd_residual import dd_residual_csr_torch
from src.equilibration import apply_equilibration_csr, compute_equilibration
from src.precision import LATTICE_IR5, enforce_strict_ieee_fp32, get_device
from src.solvers import prepare_shared_preconditioner, solve_fp64_lu, solve_gmres_ir
from src.timing import benchmark_callable
from exp3_suitesparse import estimate_kappa_inf_sparse

enforce_strict_ieee_fp32()
device = get_device()
out_dir = Path("/content/experiments/results")

name = "fidapm37"
print(f"Downloading {name} from FIDAP...", flush=True)
A_csr, _ = download_suitesparse_matrix(name)
n = int(A_csr.shape[0])
nnz = int(A_csr.nnz)
print(f"{name}: n={n}, nnz={nnz}", flush=True)

kappa_A = estimate_kappa_inf_sparse(A_csr)
eq_tmp = compute_equilibration(A_csr, device=device, mode="ruiz", theta_shift=0.1)
A_s_csr = apply_equilibration_csr(A_csr, eq_tmp)
kappa_As = estimate_kappa_inf_sparse(A_s_csr)
eq_ratio = float(kappa_A / kappa_As) if (np.isfinite(kappa_A) and np.isfinite(kappa_As) and kappa_As > 0) else None

rng = np.random.default_rng(42)
x_true = torch.from_numpy(rng.standard_normal(n)).to(device=device, dtype=torch.float64)
indptr_t = torch.from_numpy(A_csr.indptr.astype(np.int64)).to(device)
indices_t = torch.from_numpy(A_csr.indices.astype(np.int64)).to(device)
data_t = torch.from_numpy(A_csr.data.astype(np.float64)).to(device)
zeros_t = torch.zeros(n, dtype=torch.float64, device=device)
b_hi, b_lo = dd_residual_csr_torch(indptr_t, indices_t, -data_t, x_true, zeros_t, None)

# Exp 3 entry
A_dense = torch.from_numpy(A_csr.toarray()).to(device=device, dtype=torch.float64)
b_lu = benchmark_callable(lambda: solve_fp64_lu(A_dense, b_hi, x_true=x_true), device, warmup=1, trials=2)
del A_dense
torch.cuda.empty_cache()

shared = prepare_shared_preconditioner(A_csr, device=device, equil_mode="ruiz", theta_shift=0.1, block_size=64)
b_ir5 = benchmark_callable(
    lambda: solve_gmres_ir(shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5, enable_recycling=False, m=60, m_rec=0, tau_in=1e-4, i_max=20),
    device, warmup=1, trials=2,
)
b_rg = benchmark_callable(
    lambda: solve_gmres_ir(shared, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5, enable_recycling=True, m=60, m_rec=15, tau_in=1e-4, i_max=20),
    device, warmup=1, trials=2,
)

t_lu = b_lu["median_s"]
t_ir5 = b_ir5["median_s"] + shared["t_equil"] + shared["t_fact"]
t_rg = b_rg["median_s"] + shared["t_equil"] + shared["t_fact"]
r_lu, r_ir5, r_rg = b_lu["result"], b_ir5["result"], b_rg["result"]

exp3_rec = {
    "matrix": name,
    "n": n,
    "nnz": nnz,
    "kappa_inf_A": kappa_A,
    "kappa_inf_As": kappa_As,
    "equil_ratio": eq_ratio,
    "lu_status": shared["lu"].status,
    "fp64_lu": {"status": r_lu.status, "final_eta": r_lu.final_eta, "final_fwd_err": r_lu.final_fwd_err, "median_time_s": t_lu},
    "gmres_ir5": {"status": r_ir5.status, "outer_iters": r_ir5.outer_iters, "total_inner_iters": r_ir5.total_inner_iters, "final_eta": r_ir5.final_eta, "final_fwd_err": r_ir5.final_fwd_err, "median_time_s": t_ir5},
    "rgmres_ir5": {
        "status": r_rg.status, "outer_iters": r_rg.outer_iters, "total_inner_iters": r_rg.total_inner_iters,
        "final_eta": r_rg.final_eta, "final_fwd_err": r_rg.final_fwd_err, "median_time_s": t_rg,
        "bypassed": r_rg.bypassed, "max_orth_loss": r_rg.max_orth_loss,
        "speedup_vs_fp64_lu": float(t_lu / t_rg) if (r_rg.status == "Conv" and t_rg > 0) else None,
        "speedup_vs_ir5": float(t_ir5 / t_rg) if (r_rg.status == "Conv" and r_ir5.status == "Conv" and t_rg > 0) else None,
    },
}

exp3_path = out_dir / "exp3_suitesparse.json"
exp3_list = json.loads(exp3_path.read_text())
exp3_list = [exp3_rec if r.get("matrix") == name else r for r in exp3_list]
exp3_path.write_text(json.dumps(exp3_list, indent=2))
print("Merged fidapm37 into exp3_suitesparse.json", flush=True)

# Exp 4 Part B entry for fidapm37
row_entry = {"matrix": name, "n": n}
for cfg_name, eq_mode, theta in [("unscaled", "none", 0.0), ("equilibrated", "ruiz", 0.0), ("equil_shift", "ruiz", 0.1)]:
    sh = prepare_shared_preconditioner(A_csr, device=device, equil_mode=eq_mode, theta_shift=theta, block_size=64)
    res = solve_gmres_ir(sh, b_hi, b_lo, x_true=x_true, lattice=LATTICE_IR5, enable_recycling=True, m=60, m_rec=15, tau_in=1e-4, i_max=20)
    row_entry[cfg_name] = {
        "status": res.status, "outer_iters": res.outer_iters, "total_inner_iters": res.total_inner_iters,
        "final_eta": res.final_eta, "final_fwd_err": res.final_fwd_err,
    }
    del sh
    torch.cuda.empty_cache()

exp4_path = out_dir / "exp4_sensitivity_ablation.json"
exp4_data = json.loads(exp4_path.read_text())
exp4_data["equil_ablation"] = [r for r in exp4_data["equil_ablation"] if r.get("matrix") != name] + [row_entry]
exp4_path.write_text(json.dumps(exp4_data, indent=2))
print("Merged fidapm37 into exp4_sensitivity_ablation.json", flush=True)
