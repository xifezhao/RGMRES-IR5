import sys, torch
sys.path.insert(0, "/content/experiments")
from src.precision import LATTICE_IR5, LATTICE_IR3, enforce_strict_ieee_fp32, get_device
from src.datasets import generate_randsvd
from src.solvers import prepare_shared_preconditioner, solve_gmres_ir

enforce_strict_ieee_fp32()
device = get_device()
A, x_true, b_hi, b_lo = generate_randsvd(n=128, kappa=1e7, mode="outlier", k_out=6, seed=42, device=device)
shared = prepare_shared_preconditioner(A, device=device, equil_mode="ruiz", block_size=32)

for name, lat, rec, mrec, tau in [
    ("IR5 tau=1e-4", LATTICE_IR5, False, 0, 1e-4),
    ("IR5 tau=1e-6", LATTICE_IR5, False, 0, 1e-6),
    ("RIR5 tau=1e-6", LATTICE_IR5, True, 10, 1e-6),
    ("IR3 tau=1e-4", LATTICE_IR3, False, 0, 1e-4),
]:
    r = solve_gmres_ir(shared, b_hi, b_lo, x_true=x_true, lattice=lat, enable_recycling=rec, m=40, m_rec=mrec, tau_in=tau, i_max=20)
    print(f"{name:15s} status={r.status:4s} out={r.outer_iters:2d} in={r.total_inner_iters:3d} eta={r.final_eta:.2e} fwd={r.final_fwd_err:.2e} orth={r.max_orth_loss:.2e}")
