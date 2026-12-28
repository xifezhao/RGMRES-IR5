"""Generate verified LaTeX table rows and TikZ coordinate snippets directly from results/*.json."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional


def fmt_sci(val: Optional[float], digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "--"
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0**exp)
    if digits == 1:
        return f"${mant:.1f} \\times 10^{{{exp}}}$"
    return f"${mant:.2f} \\times 10^{{{exp}}}$"


def fmt_iter(rec: dict) -> str:
    if rec.get("status") != "Conv":
        return rec.get("status", "NC")
    return f"{rec['outer_iters']} / {rec['total_inner_iters']}"


def generate_summary(results_dir: Path) -> str:
    lines = []

    env_path = results_dir / "env_metadata.json"
    if env_path.exists():
        env = json.loads(env_path.read_text())
        lines.append("=== ENV METADATA ===")
        lines.append(json.dumps(env, indent=2))

    exp1_path = results_dir / "exp1_synthetic_cond.json"
    if exp1_path.exists():
        exp1 = json.loads(exp1_path.read_text())
        lines.append("\n=== TABLE 2 (tab:synthetic_cond, n=1024 outlier) ===")
        for r in exp1:
            if r["n"] == 1024 and r["mode"] == "outlier":
                kap_str = f"$10^{{{int(round(math.log10(r['kappa_2_target'])))}}}$"
                c_str = f"{r['c_prec_hat']:.2f}" if r["c_prec_hat"] is not None else "--"
                ka_str = fmt_sci(r["kappa_inf_Atilde"], 1)
                ir5_str = fmt_iter(r["gmres_ir5"])
                rg_str = fmt_iter(r["rgmres_ir5"])
                fe53 = fmt_sci(r["rgmres_ir5_fp64res"]["final_fwd_err"], 1) if r["rgmres_ir5_fp64res"]["status"] == "Conv" else r["rgmres_ir5_fp64res"]["status"]
                fe106 = fmt_sci(r["rgmres_ir5"]["final_fwd_err"], 1) if r["rgmres_ir5"]["status"] == "Conv" else r["rgmres_ir5"]["status"]
                lines.append(f"{kap_str} & {c_str} & {ka_str} & {ir5_str} & {rg_str} & {fe53} & {fe106} \\\\")

    exp3_path = results_dir / "exp3_suitesparse.json"
    if exp3_path.exists():
        exp3 = json.loads(exp3_path.read_text())
        lines.append("\n=== TABLE 3 (tab:suitesparse) ===")
        for r in exp3:
            if "error" in r:
                lines.append(f"% ERROR {r['matrix']}: {r['error']}")
                continue
            mat = r["matrix"].replace("_", r"\_")
            kap = fmt_sci(r["kappa_inf_A"], 1)
            rat = fmt_sci(r["equil_ratio"], 1) if r["equil_ratio"] is not None else "--"
            ir5_s = fmt_iter(r["gmres_ir5"])
            rg_s = fmt_iter(r["rgmres_ir5"])
            eta_s = fmt_sci(r["rgmres_ir5"]["final_eta"], 1)
            fwd_s = fmt_sci(r["rgmres_ir5"]["final_fwd_err"], 1)
            sp_lu = f"{r['rgmres_ir5']['speedup_vs_fp64_lu']:.2f}$\\times$" if r["rgmres_ir5"]["speedup_vs_fp64_lu"] else "--"
            sp_ir5 = f"{r['rgmres_ir5']['speedup_vs_ir5']:.2f}$\\times$" if r["rgmres_ir5"]["speedup_vs_ir5"] else "--"
            lines.append(f"\\texttt{{{mat}}} & {r['n']} & {r['nnz']} & {kap} & {rat} & {ir5_s} & {rg_s} & {eta_s} & {fwd_s} & {sp_lu} & {sp_ir5} \\\\")

    exp4_path = results_dir / "exp4_sensitivity_ablation.json"
    if exp4_path.exists():
        exp4 = json.loads(exp4_path.read_text())
        lines.append("\n=== TABLE 4 (tab:equil_ablation) ===")
        for r in exp4["equil_ablation"]:
            mat = r["matrix"].replace("_", r"\_")
            parts = []
            for k in ("unscaled", "equilibrated", "equil_shift"):
                st = r[k]["status"]
                it = f"{r[k]['outer_iters']} / {r[k]['total_inner_iters']}" if st == "Conv" else "--"
                parts.append(f"{st} & {it}")
            lines.append(f"\\texttt{{{mat}}} & " + " & ".join(parts) + r" \\")

    return "\n".join(lines)


if __name__ == "__main__":
    res_dir = Path("experiments/results")
    out = generate_summary(res_dir)
    print(out)
    (res_dir / "latex_backfill_summary.txt").write_text(out)
