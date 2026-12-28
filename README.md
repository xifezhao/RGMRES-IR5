# RGMRES-IR5 Reproducible Experiment Suite

This directory implements the complete, unified numerical benchmark suite for:
**"Five-Precision GMRES-Based Iterative Refinement with Krylov Subspace Recycling"** (*SIAM Journal on Scientific Computing*).

All published tables and figures are generated from a unified **NVIDIA Tesla T4 GPU** run (CUDA 13.0, PyTorch 2.14.1+cu130, Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3, strict IEEE FP32 with TF32 disabled, unified FP16 LU block size `b = 128` for `n <= 4096` and `b = 256` for `n = 8192`, random seed `42`, and a custom warp-parallel FMA CUDA double-double residual kernel verified to `2.25e-33`--`2.63e-33` against 50-digit `mpmath`).

## Directory Structure

```text
experiments/
├── README.md                                  # Reproducibility guide & Colab CLI workflow
├── requirements.txt                           # Pinned Python dependencies
├── src/
│   ├── __init__.py
│   ├── precision.py                           # Five-precision lattice & strict IEEE FP32 (TF32 disabled)
│   ├── dd_residual.py                         # Warp-parallel FMA CUDA + Dekker-Veltkamp Double-Double (u_r = 2^-106)
│   ├── equilibration.py                       # Power-of-two two-sided Ruiz equilibration + range shift mu
│   ├── fp16_lu.py                             # Blocked IEEE FP16 LU with partial pivoting & Ovf/Sing detection
│   ├── gcro_dr.py                             # Inner MGS2-GMRES & GCRO-DR harmonic Ritz recycling + kappa_2(R_r) guard
│   ├── solvers.py                             # Unified FP64 LU, GMRES-IR3, GMRES-IR5, RGMRES-IR5
│   ├── datasets.py                            # Higham randsvd (outlier & mode=3) & SuiteSparse downloader
│   └── timing.py                              # Synchronized CUDA Event timer & env metadata probe
├── tests/
│   └── test_solvers.py                        # Precision contract, DD residual vs mpmath, orthogonality tests
├── scripts/
│   ├── exp1_synthetic_cond.py                 # Exp 1: Controlled randsvd conditioning (n=1024, 4096; outlier & mode=3)
│   ├── exp2_spectral_deflation.py             # Exp 2a: Complex spectrum & inner residual traces
│   ├── exp2_spectral_diagnostics.py           # Exp 2b: Non-normal contraction rho_eff & 15 smallest singular values
│   ├── exp3_suitesparse.py                    # Exp 3a: 8 core SuiteSparse benchmarks
│   ├── exp3_sweetspot_suitesparse.py          # Exp 3b: 4 multi-step sweet-spot SuiteSparse benchmarks (12 total)
│   ├── exp4_sensitivity_ablation.py           # Exp 4: m_rec sweep + FP32 orthogonality + equilibration ablation
│   ├── exp5_scaling_profile.py                # Exp 5: Large-n dense scaling & 4-way profiling (n=1024..8192)
│   ├── exp6_sparse_baselines_and_dense_sci.py # Exp 6: SuperLU/spilu sparse baselines + naturally dense BEM/Fredholm/kernel benchmarks
│   ├── exp7_restart_vs_recycling.py           # Exp 7: Larger restart length m in {60,100,150} vs. cross-step recycling
│   └── backfill_paper.py                      # Automated LaTeX table summary generator
├── colab/
│   ├── run_full_sisc_suite.py                 # Unified 7-stage Colab GPU orchestrator (Exp 1–5 + tests)
│   └── run_exp6_exp7.py                       # Colab GPU orchestrator for Exp 6 & Exp 7
└── results/                                   # Raw JSON results & env_metadata.json
```

## One-Command Reproduction via Google Colab CLI

```bash
# 1. Provision a Tesla T4 GPU session
colab new -s sisc-exp --gpu T4

# 2. Package and run unified Exp 1–5 (with unit tests & CUDA DD kernel verification)
tar -czf experiments_full_bundle.tar.gz experiments/requirements.txt experiments/src experiments/tests experiments/scripts
colab upload -s sisc-exp experiments_full_bundle.tar.gz /content/experiments_full_bundle.tar.gz
colab exec -s sisc-exp -f experiments/colab/run_full_sisc_suite.py --timeout 3600

# 3. Run Exp 6 (sparse baselines + naturally dense scientific matrices) and Exp 7 (restart m vs recycling)
colab exec -s sisc-exp -f experiments/colab/run_exp6_exp7.py --timeout 1800

# 4. Download results and terminate session
colab download -s sisc-exp /content/all_results.tar.gz all_results.tar.gz
colab download -s sisc-exp /content/exp67_results.tar.gz exp67_results.tar.gz
colab stop -s sisc-exp
```
