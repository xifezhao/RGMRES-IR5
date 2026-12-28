# Supplementary Material Index

**Manuscript:** *Five-Precision GMRES-Based Iterative Refinement with Krylov Subspace Recycling*  
**Authors:** Xiaofei Zhao and Yunqi Su  
**Target Journal:** *SIAM Journal on Scientific Computing* (SISC)

In accordance with the SISC supplementary material and reproducibility guidelines, this index lists every supplementary file, its brief description, and the rationale for inclusion.

| File / Directory | Description | Rationale for Inclusion |
|---|---|---|
| `ex_supplement.pdf` (source: `ex_supplement.tex`) | Two-page supplementary PDF containing Table SM1 (18 remaining synthetic `randsvd` configurations at `n = 4096` outlier and `n in {1024, 4096}` `mode = 3`) and Figure SM1 (15 smallest singular values under harmonic Ritz deflation). | Provides complete extended synthetic tables and singular-value lift plots supporting Sections 6.2 and 6.3 without exceeding the SISC 20-page main-text guideline. |
| `experiments/README.md` & `experiments/requirements.txt` | Reproducibility guide, pinned Python/CUDA software versions, fixed random seed (`42`), and Google Colab CLI execution commands. | Enables independent verification of hardware/software environment and one-command regeneration of all results. |
| `experiments/src/` (`precision.py`, `dd_residual.py`, `equilibration.py`, `fp16_lu.py`, `gcro_dr.py`, `solvers.py`, `datasets.py`, `timing.py`) | Core solver implementation: five-precision lattice with TF32 disabled, warp-parallel FMA CUDA double-double residual kernel, power-of-two Ruiz equilibration, blocked IEEE FP16 LU, and FP32-stabilized GCRO-DR recycling. | Provides the complete, exact reference implementation of Algorithms 2.1 and 4.1. |
| `experiments/tests/test_solvers.py` | Automated unit test suite verifying TF32 disablement, exact power-of-two equilibration, double-double residual accuracy (`~2.25e-33`) against 50-digit `mpmath`, and FP32 orthogonality preservation. | Ensures numerical contract compliance prior to benchmarking. |
| `experiments/scripts/exp1_synthetic_cond.py` – `exp7_restart_vs_recycling.py` | Standalone benchmark scripts for Experiments 1–7 (synthetic conditioning, spectral deflation, 12 SuiteSparse benchmarks, sensitivity/equilibration ablation, large-`n` scaling, sparse SuperLU/`spilu` baselines + naturally dense BEM/Fredholm/kernel systems, and restart length `m` vs. recycling ablation). | Reproduces every table and figure in the main manuscript and supplementary PDF. |
| `experiments/colab/run_full_sisc_suite.py` & `run_exp6_exp7.py` | End-to-end Google Colab GPU orchestration scripts used to execute all experiments on NVIDIA Tesla T4. | Guarantees turnkey cloud GPU reproducibility. |
| `experiments/results/*.json` (`env_metadata.json`, `exp1`–`exp7` JSON files) | Raw machine-readable experimental outputs and environment fingerprints from the unified Tesla T4 benchmark run. | Allows direct numerical cross-checking of all reported tables, errors, and timings without re-running GPU jobs. |
