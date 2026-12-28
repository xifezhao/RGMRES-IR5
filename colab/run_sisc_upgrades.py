"""Master Colab GPU script for SISC Revision Tasks 1, 2, and 3."""
import os
import subprocess
import sys

os.chdir("/content")
subprocess.check_call(["tar", "-xzf", "/content/sisc_upgrade_bundle.tar.gz", "-C", "/content"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mpmath", "requests", "scipy", "pytest"])

def run_py(script_path):
    print(f"\n==================== {script_path} ====================", flush=True)
    p = subprocess.Popen(
        [sys.executable, "-u", script_path],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    for line in p.stdout:
        print(line, end="", flush=True)
    ret = p.wait()
    if ret != 0:
        raise RuntimeError(f"{script_path} failed with exit code {ret}")

# 1. Verify unit tests pass with optimized warp-parallel DD kernel & blocked FP16 LU
run_py("/content/experiments/tests/test_solvers.py")
# 2. Task 3: Exp 2 non-normal spectral diagnostics (~20s)
run_py("/content/experiments/scripts/exp2_spectral_diagnostics.py")
# 3. Task 1: Large-n dense scaling & 4-way profiling (n=1024, 2048, 4096, 8192)
run_py("/content/experiments/scripts/exp5_scaling_profile.py")
# 4. Task 2: Sweet-spot SuiteSparse screening & full GPU benchmarking
run_py("/content/experiments/scripts/exp3_sweetspot_suitesparse.py")
print("\n=== ALL SISC UPGRADE BENCHMARKS COMPLETED SUCCESSFULLY ===", flush=True)
