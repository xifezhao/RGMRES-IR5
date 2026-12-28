"""Run Tasks 1 (with compiled FMA CUDA DD kernel) & 2 (hard SuiteSparse sweet-spot screening)."""
import os
import subprocess
import sys

os.chdir("/content")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ninja"])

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

run_py("/content/experiments/tests/test_solvers.py")
run_py("/content/experiments/scripts/exp5_scaling_profile.py")
run_py("/content/experiments/scripts/exp3_sweetspot_suitesparse.py")
print("\n=== TASKS 1 & 2 COMPLETED ===", flush=True)
