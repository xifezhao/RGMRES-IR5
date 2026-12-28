import os, subprocess, sys
os.chdir("/content")
p = subprocess.Popen(
    [sys.executable, "-u", "/content/experiments/scripts/run_all_colab.py"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
)
with open("/content/run_all.log", "w") as logf:
    for line in p.stdout:
        print(line, end="", flush=True)
        logf.write(line)
        logf.flush()
ret = p.wait()
if ret != 0:
    raise RuntimeError(f"run_all_colab.py failed with exit code {ret}")
