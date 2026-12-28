import subprocess, sys
p = subprocess.run([sys.executable, "/content/experiments/tests/test_solvers.py"], capture_output=True, text=True)
print("STDOUT:\n", p.stdout)
print("STDERR:\n", p.stderr)
print("EXIT:", p.returncode)
