import json
import os
import subprocess
import sys
from pathlib import Path

os.chdir("/content")
subprocess.check_call(["tar", "-xzf", "/content/experiments_bundle.tar.gz", "-C", "/content"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mpmath", "requests", "scipy", "pytest"])

sys.path.insert(0, "/content/experiments")
from src.timing import collect_env_metadata

out_dir = Path("/content/experiments/results")
out_dir.mkdir(parents=True, exist_ok=True)
meta = collect_env_metadata()
(out_dir / "env_metadata.json").write_text(json.dumps(meta, indent=2))
print("=== ENV METADATA ===")
print(json.dumps(meta, indent=2), flush=True)

print("\n=== RUNNING UNIT TESTS ===")
subprocess.check_call([sys.executable, "/content/experiments/tests/test_solvers.py"])
