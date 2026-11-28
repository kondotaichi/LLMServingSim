#!/usr/bin/env python3
"""Check that the local checkout contains the Q11 physical swap implementation."""
import ast
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[5]
# Derive the repository root independently of the current working directory.
root = Path(subprocess.check_output(["git", "-C", str(root), "rev-parse", "--show-toplevel"], text=True).strip())
print("HEAD:", subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip())
subprocess.run(["git", "-C", str(root), "status", "--short"], check=True)
required = {
    "serving/__main__.py": ["--kv-transfer-accounting", "--cpu-prefix-tier", "--cpu-kv-swap", "--kv-offload-summary-output"],
    "serving/core/memory_model.py": ["def swap_out(", "def swap_in("],
    "serving/core/scheduler.py": ["swap_out(", "swap_in("],
    "serving/core/trace_generator.py": ["kv_store"],
}
missing = []
for path, needles in required.items():
    file = root / path
    source = file.read_text() if file.is_file() else ""
    if source:
        ast.parse(source, filename=path)
    for needle in needles:
        if needle not in source:
            missing.append(f"{path}: {needle}")
if missing:
    print("BLOCKED: Q11 physical swap implementation is absent/incomplete:")
    print("\n".join(missing))
    sys.exit(1)
print("PASS: source markers present. Runtime behavior is NOT yet verified.")
