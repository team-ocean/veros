"""Serialize the remaining declared numerical stages on the measured GPU."""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

import psutil

root = Path(__file__).resolve().parent
output = root / "remaining-gpu-stages-gate.json"
assert not output.exists()
process = psutil.Process(192590)
assert process.cmdline()[-1].endswith("public_tke_terminal_constraint_resume.py")
started = time.monotonic()
report = dict(status="waiting_for_constraint", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), prior_pid=process.pid, prior_created=process.create_time(), stages=[])


def save():
    report["seconds"] = time.monotonic() - started
    output.write_text(json.dumps(report, indent=2) + "\n")


save()
while process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
    time.sleep(20)
for name, timeout, memory in (
    ("geometry_trajectory_current_grid_audit", 1800, 9000),
    ("global_seasonal_forward_preparation_gpu", 600, 4000),
    ("global_geometry_equilibrium_gpu_current", 1800, 9000),
    ("public_tke_terminal_heat_optimization", 14400, 10000),
):
    report["status"] = "running"
    row = dict(producer=name, status="running")
    report["stages"].append(row)
    save()
    guard = root / (name.replace("_", "-") + "-guard.json")
    assert not guard.exists()
    result = subprocess.run([sys.executable, str(root / "forward_guard.py"), str(root / (name + ".py")), str(guard), str(timeout), str(memory)])
    row.update(status="returned", returncode=result.returncode, guard=str(guard), guard_sha256=hashlib.sha256(guard.read_bytes()).hexdigest())
    save()
report["status"] = "returned"
save()
