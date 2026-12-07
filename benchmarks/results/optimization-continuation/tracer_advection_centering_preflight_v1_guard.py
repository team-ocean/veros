"""Bound the serial saved-array CPU advection arithmetic preflight."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

root = Path(__file__).resolve().parent
destination = root / "tracer-advection-centering-v1-cpu-guard.json"
assert not destination.exists()
assert not (root / "tracer-advection-centering-v1-cpu").exists()
overlap = []
for process in psutil.process_iter(["pid", "name", "cmdline"]):
    if process.pid == os.getpid() or "python" not in (process.info["name"] or "").lower():
        continue
    command = process.info["cmdline"] or []
    if any(str(root) in part and part.endswith(".py") for part in command):
        overlap.append(process.pid)
assert not overlap, dict(overlapping_experiment_processes=overlap)
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2")
started = time.monotonic()
peak, stop = 0, None
with destination.with_suffix(".log").open("w") as log:
    child = subprocess.Popen([sys.executable, str(root / "tracer_advection_centering_preflight_v1.py")],
                             stdout=log, stderr=subprocess.STDOUT)
    while child.poll() is None:
        try:
            rss = psutil.Process(child.pid).memory_info().rss
        except psutil.Error:
            rss = 0
        peak = max(peak, rss)
        if rss > 800 * 2**20:
            stop = "process_memory_limit"
        elif psutil.virtual_memory().available < 1500 * 2**20:
            stop = "available_memory_reserve"
        elif time.monotonic() - started > 30:
            stop = "timeout"
        if stop:
            child.terminate()
            child.wait(timeout=5)
            break
        time.sleep(.1)
result = dict(status="resource_stop" if stop else ("passed" if child.returncode == 0 else "error"),
              returncode=child.returncode, stop_reason=stop, resource_budget=dict(timeout_seconds=30,
              process_memory_mib=800, reserve_mib=1500, sampled_peak_process_tree_mib=peak / 2**20,
              seconds=time.monotonic() - started))
destination.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result), flush=True)
