"""Guard a serial CPU-only saved-array neutral active-set survey."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil

root = Path(__file__).resolve().parent
output = root / "annual-neutral-sampled-branches-cpu-guard.json"
assert not output.exists()
assert not (root / "annual-neutral-sampled-branches-cpu").exists()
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
peak, stopped = 0, None
with (root / "annual-neutral-sampled-branches-cpu-guard.log").open("w") as log:
    child = subprocess.Popen([sys.executable, str(root / "annual_neutral_sampled_branches.py")],
                             stdout=log, stderr=subprocess.STDOUT)
    while child.poll() is None:
        try:
            rss = psutil.Process(child.pid).memory_info().rss
        except psutil.Error:
            rss = 0
        peak = max(peak, rss)
        if rss > 800 * 2**20:
            stopped = "process_memory_limit"
        elif psutil.virtual_memory().available < 1500 * 2**20:
            stopped = "available_memory_reserve"
        elif time.monotonic() - started > 30:
            stopped = "timeout"
        if stopped:
            child.terminate()
            child.wait(timeout=5)
            break
        time.sleep(.1)
result = dict(status="resource_stop" if stopped else ("passed" if child.returncode == 0 else "error"),
              stop_reason=stopped, returncode=child.returncode, resource_budget=dict(timeout_seconds=30,
              process_memory_mib=800, reserve_mib=1500, sampled_peak_process_tree_mib=peak / 2**20,
              seconds=time.monotonic() - started))
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result), flush=True)
