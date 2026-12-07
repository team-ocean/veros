"""Bound the no-model saved native-energy verifier."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil

root = Path(__file__).resolve().parent
destination = root / "native-finite-energy-derivatives-v1-saved-verification-guard.json"
assert not destination.exists()
assert not (root / "native-finite-energy-derivatives-v1-saved-verification.json").exists()
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2")
started = time.monotonic()
peak, stop = 0, None
with destination.with_suffix(".log").open("w") as log:
    child = subprocess.Popen([sys.executable, str(root / "native_finite_energy_derivatives_v1_saved_verification.py")],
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
