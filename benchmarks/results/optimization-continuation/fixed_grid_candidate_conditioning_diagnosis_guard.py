"""Resource guard for the saved saved candidate conditioning diagnosis."""
import hashlib
import json
import os
from pathlib import Path
import sys

from benchmarks.ad_demos.baseline import guarded

root = Path(__file__).resolve().parent
spec = json.loads((root / "fixed-grid-candidate-conditioning-diagnosis-specification.json").read_text())
destination = root / "fixed-grid-candidate-conditioning-diagnosis-guard.json"
assert not destination.exists() and not (root / "fixed-grid-candidate-conditioning-diagnosis.json").exists()
for item in (spec["producer"], spec["guard"]):
    assert hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() == item["sha256"]
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", JAX_PLATFORMS="cpu", VEROS_BACKEND="numpy")
budget = spec["budget"]
result = guarded([sys.executable, spec["producer"]["path"]], destination,
                 timeout=budget["timeout_seconds"], memory_mib=budget["process_memory_mib"],
                 reserve_mib=budget["available_reserve_mib"])
print(json.dumps(result))
