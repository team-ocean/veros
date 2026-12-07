"""Run the admitted saved-boundary diagnostic under its frozen CPU budget."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

from benchmarks.ad_demos.baseline import guarded


root = Path(__file__).resolve().parent
specification = root / "fixed-grid-saved-quadrature-diagnosis-specification.json"
spec = json.loads(specification.read_text())
destination = root / "fixed-grid-saved-quadrature-diagnosis-guard.json"
execution = root / "fixed-grid-saved-quadrature-diagnosis-execution.json"
assert not destination.exists() and not execution.exists()
assert not (root / "fixed-grid-saved-quadrature-diagnosis.json").exists()
assert hashlib.sha256(Path(spec["producer"]["path"]).read_bytes()).hexdigest() == spec["producer"]["sha256"]
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
environment = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", JAX_PLATFORMS="cpu", VEROS_BACKEND="numpy")
os.environ.update(environment)
command = [sys.executable, spec["producer"]["path"]]
report = guarded(command, destination, timeout=30, memory_mib=400, reserve_mib=1500)
execution.write_text(json.dumps(dict(command=command, environment=environment, python=sys.version,
                                    numpy=importlib.metadata.version("numpy"), producer=spec["producer"],
                                    specification_sha256=hashlib.sha256(specification.read_bytes()).hexdigest(),
                                    guard=report,
                                    exit_status=report.get("returncode", 0)), indent=2) + "\n")
print(json.dumps(report))
