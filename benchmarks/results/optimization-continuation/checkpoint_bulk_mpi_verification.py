"""Recheck the existing one/two/four-rank replay recurrence after transfer batching."""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

root = Path(__file__).resolve().parent
directory = root / "checkpoint-bulk-mpi-verification"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
kernel = Path("test/distributed/checkpointing_kernel.py").resolve()
launcher = Path(sys.executable).parent / "mpiexec"
assert launcher.exists()
proof_path = root / "checkpoint-bulk-production-verification-focused/result.json"
proof = json.loads(proof_path.read_text())
assert proof["status"] == "passed"
assert hashlib.sha256(Path("veros/checkpointing.py").read_bytes()).hexdigest() == proof["after_source"]["sha256"]
started = time.perf_counter()
report = dict(status="running", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), proof=dict(path=str(proof_path), sha256=hashlib.sha256(proof_path.read_bytes()).hexdigest()), kernel=dict(path=str(kernel), sha256=hashlib.sha256(kernel.read_bytes()).hexdigest()), ranks=[], new_ocean_steps=0, scope="Existing distributed five-step recurrence, shared initial/parameter cotangents, halo adjoints, forcing replay, RAM/disk schedules, and mismatch guards. Preserve the existing cross-rank comparison at rtol=atol=1e-11. This is not a new distributed ocean case.")


def save():
    report["seconds"] = time.perf_counter()-started
    output.write_text(json.dumps(report, indent=2)+"\n")


save()
environment = dict(os.environ, JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONPATH=str(Path.cwd()))
environment["PATH"] = str(launcher.parent)+os.pathsep+environment["PATH"]
os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:2]))
for ranks in (1,2,4):
    command = [str(launcher), "-n", str(ranks), sys.executable, str(kernel)]
    log = directory / f"ranks-{ranks}.log"
    with log.open("w") as stream:
        result = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT, timeout=300)
    row = dict(ranks=ranks, command=command, returncode=result.returncode, log=dict(path=str(log),sha256=hashlib.sha256(log.read_bytes()).hexdigest()))
    report["ranks"].append(row)
    save()
    assert result.returncode == 0, log.read_text()
    line = next(line for line in log.read_text().splitlines() if line.startswith("CHECKPOINT_RESULT "))
    row["result"] = json.loads(line.split(" ",1)[1])
    if ranks > 1:
        for name, value in report["ranks"][0]["result"].items():
            np.testing.assert_allclose(row["result"][name],value,rtol=1e-11,atol=1e-11)
    save()
report["status"] = "passed"
save()
