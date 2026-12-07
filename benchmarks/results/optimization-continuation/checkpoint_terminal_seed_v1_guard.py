"""Run the checkpoint regression against an isolated source branch."""

import json
import os
from pathlib import Path
import subprocess
import sys

import mpi4py
import psutil

mpi4py.rc.initialize = False

from benchmarks.ad_demos.baseline import guarded

root = Path(__file__).resolve().parent
stage, checkout = sys.argv[1:]
checkout = Path(checkout).resolve(strict=True)
spec = json.loads((root / "checkpoint-terminal-seed-v1-specification.json").read_text())
budget = spec["budget"]
assert stage in ("baseline", "fixed")
destination = root / f"checkpoint-terminal-seed-v1-{stage}-guard.json"
assert not destination.exists()
assert psutil.virtual_memory().available / 2**20 >= budget["process_memory_mib"] + budget["available_reserve_mib"]
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[: spec["runtime"]["max_affinity_cpus"]])
launcher_directory = Path(sys.executable).parent
os.environ.update(
    PATH=os.pathsep.join((str(launcher_directory), os.environ["PATH"])),
    PYTHONPATH=str(checkout),
    JAX_PLATFORMS="cpu",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    UCX_TLS="self,sm",
    PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
)
os.chdir(checkout)
paths = ("veros/checkpointing.py", "test/distributed/checkpointing_kernel.py")
blobs = subprocess.check_output(["git", "hash-object", *paths], text=True).splitlines()
assert (blobs[0] == spec["base_checkpoint_git_blob"]) == (stage == "baseline")
if stage == "baseline":
    command = [
        str(launcher_directory / "mpiexec.gforker"),
        "-n",
        str(budget["baseline_max_ranks"]),
        sys.executable,
        paths[1],
    ]
else:
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--backend",
        "jax",
        "test/distributed/checkpointing_mpi_test.py",
        "test/checkpointing_test.py",
        "-k",
        "distributed_checkpoint_replay or terminal_cotangent or unsupported_derivative",
    ]
report = guarded(
    command,
    destination,
    timeout=budget[f"{stage}_timeout_seconds"],
    memory_mib=budget["process_memory_mib"],
    reserve_mib=budget["available_reserve_mib"],
)
report.update(command=command, git_blobs=dict(zip(paths, blobs)), stage=stage)
with destination.open("w") as output:
    json.dump(report, output, indent=2)
    output.write("\n")
print(json.dumps(report), flush=True)
