"""Verify the MPI terminal-seed follow-up on the public PR base."""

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
spec = json.loads((root / "checkpoint-terminal-seed-v2-specification.json").read_text())
budget = spec["budget"]
launcher_directory = Path(sys.executable).parent
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
os.environ.update(
    PATH=os.pathsep.join((str(launcher_directory), os.environ["PATH"])),
    JAX_PLATFORMS="cpu",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    UCX_TLS="self,sm",
    PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
)
kernel = "test/distributed/checkpointing_kernel.py"
trace_command = (
    "import faulthandler, runpy; "
    f"faulthandler.dump_traceback_later({budget['traceback_after_seconds']}); "
    f"runpy.run_path({kernel!r}, run_name='__main__')"
)
commands = {
    "baseline": [str(launcher_directory / "mpiexec.gforker"), "-n", "2", sys.executable, "-c", trace_command],
    "fixed": [
        sys.executable, "-m", "pytest", "-q", "--backend", "jax",
        "test/distributed/checkpointing_mpi_test.py", "test/checkpointing_test.py",
        "-k", "distributed_checkpoint_replay or terminal_cotangent or unsupported_derivative",
    ],
}

for stage, location in zip(commands, sys.argv[1:], strict=True):
    destination = root / f"checkpoint-terminal-seed-v2-{stage}-guard.json"
    assert not destination.exists()
    assert psutil.virtual_memory().available / 2**20 >= budget["process_memory_mib"] + budget["available_reserve_mib"]
    checkout = Path(location).resolve(strict=True)
    os.chdir(checkout)
    os.environ["PYTHONPATH"] = str(checkout)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    expected_commit = spec["base_commit" if stage == "baseline" else "fixed_commit"]
    assert commit == expected_commit
    checkpoint, test = subprocess.check_output(
        ["git", "hash-object", "veros/checkpointing.py", kernel], text=True
    ).splitlines()
    assert test == spec["test_kernel_git_blob"]
    if stage == "baseline":
        assert checkpoint == subprocess.check_output(["git", "rev-parse", "HEAD:veros/checkpointing.py"], text=True).strip()
    else:
        assert checkpoint == spec["fixed_checkpoint_git_blob"]
    report = guarded(
        commands[stage],
        destination,
        timeout=budget[f"{stage}_timeout_seconds"],
        memory_mib=budget["process_memory_mib"],
        reserve_mib=budget["available_reserve_mib"],
    )
    report.update(command=commands[stage], commit=commit, checkpoint_blob=checkpoint, test_blob=test, stage=stage)
    with destination.open("w") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps(report), flush=True)
