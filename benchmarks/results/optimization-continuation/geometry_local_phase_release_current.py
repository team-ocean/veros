"""Run the complete local geometry program with deferred control pullbacks."""

from pathlib import Path
import hashlib
import json
import time
import traceback

from benchmarks.ad_demos.baseline import configure

configure("cpu")

import jax
import jax.numpy as jnp
from benchmarks.ad_demos import research

from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research import run
from veros.checkpointing import CheckpointedIntegrator

root = Path(__file__).parent
directory = root / "geometry-local-phase-release-current"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
verification = root / "global-phase-release-verification.json"
native = json.loads(verification.read_text())
assert native["status"] == "passed" and native["pytest_exit_code"] == 0
config = dict(
    setup="global_4deg", mode="study", physics="default", device="cpu", steps=1,
    spinup_steps=0, neutral_policy="nonstable", ram_checkpoints=4, disk_checkpoints=0,
    artifact_directory=str(directory),
)
report = dict(
    status="running", phase="setup", demo="geometry_local", config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"), checkpoint_events=[],
    scope="Complete original local geometry case with the declared twelve-step preparation, four forcing "
    "phases, inverse fit, independent grid-error optimization, bounded depth design and discrete realization. "
    "Control pullbacks are created after checkpoint gradients rather than kept live through their execution. "
    "Completed phase states are released before constructing the next control map. The parent inverse controls are a warm start only; every numerical and scientific check is evaluated afresh. "
    "All original gates remain active.",
)
assert native["provenance"]["source_sha256"]["benchmarks/ad_demos/finite_response.py"] == (
    report["provenance"]["source_sha256"]["benchmarks/ad_demos/finite_response.py"]
)
report["phase_release_verification"] = dict(
    path=str(verification.resolve()), sha256=hashlib.sha256(verification.read_bytes()).hexdigest()
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


checks = Checks(on_update=save)
report.update(checks=checks.items, metrics=checks.metrics)
save()
parent = root / "geometry-local-deferred/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "error" and "Taylor remainder" in prior["error"]
report["warm_start_parent"] = dict(path=str(parent.resolve()), sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
report["warm_start_controls"] = prior["metrics"]["fitted"]
original_optimizer = research.multistart_least_squares

def warm_optimizer(residual, point, **kwargs):
    assert point.size == 4 and bool(jnp.all(point == 0))
    return original_optimizer(residual, jnp.asarray(report["warm_start_controls"], dtype=point.dtype), **kwargs)

research.multistart_least_squares = warm_optimizer
original = CheckpointedIntegrator.value_and_grad


def measured_checkpoint(self, *args, **kwargs):
    event = dict(index=len(report["checkpoint_events"]), status="running", steps=kwargs.get("n_steps"))
    report["checkpoint_events"].append(event)
    report["phase"] = "checkpoint_gradient"
    save()
    begin = time.perf_counter()
    result = original(self, *args, **kwargs)
    jax.block_until_ready((result.gradient, result.parameter_gradient))
    event.update(status="complete", seconds=time.perf_counter() - begin)
    report["phase"] = "checkpoint_complete"
    save()
    return result


CheckpointedIntegrator.value_and_grad = measured_checkpoint
try:
    run("geometry_local", config, checks)
    report.update(status="passed" if all(check["passed"] for check in checks.items) else "failed", completed_case=True)
    report["phase"] = "complete"
except Exception as error:
    report.update(status="error", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
save()
print(dict(status=report["status"], seconds=report["seconds"], checks=len(checks.items), error=report.get("error")))
