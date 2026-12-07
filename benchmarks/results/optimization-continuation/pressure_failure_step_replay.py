"""Replay the exact failed GPU ocean step with only the pressure gate fix."""

from pathlib import Path
import hashlib
import json
import os
import shutil
import sys
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "consistent-tke-solver-failure-recovery/result.json"
recovery = json.loads(parent.read_text())
assert recovery["status"] == "reproduced"
prior = json.loads(Path(recovery["parent"]["path"]).read_text())
annual = json.loads(Path(prior["parent"]["path"]).read_text())
physics_parent = Path(annual["physics_parent"]["path"]).parent / "physics"
directory = root / "pressure-failure-step-replay"
assert not directory.exists()
directory.mkdir()
physics = directory / "physics"
shutil.copytree(physics_parent, physics, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
changed = "veros/core/external/solvers/scipy_jax.py"
for name, digest in recovery["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
(physics / changed).write_bytes(Path(changed).read_bytes())
changes = [name for name, digest in recovery["provenance"]["source_sha256"].items()
           if name.startswith("veros/") and hashlib.sha256((physics / name).read_bytes()).hexdigest() != digest]
assert changes == [changed], changes
sys.path.insert(0, str(physics))
os.environ.update(
    JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
    JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu",
)
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = dict(recovery["config"], steps=1, spinup_steps=0)
output = directory / "result.json"
report = dict(
    status="running", config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"), changed_sources=changes,
    adopted=False, completed_case=False, snapshots=[], checks=[],
    scope="Exact saved pre-failure GPU carry, parameters, settings and prototype physics, changing "
    "only pressure fallback selection. Native failure/status and finite complete-state checks for "
    "one step followed by forward continuation to response day 960. No AD trajectory claim.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    provider.activate("forward")
    template, parameter_template = provider.controls(jnp.zeros(4), 0, 0)
    assert dict(ocean.sim.state.settings.items()) == prior["response_settings"]
    before = next(row for row in recovery["snapshots"] if row["case"].endswith("-before"))
    path = Path(before["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before["sha256"]
    with np.load(path) as data:
        carry = ocean.prepared.replace_variables(
            template, **{name: jnp.asarray(data[name]) for name in template.variables.fields()}
        )._replace(failure_code=jnp.asarray(data["failure_code"]), failed_iteration=jnp.asarray(data["failed_iteration"]))
        parameters = {name: jnp.asarray(data["parameter_" + name]) if value is not None else None
                      for name, value in parameter_template.items()}
    for step in range(before["step"] + 1, 961):
        carry, _ = ocean.prepared.step(carry, parameters=parameters)
        ocean.prepared.check_status(carry)
        if step in (recovery["failure_step"], 960):
            for name, value in carry.variables.items():
                if jnp.issubdtype(value.dtype, jnp.inexact):
                    assert np.isfinite(np.asarray(value)).all(), name
            snapshot = directory / f"state-{step}.npz"
            arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
            arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
            arrays.update({"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None})
            np.savez_compressed(snapshot, **arrays)
            report["snapshots"].append(dict(step=step, path=str(snapshot), sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()))
            report["checks"].append(dict(name="native step status and finite complete carry", step=step, passed=True))
            save()
    report.update(status="passed", final_response_step=960, devices=[str(value) for value in jax.devices()])
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
