"""Recover a failed forward pressure solve without another AD trajectory."""

from pathlib import Path
import hashlib
import json
import os
import sys
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "consistent-tke-current-long-gpu/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "error" and "linear solver did not converge" in prior["error"]
annual_path = Path(prior["parent"]["path"])
assert hashlib.sha256(annual_path.read_bytes()).hexdigest() == prior["parent"]["sha256"]
annual = json.loads(annual_path.read_text())
physics = Path(annual["physics_parent"]["path"]).parent / "physics"
for name, digest in prior["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
directory = root / "consistent-tke-solver-failure-recovery"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
sys.path.insert(0, str(physics))
os.environ.update(
    JAX_PLATFORMS="cuda,cpu",
    XLA_PYTHON_CLIENT_PREALLOCATE="false",
    JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu",
)
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = dict(prior["config"], steps=960, spinup_steps=0)
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    trials=[],
    snapshots=[],
    new_ad_trajectories=0,
    adopted=False,
    scope="Forward-only replay in original audit order from exact year-one GPU checkpoints. Check "
    "status every step and retain both sides of the first solver failure. No tolerance or physics changes.",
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
    found = False

    def snapshot(label, step, carry, parameters):
        path = directory / f"state-{step}-{label}.npz"
        arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update(
            {"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None}
        )
        np.savez_compressed(path, **arrays)
        report["snapshots"].append(
            dict(case=label, step=step, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        )

    for label in ("base", "plus-0", "minus-0", "plus-1", "minus-1", "plus-2", "minus-2"):
        reference = next(row for row in annual["state_snapshots"] if row["step"] == 360 and row["case"] == label)
        assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
        with np.load(reference["path"]) as data:
            carry = ocean.prepared.replace_variables(
                template, **{name: jnp.asarray(data[name]) for name in template.variables.fields()}
            )._replace(
                failure_code=jnp.asarray(data["failure_code"]), failed_iteration=jnp.asarray(data["failed_iteration"])
            )
            parameters = {
                name: jnp.asarray(data["parameter_" + name]) if value is not None else None
                for name, value in parameter_template.items()
            }
        trial = dict(case=label, restart=reference, status="running", step=360)
        report["trials"].append(trial)
        save()
        for step in range(361, 961):
            before = carry
            carry, _ = ocean.prepared.step(carry, parameters=parameters)
            code = int(carry.failure_code)
            trial["step"] = step
            if code:
                trial.update(status="native_failure", failure_code=code, failed_iteration=int(carry.failed_iteration))
                snapshot(label + "-before", step - 1, before, parameters)
                snapshot(label + "-failed", step, carry, parameters)
                solver = ocean.prepared._template._linear_solver
                diags, offsets, boundary_mask, rhs_scale = solver._coefficients
                target = directory / "pressure-coefficients.npz"
                coefficients = {f"diagonal_{index}": np.asarray(value) for index, value in enumerate(diags)}
                coefficients.update(
                    offsets=np.asarray(offsets),
                    boundary_mask=np.asarray(boundary_mask),
                    rhs_scale=np.asarray(rhs_scale),
                )
                np.savez_compressed(target, **coefficients)
                report["pressure_coefficients"] = dict(
                    path=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest()
                )
                report.update(
                    status="reproduced",
                    failing_case=label,
                    failure_step=step,
                    failure_code=code,
                    failed_iteration=int(carry.failed_iteration),
                )
                found = True
                save()
                break
            if step % 120 == 0:
                save()
        if found:
            break
        trial["status"] = "passed_window"
        save()
    if not found:
        report["status"] = "not_reproduced"
        save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
