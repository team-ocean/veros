"""Check the grid-error objective at the declared local preparation state."""

from pathlib import Path
import hashlib
import time

import numpy as np

from benchmarks.ad_demos.baseline import configure

configure("cpu")

import jax.numpy as jnp

from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import Checks, gradient_checks
from benchmarks.ad_demos.finite_response import ControlObjective
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean

root = Path(__file__).parent
output = root / "global-geometry-prepared-accuracy.json"
assert not output.exists()
started = time.perf_counter()
config = dict(
    setup="global_4deg",
    physics="default",
    mode="study",
    steps=1,
    spinup_steps=0,
    neutral_policy="nonstable",
    ram_checkpoints=4,
    disk_checkpoints=0,
    device="cpu",
)
report = dict(
    status="running",
    phase="setup",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=root / (output.stem + "-sources")),
    scope="Original scalar grid-error gradient gates at the local geometry case's native preparation state. "
    "The complete one-control Jacobian supplies its transpose. No global fine-state checkpoint VJP or "
    "full geometry fit acceptance is inferred.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


checks = Checks(on_update=save)
report.update(checks=checks.items, metrics=checks.metrics)
save()
try:
    ocean = ResearchOcean(config, CASES["geometry_local"])
    checks.metrics.update(
        prepared_time_seconds=float(ocean.initial.variables.time),
        prepared_steps=int(ocean.initial.variables.itt),
        model_settings=dict(ocean.sim.state.settings.items()),
    )

    def result(point):
        carry, parameters = ocean.controls(jnp.zeros(16).at[14].set(point[0]))
        return ocean.prepared.grid_reference_error(
            carry, parameters=parameters, refinement=2, response="local", steps=1
        )

    point = jnp.asarray([0.2])
    report["phase"] = "canonical_reference"
    save()
    reference = result(point)
    report["initial"] = {key: np.asarray(value).tolist() for key, value in reference.items()}
    checks.require("finite independent reference", bool(np.isfinite(reference["error"])), report["initial"])
    checks.close("physical initial and projected inventories", reference["remap_budget_residual"], 0, atol=1e-8)
    checks.close("projection physical geometry", reference["projection_geometry_residual"], 0, atol=1e-8)
    report["phase"] = "original_gradient_gates"
    save()
    value, gradient = gradient_checks(ControlObjective(lambda z: result(z)["error"]), point, checks)
    report.update(value=value, gradient=np.asarray(gradient).tolist(), phase="complete")
    report["status"] = "passed" if all(check["passed"] for check in checks.items) else "failed"
except Exception as error:
    import traceback

    report.update(
        status="error",
        error=dict(type=type(error).__name__, message=str(error)),
        traceback=traceback.format_exc(),
    )
    save()
    raise
save()
print(dict(status=report["status"], seconds=report["seconds"], checks=checks.items))
