"""Resolve a corrected-domain fine seasonal state before stability products."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

from benchmarks.ad_demos.baseline import configure

configure("cpu")

import jax.numpy as jnp

from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.grid_reference import horizontal_alignment_residual, refined_horizontal_origins
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean, YEAR
from veros.ocean_response import OceanMap, canonical

root = Path(__file__).parent
output = root / "aligned-fine-seasonal-root.json"
assert not output.exists()
started = time.perf_counter()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


parent = root / "aligned-equilibrium-progress-current.json"
prior = json.loads(parent.read_text())
record = prior["state_gate"]["verified_state"]
snapshot = Path(record["path"])
assert reference(snapshot)["sha256"] == record["sha256"]
with np.load(snapshot) as data:
    state, saved_inputs = data["state"], data["inputs"]
config = dict(
    setup="adjusted_basin",
    physics="fixed",
    mode="study",
    steps=None,
    spinup_steps=0,
    neutral_policy="nonstable",
    ram_checkpoints=64,
    disk_checkpoints=0,
    device="cpu",
)
report = dict(
    status="running",
    phase="setup",
    config=config,
    parent=reference(parent),
    warm_start=record,
    producer=reference(Path(__file__)),
    provenance=collect(config, source_directory=root / (output.stem + "-sources")),
    stages=[],
    native_forward_steps=0,
    scope="Corrected-domain seasonal full-state solve with native time-varying forcing, using the corrected "
    "equilibrium candidate only as a warm start. At most eight annual maps and one independent serialized "
    "verification are allowed. The original seasonal state gate is 0.1 * 1e-9. No stability, sensitivity, "
    "reference-target or full closure acceptance follows from state convergence alone.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(config, CASES["closure_seasonal"])
    settings = dict(ocean.sim.state.settings.items())
    settings.update(
        nx=16,
        ny=20,
        nz=8,
        dt_tracer=10800.0,
        dt_mom=150.0,
        **refined_horizontal_origins(ocean.initial.variables, ocean.sim.state.settings, 2),
    )
    fine = type(ocean.sim)(override=settings)
    fine.setup()
    prepared = fine.prepare_integrator(record_diagnostics=(), checkpoint=True)
    initial = canonical(prepared, prepared.pack(fine.state))
    alignment = float(
        horizontal_alignment_residual(
            ocean.initial.variables,
            initial.variables,
            refinement=2,
            coord_degree=False,
            metres_per_degree=settings["degtom"],
        )
    )
    assert alignment <= 1e-10
    adapter = OceanMap(prepared, {}, lambda carry: jnp.zeros(1), period_steps=round(YEAR / settings["dt_tracer"]))
    inputs = np.asarray(adapter.inputs.pack((initial, {})))
    np.testing.assert_array_equal(inputs, saved_inputs)
    report.update(
        horizontal_alignment_relative_error=alignment,
        period_steps=adapter.period_steps,
        period_seconds=YEAR,
        state_dimension=adapter.state.size,
        phase="annual_maps",
    )
    save()
    converged = False
    for cycle in range(8):
        image = np.asarray(adapter.mapping(state, inputs))
        report["native_forward_steps"] += adapter.period_steps
        residual = float(np.max(abs(image - state)))
        target = root / f"aligned-fine-seasonal-root-cycle-{cycle}.npz"
        np.savez_compressed(target, state=state, inputs=inputs, mapped_state=image)
        report["stages"].append(dict(cycle=cycle, residual=residual, snapshot=reference(target)))
        report.update(residual=residual, state_snapshot=reference(target))
        save()
        if residual < 1e-10:
            converged = True
            break
        state = image
    report["root_converged"] = converged
    if converged:
        report["phase"] = "serialized_verification"
        save()
        with np.load(target) as data:
            point = data["state"]
        checked_image = np.asarray(adapter.mapping(point, inputs))
        report["native_forward_steps"] += adapter.period_steps
        checked_residual = float(np.max(abs(checked_image - point)))
        np.testing.assert_array_equal(checked_image, image)
        assert checked_residual < 1e-10
        report["independent_state_residual"] = checked_residual
    report.update(status="measured", phase="complete")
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
print({key: report.get(key) for key in ("status", "seconds", "residual", "root_converged", "stages")})
