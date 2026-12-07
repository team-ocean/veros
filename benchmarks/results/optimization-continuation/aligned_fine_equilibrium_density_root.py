"""Check the corrected equilibrium candidate with the production density arithmetic."""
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
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.ocean_response import OceanMap, canonical

root = Path(__file__).parent
output = root / "aligned-fine-equilibrium-density-root.json"
assert not output.exists()
started = time.perf_counter()
def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(record):
    p = Path(record["path"])
    assert reference(p)["sha256"] == record["sha256"]
    return p
parent = root / "aligned-fine-equilibrium-centered-density.json"
prior = json.loads(parent.read_text())
assert prior["root_converged"] and not prior["original_arithmetic_root_verified"]
verification = root / "density-anomaly-current-verification.json"
assert json.loads(verification.read_text())["status"] == "passed"
with np.load(checked(prior["state_snapshot"])) as data:
    state, old_inputs = data["state"], data["inputs"]
report = dict(status="running", phase="setup", config=prior["config"], parent=reference(parent),
    producer=reference(Path(__file__)), density_verification=reference(verification),
    provenance=collect(prior["config"], source_directory=root / (output.stem + "-sources")),
    state_tolerance=1e-12, native_forward_steps=0,
    scope="Fresh production full-state native equilibrium checks at the prototype warm start. Fresh physical inputs and aligned domain are verified. No monkeypatch, tolerance change, stability, sensitivity or complete closure acceptance is used.")
def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)
save()
try:
    ocean = ResearchOcean(prior["config"], CASES["closure_equilibrium"])
    settings = dict(ocean.sim.state.settings.items())
    settings.update(nx=16, ny=20, nz=8, dt_tracer=10800., dt_mom=150.,
        **refined_horizontal_origins(ocean.initial.variables, ocean.sim.state.settings, 2))
    fine = type(ocean.sim)(override=settings)
    fine.setup()
    prepared = fine.prepare_integrator(record_diagnostics=(), checkpoint=True)
    initial = canonical(prepared, prepared.pack(fine.state))
    adapter = OceanMap(prepared, {}, lambda c: jnp.zeros(1))
    inputs = np.asarray(adapter.inputs.pack((initial, {})))
    old_carry, old_parameters = adapter.inputs.unpack(jnp.asarray(old_inputs))
    assert old_parameters == {}
    changes = {}
    for name, value in initial.variables.items():
        previous = np.asarray(getattr(old_carry.variables, name))
        if not np.array_equal(previous, np.asarray(value)):
            changes[name] = float(np.max(abs(previous - np.asarray(value))))
    assert set(changes) <= set(adapter.state.algebraic_fields), changes
    report["fresh_initial_algebraic_changes"] = changes
    alignment = float(horizontal_alignment_residual(ocean.initial.variables, initial.variables, refinement=2,
        coord_degree=False, metres_per_degree=settings["degtom"]))
    assert alignment <= 1e-10
    report.update(horizontal_alignment_relative_error=alignment, state_dimension=adapter.state.size,
        input_dimension=inputs.size, phase="native_checks")
    save()
    images = [np.asarray(adapter.mapping(state, inputs)) for _ in range(3)]
    report["native_forward_steps"] += len(images)
    residuals = [float(np.max(abs(image - state))) for image in images]
    for image in images[1:]:
        np.testing.assert_array_equal(image, images[0])
    target = root / "aligned-fine-equilibrium-density-root-state.npz"
    np.savez_compressed(target, state=state, inputs=inputs, mapped_state=images[0])
    report.update(state_snapshot=reference(target), independent_residuals=residuals, residual=max(residuals),
        root_converged=all(r < 1e-12 for r in residuals), status="measured", phase="complete")
except Exception as error:
    import traceback
    report.update(status="error", error=dict(type=type(error).__name__, message=str(error)), traceback=traceback.format_exc())
    save()
    raise
save()
print({k: report[k] for k in ("status", "root_converged", "residual", "seconds")})
