"""Test circulation-objective curvature above the retained state-solve noise scale."""
from pathlib import Path
import gc
import hashlib
import json
import time
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure("cpu")
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from veros.ocean_response import OceanMap, canonical
root = Path(__file__).parent
output = root / "equilibrium-rollout-taylor-probe.json"
assert not output.exists()
started = time.perf_counter()
def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(record):
    path = Path(record["path"])
    assert reference(path)["sha256"] == record["sha256"]
    return path
parent = root / "closure-equilibrium-aligned-density/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "error" and "Taylor remainder" in prior["error"]
audit = prior["metrics"]["gradient_audits"][-1]
directory = root / "equilibrium-rollout-taylor-probe"
directory.mkdir()
config = dict(prior["config"], artifact_directory=str(directory))
report = dict(status="running", phase="reference", config=config, parent=reference(parent), producer=reference(Path(__file__)),
    provenance=collect(config, source_directory=directory / "sources"), samples=[], new_derivative_products=0,
    scope="Coarser ordinary probes at the saved fitted circulation objective. A freshly checked component root supplies the fine comparison target; starting-state independence is not re-established here. Physical sources and canonical primal are checked before reusing the parent derivative. No inverse fit, spectrum or full closure acceptance is repeated or inferred.")
def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)
save()
try:
    required = [n for n in prior["provenance"]["source_sha256"] if n.startswith("veros/")]
    required += ["benchmarks/ad_demos/" + n + ".py" for n in ("research_ocean", "adjusted_basin", "tracer_reference", "grid_reference", "responses")]
    assert all(report["provenance"]["source_sha256"][n] == prior["provenance"]["source_sha256"][n] for n in required)
    ocean = ResearchOcean(config, CASES["closure_equilibrium"])
    comparison = ocean.prepared.reference_tracer_tendencies(ocean.initial, n_states=8, seed=31, refinement=2, projection="conservative", withheld_seed=47)
    function = comparison["response_target"]
    environment = dict(zip(function.__code__.co_freevars, (cell.cell_contents for cell in function.__closure__)))
    fine, fine_initial, project = (environment[n] for n in ("fine", "fine_initial", "project"))
    adapter = OceanMap(fine, {}, lambda c: jnp.zeros(1))
    inputs = adapter.inputs.pack((canonical(fine, fine_initial), {}))
    root_report = root / "aligned-fine-equilibrium-density-root.json"
    state_record = json.loads(root_report.read_text())["state_snapshot"]
    with np.load(checked(state_record)) as data:
        state = data["state"]
    mapped = np.asarray(adapter.mapping(state, inputs))
    residual = float(np.max(abs(mapped - state)))
    assert residual < 1e-12
    carry, _ = adapter.construct(state, inputs)
    target = np.asarray(ocean.observe(project(carry)))
    report.update(fine_root=reference(root_report), component_fine_residual=residual)
    target_path = directory / "fine-observations.npz"
    np.savez_compressed(target_path, observations=target)
    report["target_snapshot"] = reference(target_path)
    report["phase"] = "coarse_forwards"
    save()
    del comparison, function, environment, fine, fine_initial, project, adapter, carry, inputs, mapped
    jax.clear_caches()
    gc.collect()
    response = Response(ocean, (10, 11), config)
    point, direction = jnp.asarray(audit["point"]), jnp.asarray(audit["direction"])
    baseline = response.values(jnp.zeros(2), heldout=True)
    scale = jnp.maximum(jnp.abs(target - baseline), 1e-3)
    def loss(z):
        return float(jnp.mean(((response.values(z, heldout=True) - target) / scale) ** 2))
    value = loss(point)
    report.update(value=value, parent_value=audit["value"], derivative=audit["derivative"])
    save()
    assert np.isclose(value, audit["value"], rtol=1e-10, atol=1e-9)
    for epsilon in (0.1, 0.03):
        plus, minus = loss(point + epsilon * direction), loss(point - epsilon * direction)
        difference = (plus - minus) / (2 * epsilon)
        report["samples"].append(dict(epsilon=epsilon, plus=plus, minus=minus, difference=difference,
            matched=bool(np.isclose(difference, audit["derivative"], rtol=2e-3, atol=1e-8)), remainder=abs(plus - value - epsilon * audit["derivative"])))
        save()
    a, b = report["samples"]
    order = float(np.log(a["remainder"] / b["remainder"]) / np.log(a["epsilon"] / b["epsilon"]))
    report.update(status="measured", phase="complete", order=order, coarser_taylor_passed=1.7 < order < 2.3,
        coarser_plateau_passed=all(s["matched"] for s in report["samples"]))
except Exception as error:
    import traceback
    report.update(status="error", error=dict(type=type(error).__name__, message=str(error)), traceback=traceback.format_exc())
    save()
    raise
save()
print({k: report.get(k) for k in ("status", "seconds", "order", "coarser_taylor_passed", "coarser_plateau_passed")})
