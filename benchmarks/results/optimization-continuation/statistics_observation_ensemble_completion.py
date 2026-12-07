"""Complete the original nonlinear ensemble from verified archived-source records."""

from pathlib import Path
from copy import deepcopy
import hashlib
import json
import sys
import time
import traceback

root = Path(__file__).resolve().parent
paths = [
    root / name
    for name in (
        "statistics-observation/result.json",
        "statistics-observation-ensemble-plan.json",
        "statistics-observation-ensemble-profile-thresholds/result.json",
    )
]
parent, plan, profile = (json.loads(path.read_text()) for path in paths)
assert plan["status"] == profile["status"] == "passed"
assert (
    profile["parents"][0]["sha256"] == plan["parents"][0]["sha256"] == hashlib.sha256(paths[0].read_bytes()).hexdigest()
)
assert profile["evaluations"][0]["prefix_replay_passed"] and profile["evaluations"][0]["exact"]
assert profile["evaluations"][1]["index"] == 9 and profile["evaluations"][1]["status"] == "completed"
physics = Path(profile["frozen_source_directory"])
for name, digest in parent["provenance"]["source_sha256"].items():
    assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
sys.path.insert(0, str(physics))
try:
    import mpi4py

    mpi4py.rc.initialize = False
except ImportError:
    pass
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.research import control_indices
from benchmarks.ad_demos.matrix import CASES

directory = root / "statistics-observation-ensemble-completion"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
config = dict(parent["config"], artifact_directory=str(directory))
provenance = collect(config, source_directory=directory / "sources")
assert provenance["source_sha256"] == parent["provenance"]["source_sha256"]
assert provenance["native_extensions"] == parent["provenance"]["native_extensions"]
for name in ("jax", "jaxlib", "numpy", "scipy", "mpi4jax"):
    assert provenance["versions"][name] == parent["provenance"]["versions"][name]
report = deepcopy(parent)
for key in ("error", "traceback", "resource_budget", "probe_source_snapshot", "probe_source_sha256"):
    report.pop(key, None)
report.update(
    status="running",
    config=config,
    provenance=provenance,
    completed_case=False,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    retained_original_checks=20,
    completed_ensemble_samples=10,
    new_ensemble_records=[],
    original_target_failure_retained=True,
    scope="Staged completion of the original recorded-source observation_statistics program. Preserve "
    "all twenty original checks, the failed 20% target and nine original posterior climates. Reuse one "
    "new climate after an exact archived-source replay and run the other 54 ordinary climates with the "
    "same 64 seeded controls, thresholds, initial-state/phase seed and forward windows. No derivatives, "
    "state/stability solves or selection are repeated. This is historical basin support, not a fresh "
    "current-source batch, a passed information target or global/chaotic statistical support.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    path = Path(plan["arrays"]["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == plan["arrays"]["sha256"]
    with np.load(path) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    controls, full = arrays["controls"], arrays["full_controls"]
    ocean = ResearchOcean(config, CASES["observation_statistics"])
    response = Response(ocean, control_indices(CASES["observation_statistics"]), config)
    assert dict(ocean.sim.state.settings.items()) == parent["metrics"]["model_settings"]
    response.thresholds = jnp.asarray(parent["metrics"]["climate_event_thresholds"])
    original = [row for row in parent["forward_evaluations"] if row["seed"] == 71 and row["doubled"]]
    assert np.array_equal(response.thresholds, original[0]["thresholds"])
    assert response.window_steps == original[0]["window_steps"]
    assert response.burnin_steps == original[0]["burnin_steps"]
    assert response.windows * 2 == original[0]["n_windows"]
    statistics = [value for value in arrays["retained_statistics"]]

    def append(index, value, **detail):
        assert np.array_equal(response.full(jnp.asarray(controls[index])), full[index])
        row = dict(original[0], full_controls=full[index].tolist(), statistics=np.asarray(value).tolist())
        report["forward_evaluations"].append(row)
        report["new_ensemble_records"].append(
            dict(index=index, forward_row=len(report["forward_evaluations"]) - 1, **detail)
        )
        statistics.append(np.asarray(value))
        report["completed_ensemble_samples"] = len(statistics)
        save()

    append(9, np.asarray(profile["evaluations"][1]["statistics"]), reused_profile=True)
    for index in range(10, 64):
        report["active_ensemble_index"] = index
        save()
        begin = time.perf_counter()
        value = np.asarray(response.forward_statistics(jnp.asarray(controls[index]), seed=71, doubled=True))
        assert np.isfinite(value).all()
        append(index, value, seconds=time.perf_counter() - begin, reused_profile=False)
        print(json.dumps(dict(completed=len(statistics), total=64, seconds=time.perf_counter() - begin)), flush=True)
    statistics = np.stack(statistics)
    predictions = statistics[:, 0, ocean.amoc_index]
    bounds = arrays["confidence_bounds"]
    variance = float(np.var(predictions, ddof=1))
    passed = bool(bounds[0] <= variance <= bounds[1])
    report["checks"].append(
        dict(
            name="nonlinear future-transport ensemble variance",
            passed=passed,
            detail=dict(empirical=variance, confidence_bounds=bounds.tolist()),
        )
    )
    bound_path = Path(plan["parents"][1]["path"])
    assert hashlib.sha256(bound_path.read_bytes()).hexdigest() == plan["parents"][1]["sha256"]
    bound = json.loads(bound_path.read_text())
    matrix = np.asarray(bound["metrics"]["full_moment_jacobian"])[bound["metrics"]["candidate_rows"]]
    report["metrics"].update(
        selected_T_S_indices=arrays["selected"].tolist(),
        measurement_costs=list(range(1, 13)),
        correlated_errors=False,
        singular_values=np.linalg.svd(matrix, compute_uv=False).tolist(),
        future_transport_variance=arrays["variances"].tolist(),
        target_gradient=arrays["target_gradient"].tolist(),
        uncertainty_scope="local Gaussian control prior and T/S noise; nonlinear forward check",
        posterior_control_covariance=arrays["covariance"].tolist(),
        nonlinear_ensemble_controls=controls.tolist(),
        nonlinear_ensemble_seed=27,
    )
    path = directory / "complete-ensemble.npz"
    np.savez_compressed(
        path,
        statistics=statistics,
        predictions=predictions,
        controls=controls,
        full_controls=full,
        covariance=arrays["covariance"],
        confidence_bounds=bounds,
    )
    report["complete_ensemble"] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    report.update(
        status="passed" if all(check["passed"] for check in report["checks"]) else "failed", completed_case=True
    )
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
