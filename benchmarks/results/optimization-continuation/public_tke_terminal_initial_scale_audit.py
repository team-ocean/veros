"""Run the original initial-heat scale audit with verified grouped-product reuse."""

from pathlib import Path
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "public-tke-terminal-initial-jacobian/result.json"
previous = json.loads(parent.read_text())
assert previous["status"] == "passed"
assert all(row["passed"] for row in previous["checks"])
for name, digest in previous["provenance"]["source_sha256"].items():
    if name.startswith("veros/") or name.startswith("benchmarks/ad_demos/") and not name.endswith("/triage.py"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
directory = root / "public-tke-terminal-initial-scale-audit"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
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
from benchmarks.ad_demos.common import Checks, gradient_checks
from benchmarks.ad_demos.finite_response import ObservationFunction
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research import mean_feature
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = previous["config"]
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    evaluations=[],
    reused_evaluations=[],
    control_indices=[0, 1],
    completed_case=False,
    optimization_run=False,
    scope="Execute the original common.gradient_checks initial-state terminal heat audit, retaining its default coarse "
    "samples, conditional smaller samples, unchanged plateau/Taylor criteria and two extra fine scales. "
    "Reuse source-bound public zero-point two-column Jacobian, independent tangent and two complete initial "
    "pairs; every unmeasured control point runs a complete ordinary public trajectory with daily native "
    "status. This completes only the initial-heat numerical scale audit, not its optimization or full case.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


checks = Checks(on_update=save)
report["checks"], report["metrics"] = checks.items, checks.metrics
save()
try:
    case = CASES["perturbation_trajectory"]
    ocean = ResearchOcean(config, case)
    zero_path = Path(previous["parent"]["path"])
    assert hashlib.sha256(zero_path.read_bytes()).hexdigest() == previous["parent"]["sha256"]
    zero = json.loads(zero_path.read_text())
    reference = zero["initial_snapshot"]
    path = Path(reference["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["sha256"]
    with np.load(path) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    provider = Response(ocean, (0, 1), config).finite_provider()
    provider.activate("forward")
    point = jnp.zeros(2, dtype=jnp.float64)
    direction = jnp.asarray(previous["initial_direction"])
    baseline = zero["terminal_loss"]["baseline_heat"]
    gradient = jnp.asarray(previous["negative_heat_initial_gradient"])
    tangent = -previous["initial_directional_products"]["heat"][-1]

    def key(z):
        return tuple(np.asarray(z).tolist())

    values = {key(point): 0.0}
    for sample in previous["initial_pair_records"]:
        if sample["step"] != 3600:
            continue
        for sign, name in ((1, "plus"), (-1, "minus")):
            values[key(point + sign * sample["epsilon"] * direction)] = -(sample["heat_" + name] - baseline)

    class RecordedTerminal(ObservationFunction):
        gradient_method = "source-bound public grouped initial-control Jacobian"

        def __init__(self):
            pass

        def __call__(self, z):
            identity = key(z)
            if identity in values:
                report["reused_evaluations"].append(dict(controls=list(identity), loss=values[identity]))
                save()
                return jnp.asarray(values[identity])
            points = (z, 2 * point - z)
            evaluations = [dict(controls=list(key(p)), status="running", observations=[]) for p in points]
            report["evaluations"].extend(evaluations)
            save()
            carries, parameters = zip(*(provider.controls(p, 0, 0) for p in points))
            for step in range(1, 3601):
                carries = tuple(ocean.prepared.step(c, parameters=p)[0] for c, p in zip(carries, parameters))
                codes = np.asarray(jnp.stack([c.failure_code for c in carries]))
                if np.any(codes):
                    for carry in carries:
                        ocean.prepared.check_status(carry)
                if step % 360 == 0:
                    for evaluation in evaluations:
                        evaluation["step"] = step
                    save()
                    print(json.dumps(dict(completed_pairs=len(report["evaluations"]) // 2 - 1, step=step)), flush=True)
                if step in (1200, 2400, 3600):
                    for carry, evaluation in zip(carries, evaluations):
                        observation = ocean.observe(carry)
                        evaluation["observations"].append(
                            dict(
                                step=step,
                                heat=float(observation[ocean.heat_index]),
                                amoc=float(observation[ocean.amoc_index]),
                            )
                        )
            for p, carry, evaluation in zip(points, carries, evaluations):
                observation = ocean.observe(carry)
                loss = float(-(mean_feature(observation[None, :], ocean.heat_index, "trajectory") - baseline))
                values[key(p)] = loss
                evaluation.update(status="completed", loss=loss)
            save()
            return jnp.asarray(values[identity])

        def value_and_grad(self, z):
            assert key(z) == key(point)
            return jnp.asarray(0.0), gradient

        def jvp(self, z, dz):
            assert key(z) == key(point) and key(dz) == key(direction)
            return jnp.asarray(0.0), jnp.asarray(tangent)

    gradient_checks(RecordedTerminal(), point, checks, direction=direction, finer_scales=(3e-8, 1e-8))
    report.update(status="passed" if all(check["passed"] for check in checks.items) else "failed", phase="complete")
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
