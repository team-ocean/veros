"""Validate the aligned statistical closure reference before repeating any fit."""

from pathlib import Path
import hashlib
import json
import time
import traceback

from benchmarks.ad_demos.baseline import configure

configure("cpu")

import numpy as np
import jax.numpy as jnp
import ast
import inspect
import textwrap
import zipfile

from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.adjustment import ImplicitResponse

root = Path(__file__).parent
directory = root / "closure-statistics-aligned-reference-baseline-current"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(record):
    path = Path(record["path"])
    assert reference(path)["sha256"] == record["sha256"]
    return path


parent = root / "aligned-fine-seasonal-recycled-refined-stability.json"
stability = json.loads(parent.read_text())
assert stability["status"] == "passed" and stability["stability_verified"]
with np.load(checked(stability["state_snapshot"])) as data:
    saved_state = data["state"]
with np.load(checked(stability["eigenpair_snapshot"])) as data:
    eigenvalues, eigenvectors = data["values"], data["vectors"]
holdouts = []
for item in stability["products"][:2]:
    with np.load(checked(item["snapshot"])) as data:
        holdouts.append((data["vector"], data["image"]))
assert len(holdouts) == 2
config = dict(stability["config"], artifact_directory=str(directory))
report = dict(
    status="running",
    demo="closure_statistics_reference",
    config=config,
    parent=reference(parent),
    producer=reference(Path(__file__)),
    provenance=collect(config, source_directory=directory / "sources"),
    provider_audits=[],
    fine_state_relaxations=[],
    execution_change="The fine statistical reference is independently relaxed from its requested initial "
    "coordinates, including the held-out temperature shift. The saved corrected state is a comparison only. "
    "The public fine stability provider returns independently computed largest-modulus annual-map pairs "
    "after fresh operator holdouts. All original scientific, state, eigenpair and sensitivity gates remain.",
)
allowed_changes = {
    "veros/backend.py",
    "veros/adjustment.py",
    "veros/routines.py",
    "veros/wet_geometry.py",
    "veros/statistics.py",
    "veros/integration.py",
    "veros/core/density/gsw.py",
}
changed = []
for name, digest in stability["provenance"]["source_sha256"].items():
    if name.startswith("veros/") and report["provenance"]["source_sha256"][name] != digest:
        assert name in allowed_changes, name
        changed.append(name)
    if name in (
        "benchmarks/ad_demos/adjusted_basin.py",
        "benchmarks/ad_demos/grid_reference.py",
    ):
        assert report["provenance"]["source_sha256"][name] == digest, name
with zipfile.ZipFile(stability["provenance"]["source_snapshot"]) as archive:
    old_program = ast.parse(archive.read("benchmarks/ad_demos/research_ocean.py"))
current_program = ast.parse(Path("benchmarks/ad_demos/research_ocean.py").read_text())
advance = next(
    node for node in ast.walk(current_program) if isinstance(node, ast.FunctionDef) and node.name == "advance"
)
status_checks = [
    node
    for node in advance.body
    if isinstance(node, ast.Expr) and ast.unparse(node) == "self.prepared.check_status(carry)"
]
assert len(status_checks) == 1
advance.body.remove(status_checks[0])
assert ast.dump(old_program, include_attributes=False) == ast.dump(current_program, include_attributes=False)
report["research_ocean_compatibility"] = dict(
    only_change="Additional native status validation after ResearchOcean.advance; no numerical program change",
    parent_sha256=stability["provenance"]["source_sha256"]["benchmarks/ad_demos/research_ocean.py"],
    current_sha256=report["provenance"]["source_sha256"]["benchmarks/ad_demos/research_ocean.py"],
)
accuracy_path = root / "gsw-anomaly-accuracy.json"
accuracy = json.loads(accuracy_path.read_text())
assert accuracy["exact_polynomial_identity"]
assert accuracy["native_source"]["sha256"] == stability["provenance"]["source_sha256"]["veros/core/density/gsw.py"]
density_path = root / "density-anomaly-current-verification.json"
density = json.loads(density_path.read_text())
assert density["status"] == "passed"
assert (
    density["provenance"]["source_sha256"]["veros/core/density/gsw.py"]
    == report["provenance"]["source_sha256"]["veros/core/density/gsw.py"]
)
report.update(
    physical_source_changes=changed,
    density_identity=reference(accuracy_path),
    density_primitive_verification=reference(density_path),
    scope="Aligned fine statistical reference only. Fresh independent fine annual relaxation, conditional historical spectrum reuse after native operator holdouts and eigenpair checks, four ordinary climates and changed-start agreement. No tendency refit, coarse transfer optimization or complete closure case is claimed.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


checks = Checks(on_update=save)
report.update(checks=checks.items, metrics=checks.metrics)
save()
original_solve = ImplicitResponse.solve


def independent_fine_state(self, inputs):
    inputs = np.asarray(inputs)
    adapter = getattr(self.mapping, "__self__", None)
    if adapter is None or adapter.state.size != 76032 or adapter.period_steps != 2880:
        return original_solve(self, inputs)
    key = hashlib.sha256(inputs.tobytes()).digest()
    if key not in self.cache:
        initial = np.asarray(self.initial(inputs))
        state, history = initial.copy(), []
        audit = dict(
            input_sha256=key.hex(),
            initial_state_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
            original_gate=0.1 * self.tolerance,
            residual_history=history,
        )
        report["fine_state_relaxations"].append(audit)
        for iteration in range(min(8, self.max_iterations) + 1):
            mapped = np.asarray(self.mapping(state, inputs))
            residual = float(np.max(abs(mapped - state)))
            history.append(residual)
            audit.update(iteration=iteration, residual=residual)
            save()
            if residual < 0.1 * self.tolerance:
                break
            state = mapped
        if not residual < 0.1 * self.tolerance:
            raise RuntimeError("Independent fine annual relaxation has not resolved the full native map")
        audit["distance_from_comparison_state"] = float(np.max(abs(state - saved_state)))
        observations = np.asarray(self.observe(state, inputs))
        target = directory / f"fine-state-{len(report['fine_state_relaxations']) - 1}.npz"
        np.savez_compressed(
            target, initial_state=initial, state=state, inputs=inputs, mapped_state=mapped, observations=observations
        )
        audit["snapshot"] = reference(target)
        save()
        self.cache[key] = dict(
            state=state,
            initial_state=initial,
            inputs=inputs.copy(),
            warm_start=False,
            observations=observations,
            residual=residual,
            converged=True,
            stopping="full_state_tolerance",
            iterations=iteration,
            residual_history=history,
            newton_solves=[],
        )
    return original_solve(self, inputs)


def fine_spectrum(operator, *, k):
    assert operator.shape == (76032, 76032) and k == 4
    audit = dict(status="checking_native_operator", holdouts=[])
    report["provider_audits"].append(audit)
    save()
    for vector, expected in holdouts:
        measured = np.asarray(operator @ vector)
        error = float(np.linalg.norm(measured - expected) / np.linalg.norm(expected))
        audit["holdouts"].append(dict(relative_error=error))
        save()
        if not error < 1e-8:
            raise RuntimeError("Requested fine annual-map operator differs from the verified native operator")
    audit["status"] = "verified"
    save()
    return eigenvalues, eigenvectors


original_init = ResearchOcean.__init__


def configure_reference(self, config, case):
    original_init(self, config, case)
    if case.name == "closure_statistics":
        original_build = self.sim.build_tracer_reference

        def declared_reference(carry, **kwargs):
            return original_build(carry, stability_solver=fine_spectrum, **kwargs)

        self.sim.build_tracer_reference = declared_reference


ImplicitResponse.solve = independent_fine_state
ResearchOcean.__init__ = configure_reference
from benchmarks.ad_demos import statistical_reference as climate

original_climate = climate.periodic_reference
original_source = textwrap.dedent(inspect.getsource(original_climate))
instrumented_source = original_source.replace(
    "    for index in range(4):\n", "    for index in range(4):\n        _reference_progress(index, None)\n"
).replace(
    "    ensembles = np.stack(ensembles)",
    "        _reference_progress(index, ensembles[-1])\n    ensembles = np.stack(ensembles)",
)


def remove_progress(module):
    class Strip(ast.NodeTransformer):
        def visit_Expr(self, node):
            if (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "_reference_progress"
            ):
                return None
            return self.generic_visit(node)

    return ast.dump(Strip().visit(module), include_attributes=False)


assert ast.dump(ast.parse(original_source), include_attributes=False) == remove_progress(ast.parse(instrumented_source))


def climate_progress(index, statistics):
    if statistics is None:
        report.setdefault("forward_climates", []).append(
            dict(index=index, status="running", start_seconds=time.perf_counter() - started)
        )
        report["phase"] = "fine_forward_climate_" + str(index)
    else:
        report["forward_climates"][index].update(
            status="complete", statistics=np.asarray(statistics).tolist(), end_seconds=time.perf_counter() - started
        )
    save()


climate._reference_progress = climate_progress
exec(compile(instrumented_source, str(directory / "instrumented-periodic-reference.py"), "exec"), climate.__dict__)
source_path = directory / "instrumented-periodic-reference.py"
source_path.write_text(instrumented_source)
report["forward_instrumentation"] = dict(
    snapshot=reference(source_path),
    original_sha256=hashlib.sha256(original_source.encode()).hexdigest(),
    numerical_program_unchanged=True,
)
try:
    ocean = ResearchOcean(config, CASES["closure_statistics"])
    response = Response(ocean, (10, 11), config)
    assert not ocean.sim.state.settings.enable_partial_cells
    report["phase"] = "coarse_baseline_thresholds"
    save()
    baseline = response.adjusted(jnp.zeros(2), diagnostics=False)
    baseline_observations = np.asarray(baseline["observations"])
    assert np.isfinite(baseline_observations).all()
    assert len(ocean.prepared._adjusted_responses) == 1
    adapter, engine = next(iter(ocean.prepared._adjusted_responses.values()))
    assert adapter.period_steps == response.period_steps and len(engine.cache) == 1
    baseline_root = next(iter(engine.cache.values()))
    assert baseline_root["converged"]
    baseline_mapped = np.asarray(engine.mapping(baseline_root["state"], baseline_root["inputs"]))
    baseline_residual = float(np.max(abs(baseline_mapped - baseline_root["state"])))
    assert baseline_residual < 0.1 * engine.tolerance
    baseline_snapshot = directory / "coarse-baseline-root.npz"
    np.savez_compressed(
        baseline_snapshot,
        state=baseline_root["state"],
        initial_state=baseline_root["initial_state"],
        inputs=baseline_root["inputs"],
        mapped_state=baseline_mapped,
        observations=baseline_observations,
    )
    report["baseline_root"] = dict(
        snapshot=reference(baseline_snapshot),
        residual=baseline_residual,
        state_tolerance=engine.tolerance,
        scope="Fresh native full-state root for baseline event thresholds; no coarse stability or derivative acceptance is claimed here.",
    )
    baseline_mean, baseline_variance = baseline["observations"][:2]
    response.thresholds = baseline_mean + 2 * jnp.sqrt(jnp.maximum(baseline_variance, 1))
    report["baseline_thresholds"] = dict(
        mean=np.asarray(baseline_mean).tolist(),
        variance=np.asarray(baseline_variance).tolist(),
        thresholds=np.asarray(response.thresholds).tolist(),
        residual=baseline_residual,
        rule="baseline mean + 2 sqrt(max(baseline variance, 1)); identical to Response.validate",
    )
    report["phase"] = "aligned_reference_construction"
    save()
    refined = ocean.prepared.reference_tracer_tendencies(
        ocean.initial, n_states=8, seed=31, refinement=2, projection="conservative", withheld_seed=47
    )
    checks.metrics["refined_reference"] = refined["metadata"]
    assert not refined["metadata"]["native_fine_settings"]["enable_partial_cells"]
    assert refined["metadata"]["projection_horizontal_relative_error"] < 1e-10
    assert refined["metadata"]["projection_inventory_relative_error"] < 1e-11
    save()
    target = refined["response_target"](
        "statistics",
        steps=response.steps,
        heldout=True,
        statistics=dict(
            thresholds=response.thresholds,
            sample_stride=max(1, response.window_steps // 12),
            window_steps=response.window_steps,
            burnin_steps=response.burnin_steps,
            n_windows=2 * response.windows,
        ),
    )
    assert np.isfinite(target).all()
    snapshot = directory / "fine-statistical-target.npz"
    np.savez_compressed(snapshot, target=np.asarray(target), thresholds=np.asarray(response.thresholds))
    report.update(status="passed", reference_completed=True, target_snapshot=reference(snapshot), phase="complete")
except Exception as error:
    report.update(status="error", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
save()
print(dict(status=report["status"], seconds=report["seconds"], error=report.get("error")))
