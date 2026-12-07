"""Bounded Anderson refinement of a retained corrected-domain equilibrium."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

from benchmarks.ad_demos.baseline import configure

configure("cpu")

import jax.numpy as jnp

from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.grid_reference import refined_horizontal_origins
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.ocean_response import OceanMap

root = Path(__file__).parent
output = root / "aligned-fine-equilibrium-anderson.json"
assert not output.exists()
started = time.perf_counter()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


parent = root / "aligned-fine-equilibrium-continuity.json"
prior = json.loads(parent.read_text())
snapshot = Path(prior["selected"]["snapshot"]["path"])
assert reference(snapshot)["sha256"] == prior["selected"]["snapshot"]["sha256"]
with np.load(snapshot) as data:
    state, inputs, saved_image = data["state"], data["inputs"], data["mapped_state"]

report = dict(
    status="running",
    phase="setup",
    config=prior["config"],
    parent=reference(parent),
    producer=reference(Path(__file__)),
    provenance=collect(prior["config"], source_directory=root / (output.stem + "-sources")),
    iterations=[],
    new_ocean_operator_calls=0,
    scope="Depth-four Anderson acceleration, bounded to 32 iterations, on the full unmodified native map. "
    "The original state coordinates and 1e-12 infinity-norm gate remain. Accepted serialized states are "
    "checked twice independently; stability and sensitivities require separate verification.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(prior["config"], CASES["closure_equilibrium"])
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
    adapter = OceanMap(prepared, {}, lambda carry: jnp.zeros(1))
    fields = json.loads((root / "fine-mode-layout/products.json").read_text())["fields"]

    def mapping(point):
        report["new_ocean_operator_calls"] += 1
        image = np.asarray(adapter.mapping(point, inputs))
        assert np.all(np.isfinite(image))
        return image

    image = mapping(state)
    np.testing.assert_array_equal(image, saved_image)
    best = float(np.max(abs(image - state)))
    report["initial_residual"] = best
    best_state, best_image = state.copy(), image.copy()
    history_state, history_image = [], []
    report["phase"] = "anderson"
    for iteration in range(32):
        residual = image - state
        norm = float(np.max(abs(residual)))
        report["iterations"].append(
            dict(iteration=iteration, residual=norm, residual_l2=float(np.linalg.norm(residual)))
        )
        if norm < best:
            best, best_state, best_image = norm, state.copy(), image.copy()
        save()
        if norm < 1e-12:
            break
        history_state.append(state.copy())
        history_image.append(image.copy())
        history_state, history_image = history_state[-5:], history_image[-5:]
        residuals = np.column_stack([y - x for x, y in zip(history_state, history_image)])
        if len(history_state) == 1:
            state = image.copy()
        else:
            # Minimize the affine residual combination without forming normal equations.
            latest = residuals[:, -1]
            differences = residuals[:, :-1] - latest[:, None]
            weights = np.linalg.lstsq(differences / norm, -latest / norm, rcond=1e-8)[0]
            weights = np.r_[weights, 1 - weights.sum()]
            if np.linalg.norm(weights, ord=1) > 10:
                state = image.copy()
                history_state, history_image = [], []
            else:
                anchor = history_image[-1]
                state = anchor + sum(
                    weight * (value - anchor) for weight, value in zip(weights[:-1], history_image[:-1])
                )
        image = mapping(state)
    target = root / "aligned-fine-equilibrium-anderson-state.npz"
    np.savez_compressed(target, state=best_state, inputs=inputs, mapped_state=best_image)
    report["state_snapshot"] = reference(target)
    report["residual"] = best
    report["maximum_state_change"] = float(np.max(abs(best_state - np.load(snapshot)["state"])))
    report["field_residuals"] = {
        row["name"]: float(np.max(abs((best_image - best_state)[row["offset"] : row["offset"] + row["size"]])))
        for row in fields
    }
    report["root_converged"] = best < 1e-12
    if report["root_converged"]:
        report["phase"] = "serialized_verification"
        save()
        with np.load(target) as data:
            point = data["state"]
        checks = [float(np.max(abs(mapping(point) - point))) for _ in range(2)]
        report["independent_state_residuals"] = checks
        assert all(value < 1e-12 for value in checks)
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
print({key: report.get(key) for key in ("status", "seconds", "residual", "root_converged")})
