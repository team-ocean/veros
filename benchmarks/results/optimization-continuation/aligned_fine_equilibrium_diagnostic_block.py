"""Correct near-root diagnostic blocks and recheck the complete native map."""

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
output = root / "aligned-fine-equilibrium-diagnostic-block.json"
assert not output.exists()
started = time.perf_counter()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


parent = root / "aligned-fine-equilibrium-continuity.json"
prior = json.loads(parent.read_text())
record = prior["selected"]["snapshot"]
snapshot = Path(record["path"])
assert reference(snapshot)["sha256"] == record["sha256"]
with np.load(snapshot) as data:
    state, inputs, saved_image = data["state"], data["inputs"], data["mapped_state"]
report = dict(
    status="running",
    config=prior["config"],
    parent=reference(parent),
    producer=reference(Path(__file__)),
    provenance=collect(prior["config"], source_directory=root / (output.stem + "-sources")),
    candidates=[],
    new_ocean_operator_calls=0,
    scope="Two bounded diagnostic-block corrections, retaining all original state coordinates and the "
    "unmodified native map's 1e-12 gate. Vertical velocity histories move halfway or fully to the future "
    "diagnostic value; energy-tendency histories use a fresh native derivative. Other coordinates stay fixed. "
    "Converged serialized candidates receive repeated full native checks. No stability certificate is inferred.",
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
    layout = {row["name"]: row for row in fields}

    def part(vector, name):
        row = layout[name]
        return vector[row["offset"] : row["offset"] + row["size"]].reshape(-1, 3)

    def mapping(point):
        report["new_ocean_operator_calls"] += 1
        image = np.asarray(adapter.mapping(point, inputs))
        assert np.all(np.isfinite(image))
        return image

    image = mapping(state)
    report["baseline_image_difference"] = float(np.max(abs(image - saved_image)))
    assert report["baseline_image_difference"] < 1e-14
    report["initial_residual"] = float(np.max(abs(image - state)))
    best, selected = report["initial_residual"], None
    for fraction in (0.5, 1.0):
        point = state.copy()
        current = part(state, "w")[:, 0]
        future = part(image, "w")[:, 0]
        part(point, "w")[:] = (current + fraction * (future - current))[:, None]
        provisional = mapping(point)
        part(point, "dHd")[:] = part(provisional, "dHd")[:, 1, None]
        measured = mapping(point)
        residual = float(np.max(abs(measured - point)))
        target = root / f"aligned-fine-equilibrium-diagnostic-block-{fraction}.npz"
        np.savez_compressed(target, state=point, inputs=inputs, mapped_state=measured)
        candidate = dict(
            fraction=fraction,
            residual=residual,
            snapshot=reference(target),
            maximum_state_change=float(np.max(abs(point - state))),
            field_residuals={
                row["name"]: float(np.max(abs((measured - point)[row["offset"] : row["offset"] + row["size"]])))
                for row in fields
            },
        )
        report["candidates"].append(candidate)
        if residual < best:
            best, selected = residual, candidate
        save()
    report.update(residual=best, selected=selected, root_converged=best < 1e-12)
    if report["root_converged"]:
        with np.load(selected["snapshot"]["path"]) as data:
            checked_state = data["state"]
        repeated = [float(np.max(abs(mapping(checked_state) - checked_state))) for _ in range(2)]
        report["independent_state_residuals"] = repeated
        assert all(value < 1e-12 for value in repeated)
    report["status"] = "measured"
except Exception as error:
    import traceback

    report.update(
        status="error", error=dict(type=type(error).__name__, message=str(error)), traceback=traceback.format_exc()
    )
    save()
    raise
save()
print({key: report.get(key) for key in ("status", "seconds", "residual", "root_converged", "candidates")})
