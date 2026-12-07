"""Audit the fitted grid control map before the thirty-day integration."""

from pathlib import Path
import hashlib
import json
import time
import traceback

from benchmarks.ad_demos.baseline import configure
configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from veros.ocean_response import PrognosticCoordinates

root = Path(__file__).resolve().parent
paths = [root / name for name in (
    "geometry-grid-control-topology-verified/result.json",
    "geometry-trajectory-current-grid-audit-expanded-memory/result.json",
)]
topology, parent = [json.loads(path.read_text()) for path in paths]
assert topology["status"] == "measured" and len(topology["samples"]) == 18
directory = root / "geometry-grid-initial-product"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
config = dict(parent["config"], artifact_directory=str(directory))
started = time.perf_counter()
report = dict(
    status="running", config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    provenance=collect(config, source_directory=directory / "sources"), samples=[], new_ocean_steps=0,
    completed_case=False, relative_tolerance=2e-3, absolute_tolerance=1e-8,
    scope="JVP and paired finite differences of the initial coarse grid-control transform at the saved fitted "
          "point. Compare each packed prognostic field separately, observations, grid widths and partial-cell "
          "fractions. Test the nine original grid-audit scales, stopping after two all-group matches. No ocean "
          "step or refined reference is evaluated. This cannot clear the thirty-day refined-grid objective gate.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def reference(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


save()
try:
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    response = Response(ocean, jnp.asarray([12, 13, 14, 15]), config)
    fit = jnp.asarray(topology["point"])
    point = fit[2:3]
    initial, _ = ocean.controls(response.full(fit))
    coordinates = PrognosticCoordinates(ocean.prepared, initial)
    assert coordinates.size == 2332800

    def reject(*args, **kwargs):
        raise AssertionError("Initial control-map diagnosis must not integrate the ocean")

    ocean.prepared.step = ocean.prepared.advance = reject

    def function(grid):
        carry, _ = ocean.controls(response.full(fit.at[2].set(grid[0])))
        packed = coordinates.pack(carry)
        groups, offset = {}, 0
        for name, indices, scale in coordinates.fields:
            groups[name] = packed[offset:offset + indices.size]
            offset += indices.size
        for name in ("dzt", "dzw", "hfacT", "hfacU", "hfacV"):
            groups[name] = getattr(carry.variables, name)
        groups["observations"] = ocean.observe(carry)
        return groups

    report["phase"] = "initial_jvp"
    save()
    value, tangent = jax.jvp(function, (point,), (jnp.ones_like(point),))
    value = jax.tree.map(np.asarray, value)
    tangent = jax.tree.map(np.asarray, tangent)
    assert all(np.isfinite(array).all() for array in (*value.values(), *tangent.values()))
    target = directory / "initial-jvp.npz"
    np.savez_compressed(target, **{"value_" + name: array for name, array in value.items()},
                        **{"tangent_" + name: array for name, array in tangent.items()})
    report["initial_jvp"] = reference(target)
    for epsilon in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6):
        if sum(row["all_groups_passed"] for row in report["samples"]) >= 2:
            break
        report["phase"] = f"epsilon_{epsilon}"
        save()
        plus = jax.tree.map(np.asarray, function(point + epsilon))
        minus = jax.tree.map(np.asarray, function(point - epsilon))
        row = dict(epsilon=epsilon, groups=[])
        for name, derivative in tangent.items():
            secant = (plus[name] - minus[name]) / (2 * epsilon)
            error, norm = float(np.linalg.norm(secant - derivative)), float(np.linalg.norm(derivative))
            row["groups"].append(dict(group=name, error=error, tangent_norm=norm,
                                      passed=bool(np.isfinite(secant).all() and error <= 2e-3 * norm + 1e-8)))
        row["all_groups_passed"] = all(group["passed"] for group in row["groups"])
        target = directory / f"epsilon-{epsilon}.npz"
        np.savez_compressed(target, **{"plus_" + name: array for name, array in plus.items()},
                            **{"minus_" + name: array for name, array in minus.items()})
        row["arrays"] = reference(target)
        report["samples"].append(row)
        save()
    report.update(status="measured", phase="complete", initial_product_verified=bool(
        sum(row["all_groups_passed"] for row in report["samples"]) >= 2))
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
