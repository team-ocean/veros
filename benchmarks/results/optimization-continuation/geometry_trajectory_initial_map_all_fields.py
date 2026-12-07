"""Audit every floating initial geometry field before another native response product."""

from pathlib import Path
import hashlib
import json
import sys
import time
import traceback

root = Path(__file__).resolve().parent
paths = [
    root / name / "result.json"
    for name in (
        "geometry-trajectory-validation-resume",
        "geometry-trajectory-grid-final-scales",
    )
]
parent, probe = [json.loads(path.read_text()) for path in paths]
assert probe["status"] == "measured" and not probe["resolved_narrow_neighborhood"]
physics = root / "geometry-trajectory-grid-final-scales/physics"
for name, digest in parent["provenance"]["source_sha256"].items():
    assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
for name, digest in parent["provenance"]["native_extensions"].items():
    assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
sys.path.insert(0, str(physics))
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.geometry_reference import RefinedGeometry
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from veros.core.geometry import wgrid_thickness
from veros.routines import tracing_context

directory = root / "geometry-trajectory-initial-map-all-fields"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
config = dict(parent["config"], artifact_directory=str(directory))
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    provenance=collect(config, source_directory=directory / "sources"),
    measurements=[],
    checks=[],
    ocean_steps=0,
    completed_case=False,
    scope="At the exact fitted grid coordinate of the failed thirty-day objective, independently test "
    "every floating field of the coarse control map and fixed-fine-grid initial reconstruction against finite differences "
    "and retain discrete-mask changes. All numerical and analysis sources come from the original "
    "archive. No ocean step, response derivative, fit, reference rollout or design is repeated.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    assert report["provenance"]["source_sha256"] == parent["provenance"]["source_sha256"]
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    response = Response(ocean, jnp.asarray([12, 13, 14, 15]), config)
    refinement = RefinedGeometry(ocean, 2)
    fit = jnp.asarray(parent["metrics"]["fitted"])
    point = fit[2:3]

    def coarse(z):
        return ocean.controls(response.full(fit.at[2].set(z[0])))[0]

    # Keep the native initial reconstruction and the control transformation separate.
    coarse_map = jax.jit(coarse)
    fine_map = jax.jit(lambda z: refinement.initial(coarse(z)))
    discrete = ("kbot", "maskT", "maskU", "maskV", "maskW")

    def widths(carry, model):
        with tracing_context():
            return wgrid_thickness(model._make_state(carry.variables))

    for label, function, model in (
        ("coarse_controls", coarse_map, ocean.prepared),
        ("fine_initial", fine_map, refinement.prepared),
    ):
        begin = time.perf_counter()
        base, tangent = jax.jvp(function, (point,), (jnp.ones_like(point),))
        jax.block_until_ready((base, tangent))
        report.setdefault("product_seconds", {})[label] = time.perf_counter() - begin
        fields = tuple(name for name, field in base.variables.items() if np.issubdtype(field.dtype, np.floating))
        report.setdefault("audited_fields", {})[label] = list(fields)
        derivatives = {name: np.asarray(getattr(tangent.variables, name)) for name in fields}
        derivatives["wgrid_width"] = np.asarray(jax.jvp(lambda carry: widths(carry, model), (base,), (tangent,))[1])
        masks = {name: np.asarray(getattr(base.variables, name)) for name in discrete}
        for epsilon in (1e-3, 1e-5, 1e-7):
            plus, minus = function(point + epsilon), function(point - epsilon)
            jax.block_until_ready((plus, minus))
            row = dict(map=label, epsilon=epsilon, fields={}, discrete_changes={})
            plus_fields = {name: getattr(plus.variables, name) for name in fields}
            minus_fields = {name: getattr(minus.variables, name) for name in fields}
            plus_fields["wgrid_width"], minus_fields["wgrid_width"] = widths(plus, model), widths(minus, model)
            for name, product in derivatives.items():
                difference = (np.asarray(plus_fields[name]) - np.asarray(minus_fields[name])) / (2 * epsilon)
                error = float(np.linalg.norm(difference - product))
                norm = float(np.linalg.norm(product))
                row["fields"][name] = dict(
                    tangent_norm=norm,
                    secant_norm=float(np.linalg.norm(difference)),
                    relative_error=error / max(norm, float(np.linalg.norm(difference)), 1e-30),
                    passed=bool(np.isfinite(difference).all() and error <= 2e-3 * norm + 1e-8),
                )
            for name in discrete:
                row["discrete_changes"][name] = dict(
                    plus=int(np.count_nonzero(np.asarray(getattr(plus.variables, name)) != masks[name])),
                    minus=int(np.count_nonzero(np.asarray(getattr(minus.variables, name)) != masks[name])),
                )
            report["measurements"].append(row)
            save()
            print(
                json.dumps(
                    dict(map=label, epsilon=epsilon, passed=all(item["passed"] for item in row["fields"].values()))
                ),
                flush=True,
            )
            del plus, minus
        del base, tangent
        jax.clear_caches()
        import gc
        import ctypes

        gc.collect()
        allocator = ctypes.CDLL(None)
        if hasattr(allocator, "malloc_trim"):
            allocator.malloc_trim(0)
    for label in ("coarse_controls", "fine_initial"):
        rows = [row for row in report["measurements"] if row["map"] == label]
        report["checks"].append(
            dict(
                name=label + " two-scale fieldwise plateau",
                passed=sum(all(field["passed"] for field in row["fields"].values()) for row in rows) >= 2,
            )
        )
    report["status"] = "passed" if all(check["passed"] for check in report["checks"]) else "failed"
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
