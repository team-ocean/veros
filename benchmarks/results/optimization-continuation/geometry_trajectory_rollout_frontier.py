"""Locate the first native geometry-response field mismatch on archived physics."""

from pathlib import Path
import hashlib
import json
import sys
import time
import traceback

root = Path(__file__).resolve().parent
parent_path = root / "geometry-trajectory-validation-resume/result.json"
parent = json.loads(parent_path.read_text())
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

directory = root / "geometry-trajectory-rollout-frontier"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
config = dict(parent["config"], artifact_directory=str(directory))
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    measurements=[],
    snapshots=[],
    completed_case=False,
    scope="Independent complete paired native states and streamed geometry tangents at the fitted "
    "thirty-day grid objective. Use archived sources and unchanged tolerances. Test prognostic fields "
    "at increasing horizons and stop each model at its first failed two-scale field gate. The scalar "
    "objective, inverse fit, design and full-state transpose are not repeated or accepted here.",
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
    epsilons = (1e-5, 1e-7)

    def controls(z):
        return ocean.controls(response.full(fit.at[2].set(z[0])))

    maps = (
        ("coarse", jax.jit(controls), ocean.prepared, 1),
        ("fine", jax.jit(lambda z: (refinement.initial(controls(z)[0]), controls(z)[1])), refinement.prepared, 2),
    )
    fields = ("temp", "salt", "u", "v", "w", "tke", "eke", "dtemp", "dsalt", "du", "dv", "dtke", "deke")
    for label, initialize, model, ratio in maps:
        (base, parameters), (tangent, dp) = jax.jvp(initialize, (point,), (jnp.ones_like(point),))
        pairs = [initialize(point + sign * epsilon)[0] for epsilon in epsilons for sign in (1, -1)]
        jax.block_until_ready((base, tangent, pairs))
        # Geometry controls do not change runtime mixing or forcing parameters.
        assert all(np.count_nonzero(np.asarray(v)) == 0 for v in jax.tree.leaves(dp))
        product = jax.jit(lambda c, dc: jax.jvp(lambda c: model.step(c, parameters=parameters)[0], (c,), (dc,)))
        last = 0
        for day in (0, 1, 2, 4, 8, 15, 30):
            for _ in range(last * ratio, day * ratio):
                _, tangent = product(base, tangent)
                base = model.step(base, parameters=parameters)[0]
                pairs = [model.step(c, parameters=parameters)[0] for c in pairs]
                jax.block_until_ready((base, tangent, pairs))
                for carry in [base, *pairs]:
                    model.check_status(carry)
            rows = []
            for index, epsilon in enumerate(epsilons):
                row = dict(model=label, day=day, epsilon=epsilon, fields={})
                for name in fields:
                    a, b = [np.asarray(getattr(c.variables, name)) for c in pairs[2 * index : 2 * index + 2]]
                    expected = np.asarray(getattr(tangent.variables, name))
                    secant = (a - b) / (2 * epsilon)
                    error = float(np.linalg.norm(secant - expected))
                    norm = float(np.linalg.norm(expected))
                    row["fields"][name] = dict(
                        tangent_norm=norm,
                        secant_norm=float(np.linalg.norm(secant)),
                        relative_error=error / max(norm, float(np.linalg.norm(secant)), 1e-30),
                        passed=bool(np.isfinite(secant).all() and error <= 2e-3 * norm + 1e-8),
                    )
                rows.append(row)
            report["measurements"].extend(rows)
            save()
            passed = all(field["passed"] for row in rows for field in row["fields"].values())
            print(json.dumps(dict(model=label, day=day, passed=passed)), flush=True)
            if not passed or day == 30:
                for role, carry in zip(("base", "tangent", "plus-1e-5", "minus-1e-5", "plus-1e-7", "minus-1e-7"), [base, tangent, *pairs]):
                    path = directory / f"{label}-day-{day}-{role}.npz"
                    arrays = {name: np.asarray(value) for name, value in carry.variables.items() if value.dtype != jax.dtypes.float0}
                    np.savez_compressed(path, **arrays)
                    report["snapshots"].append(dict(model=label, day=day, role=role, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                break
            last = day
        del base, tangent, pairs, initialize, product
        jax.clear_caches()
        import gc
        import ctypes

        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
    report["status"] = "measured"
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
