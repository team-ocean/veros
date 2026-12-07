"""Measure the public small-control Jacobian before repeated long gradients."""

from pathlib import Path
import gc
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "public-tke-annual-parity/result.json"
annual = json.loads(parent.read_text())
assert annual["status"] == "passed"
initial_ref = next(row for row in annual["cases"] if row["config"]["tke_policy"] == "positive_diffusion")[
    "preparation"
]["reference"]
directory = root / "public-tke-jacobian-profile"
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
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = dict(
    setup="global_4deg",
    physics="default",
    mode="study",
    steps=12,
    spinup_steps=0,
    neutral_policy="nonstable",
    tke_policy="positive_diffusion",
    ram_checkpoints=64,
    disk_checkpoints=0,
    device="gpu",
)
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    initial_snapshot=initial_ref,
    provenance=collect(config, source_directory=directory / "sources"),
    checks=[],
    measurements={},
    completed_case=False,
    scope="Public 12-day four-control global-ocean Jacobian, grouped columns versus four independent public JVPs. Separate first-call and three repeated timings, verify all observation products. This is a short workload measurement, not a measured ten-year speedup or reverse-method benchmark.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    path = Path(initial_ref["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == initial_ref["sha256"]
    with np.load(path) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    point = jnp.zeros(4)
    results = {}
    for kind in ("grouped", "individual"):
        report["active_method"] = kind
        save()

        def evaluate():
            if kind == "grouped":
                return provider.jacobian(point)
            columns = []
            value = None
            for basis in jnp.eye(4):
                current, product = provider.jvp(point, basis)
                if value is None:
                    value = current
                else:
                    np.testing.assert_allclose(current, value, rtol=1e-13, atol=1e-13)
                columns.append(product)
            return value, jnp.stack(columns)

        tick = time.perf_counter()
        value, products = evaluate()
        jax.block_until_ready((value, products))
        first = time.perf_counter() - tick
        repeated = []
        for _ in range(3):
            tick = time.perf_counter()
            value, products = evaluate()
            jax.block_until_ready((value, products))
            repeated.append(time.perf_counter() - tick)
        results[kind] = (np.asarray(value), np.asarray(products))
        report["measurements"][kind] = dict(
            first_call_seconds=first,
            repeated_seconds=repeated,
            median_seconds=float(np.median(repeated)),
            value_shape=list(value.shape),
            jacobian_shape=list(products.shape),
            cache_releases=provider.cache_releases,
        )
        save()
        print(json.dumps(dict(method=kind, first=first, repeated=repeated)), flush=True)
    np.testing.assert_allclose(results["grouped"][0], results["individual"][0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(results["grouped"][1], results["individual"][1], rtol=1e-11, atol=1e-12)
    report["checks"].append(
        dict(
            name="all public grouped and independent products agree",
            passed=True,
            maximum_difference=float(np.max(abs(results["grouped"][1] - results["individual"][1]))),
        )
    )
    report["grouped_over_individual_ratio"] = (
        report["measurements"]["grouped"]["median_seconds"] / report["measurements"]["individual"]["median_seconds"]
    )
    report["status"] = "passed"
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
