"""Check the complete modified native timestep before any new trajectory."""

from pathlib import Path
import hashlib
import json
import sys
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "positive-tke-diffusion-full-step-gpu/result.json"
stage = json.loads(parent.read_text())
assert stage["status"] == "passed"
directory = root / "positive-tke-public-full-step-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"

import os

os.environ.update(
    JAX_PLATFORMS="cuda,cpu",
    XLA_PYTHON_CLIENT_PREALLOCATE="false",
    JAX_COMPILATION_CACHE_DIR="/home/dion/codes/veros/.cache/optimization-debug/resume/jax-gpu",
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
config = (
    dict(stage["provenance"]["config"])
    if "config" in stage["provenance"]
    else dict(
        setup="global_4deg",
        physics="default",
        mode="study",
        steps=1,
        spinup_steps=0,
        neutral_policy="nonstable",
        ram_checkpoints=16,
        disk_checkpoints=0,
        device="cpu",
    )
)
assert jax.devices()[0].platform == "gpu"
config.update(steps=1, spinup_steps=0, device="gpu", tke_policy="positive_diffusion")
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    device=str(jax.devices()[0]),
    device_kind=jax.devices()[0].device_kind,
    checks=[],
    adopted=False,
    public_policy=True,
    completed_case=False,
    scope="One complete public opt-in TKE-policy GPU step from the saved experimental day-846 carry. Affine saved-"
    "state tangent perturbations test actual timestep JVP/VJP/FD/JIT; this is not an end-to-end forcing "
    "trajectory, spinup or perturbation optimization.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    growth_path = root / "consistent-tke-pressure-fixed-column-growth/result.json"
    growth = json.loads(growth_path.read_text())
    reference = next(row for row in growth["snapshots"] if row["day"] == 846 and row["case"] == "base")
    path = Path(reference["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["sha256"]
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    assert ocean.sim.state.settings.enable_tke_positive_diffusion
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    provider.activate("tangent")
    point = jnp.zeros(4)
    direction = jnp.arange(1, 5, dtype=point.dtype)
    direction /= jnp.linalg.norm(direction)
    template, params_template = provider.controls(point, 0, 0)
    _, (tangent_template, params_tangent) = jax.jvp(lambda z: provider.controls(z, 0, 0), (point,), (direction,))
    with np.load(path) as data:
        base = ocean.prepared.replace_variables(
            template, **{name: jnp.asarray(data[name]) for name in template.variables.fields()}
        )
        tangent = ocean.prepared.replace_variables(
            tangent_template,
            **{
                name: jnp.asarray(data["tangent_" + name])
                for name, value in tangent_template.variables.items()
                if value.dtype != jax.dtypes.float0
            },
        )
        parameters = {
            name: jnp.asarray(data["parameter_" + name]) if value is not None else None
            for name, value in params_template.items()
        }
    next_base, _ = ocean.prepared.step(base, parameters=parameters)
    ocean.prepared.check_status(next_base)
    frozen_snapshot = stage["next_snapshot"]
    frozen_path = Path(frozen_snapshot["path"])
    assert hashlib.sha256(frozen_path.read_bytes()).hexdigest() == frozen_snapshot["sha256"]
    maximum_difference = 0.0
    with np.load(frozen_path) as archive:
        for name, value in next_base.variables.items():
            actual = np.asarray(value)
            np.testing.assert_allclose(actual, archive[name], rtol=1e-12, atol=1e-13, err_msg=name)
            if np.issubdtype(actual.dtype, np.inexact):
                maximum_difference = max(maximum_difference, float(np.max(abs(actual - archive[name]))))
    report["checks"].append(
        dict(name="all public primal fields match frozen prototype", passed=True, maximum_difference=maximum_difference)
    )

    independent = json.loads((root / "positive-tke-diffusion-saved-transition.json").read_text())
    target = next(row for row in independent["positive_diffusion_counterfactual"] if row["case"] == "base")
    np.testing.assert_allclose(
        next_base.variables.tke[74, 14, 11, next_base.variables.tau], target["final_energy"], rtol=1e-11, atol=1e-18
    )
    report["independent_column"] = dict(
        path=str(root / "positive-tke-diffusion-saved-transition.json"),
        sha256=hashlib.sha256((root / "positive-tke-diffusion-saved-transition.json").read_bytes()).hexdigest(),
    )

    snapshot = directory / "next-base.npz"
    np.savez_compressed(snapshot, **{name: np.asarray(value) for name, value in next_base.variables.items()})
    report["next_snapshot"] = dict(path=str(snapshot), sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())

    def ray(z):
        variables = {
            name: value + z * getattr(tangent.variables, name)
            for name, value in base.variables.items()
            if jnp.issubdtype(value.dtype, jnp.inexact)
        }
        carry = ocean.prepared.replace_variables(base, **variables)
        params = {name: value + z * params_tangent[name] for name, value in parameters.items()}
        result, _ = ocean.prepared.step(carry, parameters=params)
        fields = jnp.stack(
            [
                getattr(result.variables, name)[2:-2, 2:-2, :, result.variables.tau]
                for name in ("temp", "salt", "u", "v", "tke", "eke")
            ]
        )
        return jnp.where(result.failure_code == 0, fields, jnp.nan)

    ray = jax.jit(ray)
    value, product = jax.jvp(ray, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    expected = jnp.stack(
        [
            getattr(next_base.variables, name)[2:-2, 2:-2, :, next_base.variables.tau]
            for name in ("temp", "salt", "u", "v", "tke", "eke")
        ]
    )
    np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-13)
    assert np.isfinite(product).all()
    report["checks"].append(dict(name="native full-step primal/JVP/JIT finite and matching", passed=True))
    save()

    _, pullback = jax.vjp(ray, jnp.asarray(0.0))
    transpose_errors = []
    rng = np.random.default_rng(152)
    for index in range(2):
        seed = jnp.asarray(rng.normal(size=value.shape))
        actual = float(jnp.vdot(seed, product))
        reverse = float(pullback(seed)[0])
        np.testing.assert_allclose(actual, reverse, rtol=1e-8, atol=1e-10)
        original = next(row for row in stage["checks"] if row["name"] == "full-step native transpose")["samples"][index]
        np.testing.assert_allclose(actual, original["tangent_contraction"], rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(reverse, original["reverse"], rtol=1e-8, atol=1e-10)
        transpose_errors.append(
            dict(
                tangent_contraction=actual,
                reverse=reverse,
                relative_error=abs(actual - reverse) / max(abs(actual), 1e-30),
            )
        )
    report["checks"].append(dict(name="full-step native transpose", passed=True, samples=transpose_errors))
    save()

    samples = []
    for epsilon in (1e-6, 1e-7, 3e-8):
        positive, negative = ray(epsilon), ray(-epsilon)
        difference = (positive - negative) / (2 * epsilon)
        fields = {}
        for index, name in enumerate(("temp", "salt", "u", "v", "tke", "eke")):
            error = float(np.linalg.norm(np.asarray(difference[index] - product[index])))
            scale = float(np.linalg.norm(np.asarray(product[index])))
            fields[name] = error / max(scale, 1e-30)
        samples.append(dict(epsilon=epsilon, relative_errors=fields))
        report["samples"] = samples
        save()
    matching = {
        name: sum(row["relative_errors"][name] < 2e-3 for row in samples) for name in samples[0]["relative_errors"]
    }
    report["matching_field_differences"] = matching
    assert min(matching.values()) >= 2, matching
    report["checks"].append(dict(name="full-step native field finite differences", passed=True, matches=matching))
    report["status"] = "passed"
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
