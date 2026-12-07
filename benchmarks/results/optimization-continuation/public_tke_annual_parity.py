"""Fresh public preparation and annual parity for both turbulence settings."""

from pathlib import Path
import gc
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
candidate_path = root / "positive-tke-diffusion-annual-resume/result.json"
stock_path = root / "positive-tke-stock-forward-validation/result.json"
candidate, stock = (json.loads(path.read_text()) for path in (candidate_path, stock_path))
assert candidate["status"] == "completed" and stock["status"] == "measured"
directory = root / "public-tke-annual-parity"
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
report = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[
        dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for path in (candidate_path, stock_path)
    ],
    provenance=collect(candidate["config"], source_directory=directory / "sources"),
    cases=[],
    completed_case=False,
    public_policy=True,
    scope="Fresh public 360-day preparation plus annual zero-control response for the default and opt-in positive-diffusion settings. Compare every prepared and annual carry field against the preserved production and candidate models, including complete native status. This is public numerical parity, not ten-year or full-case acceptance.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def compare(carry, reference):
    path = Path(reference["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["sha256"]
    maximum = 0.0
    changed = []
    with np.load(path) as archive:
        for name, value in carry.variables.items():
            actual = np.asarray(value)
            expected = archive[name]
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13, err_msg=name)
            if np.issubdtype(actual.dtype, np.inexact):
                error = float(np.max(abs(actual - expected)))
                maximum = max(maximum, error)
                if error:
                    changed.append(dict(field=name, maximum_difference=error))
    return dict(reference=reference, maximum_difference=maximum, changed=changed)


save()
try:
    for policy in ("default", "positive_diffusion"):
        config = dict(candidate["config"], tke_policy=policy)
        row = dict(config=config, status="running")
        report["cases"].append(row)
        save()
        ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
        settings = dict(ocean.sim.state.settings.items())
        expected_settings = dict(
            candidate["response_settings"], enable_tke_positive_diffusion=policy == "positive_diffusion"
        )
        assert settings == expected_settings
        if policy == "default":
            initial_ref = next(r for r in stock["state_snapshots"] if r["case"] == "prepared-initial")
            terminal_ref = next(r for r in stock["state_snapshots"] if r["case"] == "production-year-one")
        else:
            initial_ref = candidate["native_prepared_initial_snapshot"]
            terminal_ref = next(r for r in candidate["state_snapshots"] if r["step"] == 360 and r["case"] == "base")
        row["preparation"] = compare(ocean.initial, initial_ref)
        save()
        provider = Response(ocean, (2, 3, 6, 7), dict(config, spinup_steps=0)).finite_provider()
        provider.activate("forward")
        carry, parameters = provider.controls(jnp.zeros(4), 0, 0)
        for step in range(1, 361):
            carry, _ = ocean.prepared.step(carry, parameters=parameters)
            ocean.prepared.check_status(carry)
        row["annual_response"] = compare(carry, terminal_ref)
        values = ocean.observe(carry)
        row.update(status="passed", heat=float(values[ocean.heat_index]), amoc=float(values[ocean.amoc_index]))
        path = directory / f"{policy}-year-one.npz"
        arrays = {n: np.asarray(v) for n, v in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update({"parameter_" + n: np.asarray(v) for n, v in parameters.items() if v is not None})
        np.savez_compressed(path, **arrays)
        row["terminal_snapshot"] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        save()
        print(
            json.dumps(
                dict(
                    policy=policy,
                    preparation=row["preparation"]["maximum_difference"],
                    annual=row["annual_response"]["maximum_difference"],
                )
            ),
            flush=True,
        )
        del provider, ocean, carry, parameters
        jax.clear_caches()
        gc.collect()
    report["status"] = "passed"
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
