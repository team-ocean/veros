"""Compare a localized formal tangent with the measured one-ULP response."""

from pathlib import Path
import hashlib
import json
import os
import sys
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "consistent-tke-roundoff-segment-probe/result.json"
roundoff = json.loads(parent.read_text())
assert roundoff["status"] == "measured"
prior_path = Path(roundoff["parent"]["path"])
assert hashlib.sha256(prior_path.read_bytes()).hexdigest() == roundoff["parent"]["sha256"]
prior = json.loads(prior_path.read_text())
annual = json.loads(Path(prior["parent"]["path"]).read_text())
physics = Path(annual["physics_parent"]["path"]).parent / "physics"
for name, digest in prior["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
directory = root / "consistent-tke-roundoff-tangent-probe"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
sys.path.insert(0, str(physics))
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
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
config = dict(roundoff["config"])
report = dict(
    status="running", config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    adopted=False,
    scope="One localized 120-day native tangent from the exact saved day-840 base. Unit seed in "
    "temperature at interior [72,12,11], all other state and parameter directions zero. Compare "
    "its formal one-ULP prediction with measured fixed-control rounding perturbations. "
    "This does not validate the full ten-year derivative or identify a unique error mechanism.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    provider.activate("tangent")
    point = jnp.zeros(4)
    (template, parameters_template), (tangent, parameter_tangent) = jax.jvp(
        lambda z: provider.controls(z, 0, 0), (point,), (jnp.zeros_like(point),)
    )
    record = roundoff["restart"]
    assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
    with np.load(record["path"]) as data:
        base = ocean.prepared.replace_variables(template, **{name: jnp.asarray(data[name]) for name in template.variables.fields()})
        parameters = {name: jnp.asarray(data["parameter_"+name]) if value is not None else None
                      for name, value in parameters_template.items()}
    assert dict(ocean.sim.state.settings.items()) == prior["response_settings"]
    seed = jnp.zeros_like(base.variables.temp).at[74, 14, 11, base.variables.tau].set(1.0)
    tangent = ocean.prepared.replace_variables(tangent, temp=seed)
    for step in range(841, 961):
        _, tangent = provider.tangent_step(base, parameters, tangent, parameter_tangent)
        base, _ = ocean.prepared.step(base, parameters=parameters)
        ocean.prepared.check_status(base)
    value, product = jax.jvp(ocean.observe, (base,), (tangent,))
    report["products"] = {}
    for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
        np.testing.assert_allclose(value[index], prior["measurements"][-1][name+"_value"], rtol=0, atol=0)
        row = dict(value=float(value[index]), unit_temperature_derivative=float(product[index]), ulp_comparisons=[])
        for label, sign in (("single_up", 1), ("single_down", -1)):
            measured = next(item for item in roundoff["measurements"] if item["case"] == label)
            displacement = sign * measured["initial_temperature_delta_norm"]
            prediction = displacement * float(product[index])
            observed = measured[name+"_difference_from_recorded_base"]
            row["ulp_comparisons"].append(dict(case=label, predicted=prediction, observed=observed,
                                               discrepancy=observed-prediction))
        report["products"][name] = row
    report.update(status="measured")
    save()
    print(json.dumps(report["products"]))
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
