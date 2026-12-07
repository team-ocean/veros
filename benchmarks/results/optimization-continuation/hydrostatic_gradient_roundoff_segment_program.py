"""Measure fixed-control sensitivity to one-ULP state changes in a saved segment."""

from pathlib import Path
import hashlib
import json
import os
import sys
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "consistent-tke-pressure-fixed-long-gpu/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "stopped_derivative_gate" and prior["stop_day"] == 960
annual = json.loads(Path(prior["parent"]["path"]).read_text())
oracle_proof = json.loads((root / "hydrostatic-gradient-caller-verification/result.json").read_text())
physics = root / "hydrostatic-gradient-stage/physics"
for name, digest in oracle_proof["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
directory = root / "hydrostatic-gradient-roundoff-segment"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
sys.path.insert(0, str(physics))
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = dict(prior["config"], steps=960, spinup_steps=0)
report = dict(
    status="running", config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"), measurements=[],
    new_ad_trajectories=0, adopted=False,
    force_formulation={'path': '/home/dion/codes/veros/benchmarks/results/optimization-continuation/hydrostatic-gradient-caller-verification/result.json', 'sha256': 'ba09d2770b939732ffafa7920a9ad27314349e1e14409fc241a3af3f1185f083'},
    scope="Fixed-control saved day-840 to day-960 GPU segments. Compare an unmodified restart with "
    "single-cell or all-interior-wet temperature perturbations of one representable ULP in either "
    "direction. Verified integrated-density-difference hydrostatic force; report differences from its own "
    "repeat as well as the original force formulation. No stochastic-noise estimate, control "
    "derivative or impossibility certificate.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    provider.activate("forward")
    template, parameter_template = provider.controls(jnp.zeros(4), 0, 0)
    assert dict(ocean.sim.state.settings.items()) == prior["response_settings"]
    restart = next(row for row in prior["prior_pass_snapshots"] if row["case"] == "base")
    assert hashlib.sha256(Path(restart["path"]).read_bytes()).hexdigest() == restart["sha256"]
    report["restart"] = restart
    with np.load(restart["path"]) as data:
        original = {name: data[name] for name in template.variables.fields()}
        parameters = {name: jnp.asarray(data["parameter_" + name]) if value is not None else None
                      for name, value in parameter_template.items()}
    endpoint = next(row for row in prior["state_snapshots"] if row["case"] == "base")
    assert hashlib.sha256(Path(endpoint["path"]).read_bytes()).hexdigest() == endpoint["sha256"]
    with np.load(endpoint["path"]) as data:
        expected = {name: data[name] for name in ("temp", "salt", "tke", "eke", "tau")}
    variants = ("repeat", "single_up", "single_down", "wet_up", "wet_down")
    repeat_fields = {}
    for label in variants:
        temperature = original["temp"].copy()
        tau = int(original["tau"])
        toward = np.inf if label.endswith("up") else -np.inf
        if label.startswith("single"):
            temperature[74, 14, 11, tau] = np.nextafter(temperature[74, 14, 11, tau], toward)
        elif label.startswith("wet"):
            current = temperature[2:-2, 2:-2, :, tau]
            current[:] = np.where(original["maskT"][2:-2, 2:-2] > 0, np.nextafter(current, toward), current)
        delta = temperature - original["temp"]
        carry = ocean.prepared.replace_variables(
            template, **{name: jnp.asarray(temperature if name == "temp" else value) for name, value in original.items()}
        )
        for step in range(841, 961):
            carry, _ = ocean.prepared.step(carry, parameters=parameters)
            ocean.prepared.check_status(carry)
        value = np.asarray(ocean.observe(carry))
        row = dict(case=label, initial_temperature_delta_norm=float(np.linalg.norm(delta)),
                   initial_temperature_delta_max=float(np.max(abs(delta))),
                   modified_values=int(np.count_nonzero(delta)), fields={})
        for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
            row[name] = float(value[index])
            row[name + "_difference_from_recorded_base"] = float(value[index] - prior["measurements"][-1][name + "_value"])
        for name in ("temp", "salt", "tke", "eke"):
            actual = np.asarray(getattr(carry.variables, name)[2:-2, 2:-2, :, carry.variables.tau])
            target = expected[name][2:-2, 2:-2, :, int(expected["tau"])]
            row["fields"][name] = dict(difference_norm=float(np.linalg.norm(actual-target)),
                                       difference_max=float(np.max(abs(actual-target))))
        for name in ("heat", "amoc"):
            repeated = report["measurements"][0][name] if report["measurements"] else row[name]
            row[name + "_difference_from_same_formulation_repeat"] = row[name] - repeated
        for name in ("temp", "salt", "tke", "eke"):
            actual = np.asarray(getattr(carry.variables, name)[2:-2, 2:-2, :, carry.variables.tau])
            if label == "repeat":
                repeat_fields[name] = actual.copy()
            row["fields"][name]["difference_from_same_formulation_repeat_norm"] = float(np.linalg.norm(actual-repeat_fields[name]))
        snapshot = directory / (label + ".npz")
        np.savez_compressed(snapshot, **{name: np.asarray(value) for name, value in carry.variables.items()})
        row["snapshot"] = dict(path=str(snapshot), sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
        report["measurements"].append(row)
        save()
        print(json.dumps(row), flush=True)
    report["status"] = "measured"
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
