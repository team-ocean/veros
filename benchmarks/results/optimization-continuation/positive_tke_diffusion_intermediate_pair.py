"""Test an intermediate complete forcing pair without another AD trajectory."""

from pathlib import Path
import hashlib
import json
import os
import sys
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "positive-tke-diffusion-long-resume/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "stopped_derivative_gate" and prior["stop_day"] == 2040
annual_path = Path(prior["initial_parent"]["path"])
assert hashlib.sha256(annual_path.read_bytes()).hexdigest() == prior["initial_parent"]["sha256"]
annual = json.loads(annual_path.read_text())
physics_parent = Path(annual["physics_parent"]["path"])
physics = physics_parent.parent / "physics"
for name, digest in prior["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
directory = root / "positive-tke-diffusion-intermediate-pair"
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
config = dict(annual["config"], steps=2040, spinup_steps=0)
report = dict(
    status="running", config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"), measurements=[], snapshots=[],
    new_ad_trajectories=0, adopted=False, completed_case=False,
    scope="One intermediate complete forcing pair at the stopped day-2040 endpoint, starting from "
    "the exact freshly prepared native initial state. Reuse the recorded AD product and unchanged "
    "scalar tolerances; no new tangent/adjoint trajectory or optimization.",
)

source_changes = {name: dict(parent=prior["provenance"]["source_sha256"].get(name), current=digest)
    for name, digest in report["provenance"]["source_sha256"].items()
    if prior["provenance"]["source_sha256"].get(name) != digest}
assert set(source_changes) <= {"benchmarks/ad_demos/triage.py"}, source_changes
report["non_numerical_source_changes"] = source_changes
report["scale_selection"] = (
    "The 3e-8 pair retains full-field agreement at day 2040; 3e-7 has inherited branch error. "
    "Test 1e-7 between them to reduce cancellation relative to 3e-8 while remaining below the "
    "measured day-945 ice-crossing radius. That local radius is not a full-trajectory guarantee."
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    initial = Path(annual["native_prepared_initial_snapshot"]["path"])
    assert hashlib.sha256(initial.read_bytes()).hexdigest() == annual["native_prepared_initial_snapshot"]["sha256"]
    with np.load(initial) as data:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(data[name]) for name in ocean.initial.variables.fields()}
        )
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    provider.activate("forward")
    assert dict(ocean.sim.state.settings.items()) == prior["response_settings"]
    direction = jnp.arange(1, 5, dtype=jnp.float64)
    direction /= jnp.linalg.norm(direction)
    saved = next(row for row in prior["state_snapshots"] if row["case"] == "base" and row["step"] == 2040)
    assert hashlib.sha256(Path(saved["path"]).read_bytes()).hexdigest() == saved["sha256"]
    with np.load(saved["path"]) as data:
        endpoint = {name: data[name] for name in data.files}
    target = prior["measurements"][-1]
    first_long_path = Path(prior["parent"]["path"])
    assert hashlib.sha256(first_long_path.read_bytes()).hexdigest() == prior["parent"]["sha256"]
    first_long = json.loads(first_long_path.read_text())
    ad_rows={row["step"]:row for row in annual["measurements"]+first_long["measurements"]+prior["measurements"]}
    report["intermediate_scalar_checks"]=[]

    for epsilon in (1e-7,):
        plus, pp = provider.controls(epsilon * direction, 0, 0)
        minus, pm = provider.controls(-epsilon * direction, 0, 0)
        for step in range(1, 2041):
            plus, _ = ocean.prepared.step(plus, parameters=pp)
            minus, _ = ocean.prepared.step(minus, parameters=pm)
            codes = np.asarray(jnp.stack((plus.failure_code, minus.failure_code)))
            if np.any(codes):
                report.update(native_failure_step=step, native_failure_codes=codes.tolist(), epsilon=epsilon)
                save()
                ocean.prepared.check_status(plus)
                ocean.prepared.check_status(minus)
            if step%120==0 and step in ad_rows:
                sampled=np.asarray((ocean.observe(plus)-ocean.observe(minus))/(2*epsilon))
                sample=dict(step=step,epsilon=epsilon)
                for name,index in (("heat",ocean.heat_index),("amoc",ocean.amoc_index)):
                    sample[name]=float(sampled[index]);sample[name+"_ad"]=ad_rows[step][name+"_jvp"]
                    sample[name+"_passed"]=bool(np.isclose(sampled[index],ad_rows[step][name+"_jvp"],rtol=2e-3,atol=1e-8))
                report["intermediate_scalar_checks"].append(sample);save()
        fd = np.asarray((ocean.observe(plus) - ocean.observe(minus)) / (2 * epsilon))
        row = dict(epsilon=epsilon, step=2040, fields={})
        for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
            row[name] = float(fd[index])
            row[name + "_ad"] = target[name + "_jvp"]
            row[name + "_passed"] = bool(np.isclose(fd[index], target[name + "_jvp"], rtol=2e-3, atol=1e-8))
        for name, mask in (("temp", "maskT"), ("salt", "maskT"), ("tke", "maskW"), ("eke", "maskW")):
            wet = endpoint[mask][2:-2, 2:-2] > 0
            ad = endpoint["tangent_" + name][2:-2, 2:-2, :, int(endpoint["tau"])]
            secant = np.asarray((getattr(plus.variables, name)[2:-2, 2:-2, :, plus.variables.tau]
                                - getattr(minus.variables, name)[2:-2, 2:-2, :, minus.variables.tau]) / (2 * epsilon))
            row["fields"][name] = dict(
                tangent_norm=float(np.linalg.norm(ad[wet])), secant_norm=float(np.linalg.norm(secant[wet])),
                relative_error=float(np.linalg.norm((secant-ad)[wet]) / max(np.linalg.norm(ad[wet]), 1e-30)),
            )
        report["measurements"].append(row)
        for label, carry, parameters in (("plus", plus, pp), ("minus", minus, pm)):
            snapshot = directory / f"state-2040-{epsilon}-{label}.npz"
            arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
            arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
            arrays.update({"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None})
            np.savez_compressed(snapshot, **arrays)
            report["snapshots"].append(dict(epsilon=epsilon, case=label, path=str(snapshot), sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()))
        save()
        print(json.dumps(row), flush=True)
    report.update(status="measured")
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
