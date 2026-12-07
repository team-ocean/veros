"""Test cancellation-free donor fluxes on the saved early global trajectory."""

from pathlib import Path
import hashlib
import json
import shutil
import sys
import time
import zipfile

root = Path(__file__).parent
directory = root / "advection-donor-pilot-corrected"
assert not directory.exists()
directory.mkdir()
parent = root / "early-field-frontier/products.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "measured" and prior["trigger_day"] == 4
physics = directory / "physics"
physics.mkdir()
sources = prior["provenance"]["source_sha256"]
with zipfile.ZipFile(prior["provenance"]["source_snapshot"]) as archive:
    for name in archive.namelist():
        raw = archive.read(name)
        assert hashlib.sha256(raw).hexdigest() == sources[name]
        target = physics / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
for name, digest in prior["provenance"]["native_extensions"].items():
    source = Path(name)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    shutil.copyfile(source, physics / name)
for asset in Path("veros/setups").glob("*/assets.json"):
    target = physics / asset
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(asset, target)
source = physics / "veros/core/advection.py"
old = source.read_text()
expression = "    return vel[s] * (var[sp1] + var[s]) * 0.5 - npx.abs(vel[s]) * ((1.0 - cr) + uCFL * cr) * rj * 0.5"
replacement = """    donor = npx.where(vel[s] >= 0, var[s], var[sp1])
    difference = var[sp1] - var[s]
    return vel[s] * donor + 0.5 * npx.abs(vel[s]) * (
        difference - rj + (1.0 - uCFL) * cr * rj
    )"""
assert old.count(expression) == 1
source.write_text(old.replace(expression, replacement))
sys.path.insert(0, str(physics.resolve()))
from benchmarks.ad_demos.baseline import configure
configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
report = dict(
    status="running", config=prior["config"],
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent.resolve()), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    parent_sources=sources, candidate_advection_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    original_expression=expression, candidate_expression=replacement, measurements=[],
    scope="Four native global days from the parent preparation with only an algebraically equivalent donor-form superbee flux changed. Full signed and tangent fields are measured; no full-horizon acceptance or physical-floor change is inferred.",
)
output = directory / "products.json"


def save():
    report["seconds"] = time.perf_counter() - started
    output.write_text(json.dumps(report, indent=2) + "\n")


save()
config = report["config"]
ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
snapshot = Path(prior["initial_snapshot"]["path"])
assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == prior["initial_snapshot"]["sha256"]
with np.load(snapshot) as data:
    fields = set(data.files) - {"failure_code", "failed_iteration"}
    assert fields == set(ocean.initial.variables.fields())
    ocean.initial = ocean.prepared.replace_variables(ocean.initial, **{name: jnp.asarray(data[name]) for name in fields})
    ocean.initial = ocean.initial._replace(
        failure_code=jnp.asarray(data["failure_code"]), failed_iteration=jnp.asarray(data["failed_iteration"])
    )
provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
provider.activate("tangent")
point = jnp.zeros(4)
direction = jnp.arange(1, 5, dtype=point.dtype) / jnp.sqrt(30.)
base, parameters = provider.controls(point, 0, 0)
_, (dc, dp) = jax.jvp(lambda z: provider.controls(z, 0, 0), (point,), (direction,))
pairs = [(eps, *provider.controls(point + eps * direction, 0, 0),
          *provider.controls(point - eps * direction, 0, 0)) for eps in (1e-5, 3e-6, 1e-6)]
for day in range(1, 5):
    next_base, _ = ocean.prepared.step(base, parameters=parameters)
    _, next_dc = provider.tangent_step(base, parameters, dc, dp)
    ocean.prepared.check_status(next_base)
    measurements = []
    updated = []
    for epsilon, plus, pp, minus, pm in pairs:
        next_plus = ocean.prepared.step(plus, parameters=pp)[0]
        next_minus = ocean.prepared.step(minus, parameters=pm)[0]
        for carry in (next_plus, next_minus):
            ocean.prepared.check_status(carry)
        row = dict(epsilon=epsilon, fields={})
        for name, mask in (("temp", "maskT"), ("salt", "maskT"), ("tke", "maskW")):
            wet = np.asarray(getattr(next_base.variables, mask)[2:-2, 2:-2]).astype(bool)
            tangent = np.asarray(getattr(next_dc.variables, name)[2:-2, 2:-2, :, next_base.variables.tau])[wet]
            secant = np.asarray((getattr(next_plus.variables, name)[2:-2, 2:-2, :, next_plus.variables.tau]
                                - getattr(next_minus.variables, name)[2:-2, 2:-2, :, next_minus.variables.tau])
                               / (2 * epsilon))[wet]
            row["fields"][name] = dict(ad_norm=float(np.linalg.norm(tangent)),
                                       secant_norm=float(np.linalg.norm(secant)),
                                       relative_error=float(np.linalg.norm(secant - tangent)
                                                            / max(np.linalg.norm(tangent), 1e-30)))
        _, tangent = jax.jvp(ocean.observe, (next_base,), (next_dc,))
        secant = (ocean.observe(next_plus) - ocean.observe(next_minus)) / (2 * epsilon)
        row["scalar_errors"] = {name: float(abs((secant[index] - tangent[index])
                                               / jnp.maximum(abs(tangent[index]), 1e-30)))
                                for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index))}
        measurements.append(row)
        updated.append((epsilon, next_plus, pp, next_minus, pm))
    report["measurements"].append(dict(day=day, pairs=measurements))
    save()
    if day in (3, 4):
        target = directory / f"state-{day}-base.npz"
        np.savez_compressed(target, **{name: np.asarray(value) for name, value in next_base.variables.items()},
                            **{"tangent_" + name: np.asarray(value) for name, value in next_dc.variables.items()
                               if value.dtype != jax.dtypes.float0})
        report.setdefault("snapshots", []).append(dict(path=str(target.resolve()),
                                                        sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        reference = next(row for row in prior["snapshots"] if Path(row["path"]).name == f"state-{day}-base.npz")
        original = Path(reference["path"])
        assert hashlib.sha256(original.read_bytes()).hexdigest() == reference["sha256"]
        with np.load(original) as data:
            report.setdefault("parent_primal_comparisons", []).append(dict(
                day=day, snapshot=reference,
                maximum_absolute_differences={name: float(np.max(abs(np.asarray(getattr(next_base.variables, name))
                                                                    - data[name])))
                                              for name in ("temp", "salt", "u", "v", "tke")},
            ))
        save()
    base, dc, pairs = next_base, next_dc, updated
report["status"] = "measured"
save()
print(json.dumps(dict(seconds=report["seconds"], measurements=report["measurements"],
                      primal=report["parent_primal_comparisons"])))
