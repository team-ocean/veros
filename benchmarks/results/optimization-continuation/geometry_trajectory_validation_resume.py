"""Validate the fitted thirty-day geometry reference before design optimization."""

from pathlib import Path
import copy
import hashlib
import json
import shutil
import sys
import time
import traceback
import zipfile

root = Path(__file__).resolve().parent
parent = root / "geometry-trajectory-gradient-start-resume/result.json"
parent_guard = root / "geometry-trajectory-gradient-start-resume-guard.json"
prior = json.loads(parent.read_text())
terminal = json.loads(parent_guard.read_text())
assert prior["status"] == "passed" and prior["inverse_stage_complete"]
assert len(prior["checks"]) == 17 and all(item["passed"] for item in prior["checks"])
assert "resource_budget" in terminal and "status" not in terminal
directory = root / "geometry-trajectory-validation-resume"
assert not directory.exists()
directory.mkdir()
physics = directory / "physics"
with zipfile.ZipFile(prior["provenance"]["source_snapshot"]) as archive:
    for name, digest in prior["provenance"]["source_sha256"].items():
        contents = archive.read(name)
        assert hashlib.sha256(contents).hexdigest() == digest, name
        if name.startswith("veros/"):
            target = physics / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(contents)
for name, digest in prior["provenance"]["native_extensions"].items():
    contents = Path(name).read_bytes()
    assert hashlib.sha256(contents).hexdigest() == digest
    (physics / name).write_bytes(contents)
shutil.copyfile("veros/setups/global_4deg/assets.json", physics / "veros/setups/global_4deg/assets.json")
sys.path.insert(0, str(physics))

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
import psutil
from benchmarks.ad_demos import research
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.geometry_response import FiniteGeometryError
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect

started = time.perf_counter()
config = dict(prior["config"], artifact_directory=str(directory))
output = directory / "result.json"


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


report = dict(
    status="running",
    phase="setup",
    demo="geometry_trajectory",
    config=config,
    parent=reference(parent),
    parent_guard=reference(parent_guard),
    producer=reference(Path(__file__)),
    provenance=collect(config, source_directory=directory / "sources"),
    retained_prefix_count=17,
    completed_case=False,
    events=[],
    scope="Exact seventeen-check inverse prefix followed by fresh independent refined reference, "
    "discrete realization and grid derivative checks at the fitted controls. Fresh original and "
    "fitted inverse values bind the retained fit. Stop before grid/depth optimization. "
    "No objective, derivative tolerance or scientific criterion changes.",
)
for name, digest in prior["provenance"]["source_sha256"].items():
    if name.startswith("veros/") or name in (
        "benchmarks/ad_demos/research.py",
        "benchmarks/ad_demos/research_ocean.py",
        "benchmarks/ad_demos/responses.py",
        "benchmarks/ad_demos/finite_response.py",
        "benchmarks/ad_demos/geometry_setup.py",
        "benchmarks/ad_demos/geometry_reference.py",
        "benchmarks/ad_demos/geometry_response.py",
        "benchmarks/ad_demos/grid_reference.py",
        "benchmarks/ad_demos/common.py",
        "benchmarks/ad_demos/inverse.py",
    ):
        assert report["provenance"]["source_sha256"][name] == digest, name
regression = root / "callback-device-cpu-current.json"
verified = json.loads(regression.read_text())
assert verified["status"] == "passed" and verified["pytest_exit_code"] == 0
for name in ("benchmarks/ad_demos/geometry_response.py", "benchmarks/ad_demos/geometry_reference.py"):
    assert report["provenance"]["source_sha256"][name] == verified["provenance"]["source_sha256"][name], name
report["native_reference_verification"] = reference(regression)
checks = Checks()
checks.items = copy.deepcopy(prior["checks"])
checks.metrics = copy.deepcopy(prior["metrics"])
report.update(checks=checks.items, metrics=checks.metrics)
process = psutil.Process()


def save():
    report.update(seconds=time.perf_counter() - started, rss_mib=process.memory_info().rss / 2**20)
    write_result(output, report)


checks.on_update = save


def progress(stage):
    report["phase"] = stage
    report["events"].append(dict(stage=stage, seconds=time.perf_counter() - started))
    save()


for name in ("evaluate", "jvp", "vjp"):
    original = getattr(FiniteGeometryError, name)

    def measured(self, *args, _original=original, _name=name, **kwargs):
        progress("reference_" + _name)
        result = _original(self, *args, **kwargs)
        progress("reference_" + _name + "_complete")
        return result

    setattr(FiniteGeometryError, name, measured)


class GridAuditComplete(Exception):
    pass


def stop_before_design(function, point, **kwargs):
    assert point.size == 1 and kwargs == dict(iterations=8, radius=1)
    assert len(checks.items) == 26 and len(checks.metrics["gradient_audits"]) == 2
    report["grid_derivative_gate_complete"] = True
    raise GridAuditComplete()


research.descend = stop_before_design
save()
try:
    ocean = research.ResearchOcean(config, CASES["geometry_trajectory"])
    ocean.geometry_reference_progress = progress
    response = research.Response(ocean, research.control_indices(CASES["geometry_trajectory"]), config)
    assert response.steps * ocean.dt / 86400 == 30
    report["native_model_settings"] = dict(ocean.sim.state.settings.items())
    fit = jnp.asarray(prior["metrics"]["fitted"])
    truth = jnp.asarray(prior["metrics"]["truth"])
    target, baseline = response.values(truth), response.values(jnp.zeros(4))
    indices = jnp.concatenate((jnp.arange(2 * ocean.nz), jnp.asarray([ocean.heat_transport_index, ocean.amoc_index])))
    scale = jnp.maximum(jnp.abs(target - baseline), 1e-3)
    canonical = float(
        jnp.mean(((response.values(fit)[..., indices] - target[..., indices]) / scale[..., indices]) ** 2)
    )
    initial = float(jnp.mean(((baseline[..., indices] - target[..., indices]) / scale[..., indices]) ** 2))
    assert abs(initial - prior["metrics"]["initial_total_loss"]) < 1e-12
    assert abs(canonical - prior["metrics"]["observation_loss"]) < 1e-20
    report["canonical_inverse_values"] = dict(initial=initial, fitted=canonical, controls=fit.tolist())
    save()
    research.geometry_validation(response, fit, checks)
    raise RuntimeError("The grid audit unexpectedly returned")
except GridAuditComplete:
    assert checks.items[:17] == prior["checks"]
    report.update(
        status="passed" if all(item["passed"] for item in checks.items) else "failed", phase="grid_audit_complete"
    )
except Exception as error:
    report.update(status="error", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
save()
print(dict(status=report["status"], checks=len(checks.items), seconds=report["seconds"], error=report.get("error")))
