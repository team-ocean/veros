"""Resume the terminal local case at independent geometry validation."""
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
parent = root / "geometry-local-phase-release-current/result.json"
parent_guard = root / "geometry-local-phase-release-current-guard.json"
prior = json.loads(parent.read_text())
terminal = json.loads(parent_guard.read_text())
assert terminal["status"] == "resource_stop" and terminal["stop_reason"] == "process_memory_limit"
assert len(prior["checks"]) == 23 and all(item["passed"] for item in prior["checks"])
directory = root / "geometry-local-validation-resume"
assert not directory.exists()
directory.mkdir()
# The retained prefix is evaluated on the exact parent numerical package.
physics = directory / "physics"
with zipfile.ZipFile(prior["provenance"]["source_snapshot"]) as archive:
    for name, digest in prior["provenance"]["source_sha256"].items():
        if not name.startswith("veros/"):
            continue
        contents = archive.read(name)
        assert hashlib.sha256(contents).hexdigest() == digest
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
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.geometry_response import FiniteGeometryError
from veros.checkpointing import CheckpointedIntegrator

started = time.perf_counter()
config = dict(prior["config"], artifact_directory=str(directory))
output = directory / "result.json"
verification_path = root / "geometry-reference-memory-current.json"
verification = json.loads(verification_path.read_text())
assert verification["status"] == "passed" and verification["pytest_exit_code"] == 0
report = dict(status="running", demo="geometry_local", phase="setup", config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    parent_guard=dict(path=str(parent_guard), sha256=hashlib.sha256(parent_guard.read_bytes()).hexdigest()),
    retained_prefix_count=16,
    provenance=collect(config, source_directory=directory / "sources"),
    events=[], descent_progress=[],
    scope="Exact retained inverse and control-validation prefix followed by fresh original geometry validation. "
    "The native Veros package is extracted and hash checked against the parent archive. "
    "All reference, grid-gradient, grid-design, depth-gradient and depth-design checks execute anew. "
    "Numerical and scientific criteria are unchanged. Completion remains unproven until the full program returns.")
report["memory_verification"] = dict(path=str(verification_path), sha256=hashlib.sha256(verification_path.read_bytes()).hexdigest())
for name in ("benchmarks/ad_demos/geometry_response.py", "benchmarks/ad_demos/geometry_reference.py", "benchmarks/ad_demos/research.py"):
    assert report["provenance"]["source_sha256"][name] == verification["provenance"]["source_sha256"][name], name
for name, digest in prior["provenance"]["source_sha256"].items():
    if name.startswith("veros/") or name in ("benchmarks/ad_demos/research_ocean.py", "benchmarks/ad_demos/geometry_setup.py", "benchmarks/ad_demos/responses.py", "benchmarks/ad_demos/finite_response.py", "benchmarks/ad_demos/inverse.py"):
        assert report["provenance"]["source_sha256"][name] == digest, name
checks = Checks()
checks.items = copy.deepcopy(prior["checks"][:16])
checks.metrics = copy.deepcopy(prior["metrics"])
checks.metrics["gradient_audits"] = checks.metrics["gradient_audits"][:1]
report.update(checks=checks.items, metrics=checks.metrics)
process = psutil.Process()
def save():
    report["seconds"] = time.perf_counter() - started
    report["rss_mib"] = process.memory_info().rss / 2**20
    write_result(output, report)
checks.on_update = save

def progress(stage):
    report["phase"] = stage
    report["events"].append(dict(stage=stage, seconds=time.perf_counter() - started, rss_mib=process.memory_info().rss / 2**20))
    save()

original_descend = research.descend
def measured_descent(function, point, **kwargs):
    name = "grid" if point.size == 1 else "depth"
    def on_iteration(event):
        report["descent_progress"].append(dict(objective=name, **event))
        progress(name + "_" + event["stage"])
    assert "on_iteration" not in kwargs
    return original_descend(function, point, on_iteration=on_iteration, **kwargs)
research.descend = measured_descent

for name in ("evaluate", "jvp", "vjp"):
    original = getattr(FiniteGeometryError, name)
    def measured(self, *args, _original=original, _name=name, **kwargs):
        progress("reference_" + _name)
        result = _original(self, *args, **kwargs)
        progress("reference_" + _name + "_complete")
        return result
    setattr(FiniteGeometryError, name, measured)
original_checkpoint = CheckpointedIntegrator.value_and_grad
def measured_checkpoint(self, *args, **kwargs):
    progress("checkpoint_" + str(kwargs.get("n_steps")))
    result = original_checkpoint(self, *args, **kwargs)
    jax.block_until_ready((result.gradient, result.parameter_gradient))
    progress("checkpoint_complete")
    return result
CheckpointedIntegrator.value_and_grad = measured_checkpoint
save()
try:
    case = CASES["geometry_local"]
    ocean = research.ResearchOcean(config, case)
    ocean.geometry_reference_progress = progress
    response = research.Response(ocean, research.control_indices(case), config)
    fit = jnp.asarray(prior["metrics"]["fitted"])
    assert dict(ocean.sim.state.settings.items()) == checks.metrics["model_settings"]
    assert float(ocean.initial.variables.time) == checks.metrics["prepared_time_seconds"]
    research.geometry_validation(response, fit, checks)
    report.update(status="passed" if all(item["passed"] for item in checks.items) else "failed", completed_case=True, phase="complete")
except Exception as error:
    report.update(status="error", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
save()
print(dict(status=report["status"], checks=len(checks.items), seconds=report["seconds"], error=report.get("error")))
