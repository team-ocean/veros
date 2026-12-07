"""Repeat the declared fitted grid-objective audit on current numerical sources."""

from pathlib import Path
import ast
import hashlib
import json
import os
import sys
import time
import traceback
import zipfile

assert "xla_gpu_deterministic_ops" not in os.environ.get("XLA_FLAGS", "")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true"
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.90", JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax.numpy as jnp
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.finite_response import ControlObjective
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response

root = Path(__file__).resolve().parent
parent_path = root / "geometry-trajectory-validation-resume/result.json"
parent = json.loads(parent_path.read_text())
compatibility_path = root / "current-global-source-compatibility.json"
compatibility = json.loads(compatibility_path.read_text())
assert compatibility["status"] == "passed"
for record in compatibility["sources"]:
    assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["after_sha256"]
directory = root / "geometry-trajectory-grid-audit-deterministic-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
config = dict(parent["config"], device="gpu", artifact_directory=str(directory), execution_variant="deterministic", xla_flags=os.environ["XLA_FLAGS"], allocator_fraction="0.90")
assert not config.get("gradient_finer_scales")
started = time.perf_counter()
report = dict(status="running", config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()), provenance=collect(config, source_directory=directory / "sources"), checks=[], metrics={}, completed_case=False, optimization_run=False, scope="Explicit deterministic-XLA GPU and 0.90 allocator variant of the full original gradient_checks audit of the thirty-day refined-grid scalar error at the retained fitted control. Preserve original coarse and conditional smaller scales, numerical thresholds and failed checks. In particular, use the current pressure acceptance/fallback rule. Do not reuse archived primal curves or derivatives, rerun inverse/design stages, or accept a matrix case.")


def save():
    report["seconds"] = time.perf_counter()-started
    write_result(output, report)


checks = Checks(on_update=save)
report["checks"], report["metrics"] = checks.items, checks.metrics
save()
try:
    report["phase"] = "setup"
    save()
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    from veros import runtime_settings
    for name, expected in compatibility["runtime_requirements"].items():
        assert getattr(runtime_settings, name) == expected, name
    assert "veros.core.external.solvers.petsc_jax" not in sys.modules
    report["compatibility"] = dict(path=str(compatibility_path), sha256=hashlib.sha256(compatibility_path.read_bytes()).hexdigest())
    response = Response(ocean, jnp.asarray([12, 13, 14, 15]), config)
    assert response.steps * ocean.dt / 86400 == 30
    assert not ocean.sim.state.settings.enable_tke_positive_diffusion
    report["native_model_settings"] = dict(ocean.sim.state.settings.items())
    for name, value in parent["native_model_settings"].items():
        assert report["native_model_settings"][name] == value, name
    report["prepared_time_seconds"] = float(ocean.initial.variables.time)
    report["response_steps"] = response.steps
    fit = jnp.asarray(parent["metrics"]["fitted"])
    point = fit[2:3]
    program = ast.parse(Path("benchmarks/ad_demos/research.py").read_text())
    function = next(node for node in ast.walk(program) if isinstance(node, ast.FunctionDef) and node.name == "accuracy")
    with zipfile.ZipFile(parent["provenance"]["source_snapshot"]) as archive:
        old_program = ast.parse(archive.read("benchmarks/ad_demos/research.py"))
    old_function = next(node for node in ast.walk(old_program) if isinstance(node, ast.FunctionDef) and node.name == "accuracy")
    assert ast.dump(function, include_attributes=False) == ast.dump(old_function, include_attributes=False)
    namespace = dict(fit=fit, ocean=ocean, response=response, checks=checks, jnp=jnp)
    exec(compile(ast.Module(body=[function], type_ignores=[]), "current-grid-accuracy", "exec"), namespace)
    # Construct native reference providers on a concrete carry before tracing the audit.
    report["canonical_value"] = float(namespace["accuracy"](point))
    prior_path = root / "geometry-trajectory-current-grid-audit/result.json"
    prior = json.loads(prior_path.read_text())
    report["prior_attempt"] = dict(path=str(prior_path), sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest())
    report["archived_cpu_value"] = prior["canonical_value"]
    for engine in ocean._geometry_errors.values():
        engine.key = None
    report["phase"] = "ordinary_scalar_replay"
    save()
    report["replayed_value"] = float(namespace["accuracy"](point))
    report["canonical_scalar_exactly_repeatable"] = report["canonical_value"] == report["replayed_value"]
    save()
    assert bool(jnp.isfinite(report["canonical_value"])) and report["canonical_scalar_exactly_repeatable"]
    report["point"] = point.tolist()
    report["accuracy_ast_sha256"] = hashlib.sha256(ast.dump(function, include_attributes=False).encode()).hexdigest()
    report["phase"] = "original_grid_audit"
    save()
    objective = ControlObjective(namespace["accuracy"])
    response.audit(objective, point, checks, lambda z, seed: namespace["accuracy"](z, True, seed))
    report.update(status="passed", audit_completed=True)
except Exception:
    report.update(status="error", error=traceback.format_exc(), audit_completed=any(item["name"] == "Taylor remainder" for item in checks.items))
    save()
    raise
save()
