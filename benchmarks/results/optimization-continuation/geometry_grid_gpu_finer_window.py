"""Probe a predeclared narrow grid-control interval with saved GPU derivatives."""

from pathlib import Path
import ast
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
parent_path = root / "geometry-trajectory-grid-audit-deterministic-gpu/result.json"
parent = json.loads(parent_path.read_text())
guard_path = root / "geometry-trajectory-grid-audit-deterministic-gpu-guard.json"
guard = json.loads(guard_path.read_text())
assert guard["status"] == "resource_stop" and guard["stop_reason"] == "available_memory_reserve"
assert len(parent["checks"]) == 3 and all(check["passed"] for check in parent["checks"])
assert [sample["epsilon"] for sample in parent["metrics"]["gradient_audits"][0]["samples"]] == [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5]
for reference in (parent["producer"], parent["parent"]):
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
for name, digest in parent["provenance"]["source_sha256"].items():
    if not name.endswith("/triage.py"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
assert "xla_gpu_deterministic_ops" not in os.environ.get("XLA_FLAGS", "")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true"
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.90",
                  JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure
configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response

directory = root / "geometry-grid-gpu-finer-window"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
config = dict(parent["config"], artifact_directory=str(directory))
audit = parent["metrics"]["gradient_audits"][0]
fit_report = json.loads(Path(parent["parent"]["path"]).read_text())
report = dict(
    status="running", config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    parent_guard=dict(path=str(guard_path), sha256=hashlib.sha256(guard_path.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    retained_derivative=audit["derivative"], retained_value=audit["value"], samples=[], completed_case=False,
    new_objective_derivative_products=0, predeclared_scales=[4e-10, 3e-10, 2e-10, 1.5e-10, 1e-10],
    remaining_original_scales=[1e-5, 3e-6, 1e-6],
    scope="Forward-only continuation of the resource-stopped thirty-day GPU grid audit. Complete its three "
          "remaining original scales, then, if unresolved, test five scales around "
          "the archived CPU's single fine-scale match. Reuse the saved GPU derivative only after exact "
          "baseline replay and source/configuration checks; forbid new AD. Stop only after two consecutive "
          "differences meet the unchanged rtol=2e-3/atol=1e-8 and satisfy the original Taylor-order or remainder "
          "floor rule. Preserve original CPU failures and GPU resource stops; this accepts no design or case.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def reject(*args, **kwargs):
    raise AssertionError("Fine-window supplement must not execute new derivative products")


save()
try:
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    assert dict(ocean.sim.state.settings.items()) == parent["native_model_settings"]
    response = Response(ocean, jnp.asarray([12, 13, 14, 15]), config)
    assert response.steps * ocean.dt == 30 * 86400
    fit = jnp.asarray(fit_report["metrics"]["fitted"])
    point = jnp.asarray(audit["point"])
    program = ast.parse(Path("benchmarks/ad_demos/research.py").read_text())
    function = next(node for node in ast.walk(program) if isinstance(node, ast.FunctionDef) and node.name == "accuracy")
    assert hashlib.sha256(ast.dump(function, include_attributes=False).encode()).hexdigest() == parent["accuracy_ast_sha256"]
    namespace = dict(fit=fit, ocean=ocean, response=response, checks=Checks(on_update=save), jnp=jnp)
    exec(compile(ast.Module(body=[function], type_ignores=[]), "native-grid-accuracy", "exec"), namespace)
    accuracy = namespace["accuracy"]
    report["phase"] = "exact_baseline_replay"
    save()
    value = float(accuracy(point))
    report["canonical_value"] = value
    report["baseline_exactly_equal"] = value == parent["canonical_value"]
    save()
    assert report["baseline_exactly_equal"]
    jax.jvp = jax.grad = jax.value_and_grad = reject
    resolved = False
    for epsilon in report["remaining_original_scales"] + report["predeclared_scales"]:
        report["phase"] = f"epsilon_{epsilon}"
        save()
        assert float((point + epsilon)[0]) != float(point[0]) != float((point - epsilon)[0])
        plus, minus = float(accuracy(point + epsilon)), float(accuracy(point - epsilon))
        derivative = (plus - minus) / (2 * epsilon)
        remainder = abs(plus - audit["value"] - epsilon * audit["derivative"])
        report["samples"].append(dict(epsilon=epsilon, plus=plus, minus=minus, derivative=derivative,
                                      remainder=remainder, matches=bool(np.isclose(derivative, audit["derivative"], rtol=2e-3, atol=1e-8))))
        pair = report["samples"][-2:]
        if len(pair) == 2 and all(sample["matches"] and sample["epsilon"] in report["predeclared_scales"] for sample in pair):
            a, b = pair
            order = float(np.log(a["remainder"] / b["remainder"]) / np.log(a["epsilon"] / b["epsilon"])) if min(a["remainder"], b["remainder"]) > 1e-13 else None
            floor = 1e-9 * max(1, abs(audit["value"]))
            resolved = bool((order is not None and 1.7 < order < 2.3) or max(a["remainder"], b["remainder"]) <= floor)
            report["last_matching_pair"] = dict(order=order, original_remainder_floor=floor, resolved=resolved)
        save()
        if epsilon == report["remaining_original_scales"][-1]:
            original = audit["samples"] + [sample for sample in report["samples"] if sample["epsilon"] in report["remaining_original_scales"]]
            rem = [abs(sample["plus"] - audit["value"] - sample["epsilon"] * audit["derivative"]) for sample in original]
            orders = [float(np.log(a / b) / np.log(ea["epsilon"] / eb["epsilon"])) if a > 1e-13 and b > 1e-13 else None
                      for a, b, ea, eb in zip(rem[:-1], rem[1:], original[:-1], original[1:])]
            matches = sum(np.isclose((sample["plus"] - sample["minus"]) / (2 * sample["epsilon"]), audit["derivative"], rtol=2e-3, atol=1e-8) for sample in original)
            taylor = any(order is not None and 1.7 < order < 2.3 for order in orders) or max(rem) <= 1e-9 * max(1, abs(audit["value"]))
            report["original_nine_scale_matches"] = int(matches)
            report["original_nine_scale_taylor_passed"] = bool(taylor)
            report["original_nine_scales_resolved"] = bool(matches >= 2 and taylor)
            save()
            if report["original_nine_scales_resolved"]:
                break
        if resolved:
            break
    report.update(status="measured", phase="complete", resolved_narrow_window=resolved)
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
