"""Verify the pressure-accuracy experiment without promoting its configuration."""

from pathlib import Path
import ast
import copy
import hashlib
import json
import math

import numpy as np

root = Path(__file__).resolve().parent
output = root / "geometry-pressure-accuracy-verification.json"
assert not output.exists()
parents = []


def read(name):
    path = root / (name + ".json")
    parents.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return json.loads(path.read_text())


def verify(reference):
    with Path(reference["path"]).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == reference["sha256"]


def sources(report):
    verify(report["producer"])
    if "parent" in report:
        verify(report["parent"])
    for path, digest in report.get("provenance", {}).get("source_sha256", {}).items():
        if not path.endswith("/triage.py"):
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path


def override(report):
    metadata = report["pressure_accuracy_override"] if "pressure_accuracy_override" in report else report["override"]
    for key in ("original_source", "experimental_source", "helper"):
        verify(metadata[key])
    original_tree = ast.parse(Path(metadata["original_source"]["path"]).read_text())
    cls = next(node for node in original_tree.body if isinstance(node, ast.ClassDef) and node.name == "JAXSciPySolver")
    original = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_set_coefficients")
    assert hashlib.sha256(ast.dump(original).encode()).hexdigest() == metadata["original_method_ast_sha256"]
    generated = ast.parse(Path(metadata["experimental_source"]["path"]).read_text()).body[0]
    targets = [node for node in ast.walk(generated) if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "relative_tolerance" for target in node.targets)]
    assert len(targets) == 1
    assert ast.dump(targets[0].value) == ast.dump(ast.parse("100 * npx.finfo(value.dtype).eps * normalized_norm", mode="eval").body)
    targets[0].value = ast.parse("npx.maximum(1e-8, 100 * npx.finfo(value.dtype).eps) * normalized_norm", mode="eval").body
    assert ast.dump(generated) == ast.dump(original)
    assert metadata["physical_gate_unchanged"] and metadata["solver_requests_unchanged"] and not metadata["adopted"]


analytic = read("pressure-accuracy-regression/result")
assert analytic["status"] == "passed"
sources(analytic)
override(analytic)
assert analytic["before"]["physical_converged"] and not analytic["before"]["transpose_matches"]
assert analytic["after"]["physical_converged"] and analytic["after"]["transpose_matches"]
assert analytic["before"]["jvp"] == 1e-4 and analytic["before"]["vjp"] == 0
assert analytic["after"]["jvp"] == analytic["after"]["vjp"] == 0
ordinary = read("geometry-native-step-pressure-accuracy-ordinary-gpu/result")
jvp = read("geometry-native-step-pressure-accuracy-jvp-split-gpu/result")
original = read("geometry-native-step-jvp-primal-gpu/result")
capture = read("geometry-native-pressure-capture-gpu/result")
localization = read("geometry-inverse-transpose-localization-gpu/result")
for report in (ordinary, jvp, original, capture):
    sources(report)
    assert report["status"] == "measured"
for report in (ordinary, jvp):
    override(report)
    assert report["config"]["pressure_relative_residual_admission"] == "100_eps"
assert all(ordinary["config"][key] == value for key, value in jvp["config"].items() if key != "artifact_directory")
verify(jvp["candidate_ordinary_reference"])
assert jvp["candidate_ordinary_reference"]["sha256"] == parents[1]["sha256"]
verify(ordinary["ordinary"])
verify(jvp["tangent"])
verify(original["tangent"])
hashes = {row["field"]: row["ordinary_sha256"] for row in capture["endpoint_comparisons"]}
with np.load(ordinary["ordinary"]["path"]) as arrays:
    floating = [name for name in arrays.files if np.issubdtype(arrays[name].dtype, np.floating)]
    assert len(floating) == len(hashes) == 124 and set(floating) == set(hashes)
    assert all(hashlib.sha256(arrays[name].tobytes()).hexdigest() == hashes[name] for name in floating)
with np.load(jvp["tangent"]["path"]) as actual, np.load(original["tangent"]["path"]) as expected:
    assert len(actual.files) == len(expected.files) == 124
    assert all(np.array_equal(actual[name], expected[name]) for name in actual.files)
window = next(row["arrays"] for row in localization["windows"] if row["start"] == 0)
verify(window)
with np.load(jvp["tangent"]["path"]) as product, np.load(window["path"]) as seed:
    contraction = float(np.sum(np.asarray([np.sum(product[name].astype(np.longdouble)*seed["terminal_"+name].astype(np.longdouble), dtype=np.longdouble) for name in product.files], dtype=np.longdouble), dtype=np.longdouble))
assert contraction == jvp["jvp_contraction"] == original["jvp_contraction"]
assert jvp["jvp_primal_bitwise_equal"] and len(jvp["jvp_primal_comparisons"]) == 124
assert all(row["bitwise_equal"] for row in jvp["jvp_primal_comparisons"])
for stem in ("geometry-native-step-pressure-accuracy-ordinary-gpu", "geometry-native-step-pressure-accuracy-jvp-split-gpu"):
    guard = read(stem + "-guard")
    assert guard.get("status") is None and "stop_reason" not in guard
for stem in ("geometry-native-pressure-reverse-observer-gpu", "geometry-native-step-pressure-accuracy-jvp-gpu", "geometry-native-step-pressure-accuracy-reverse-split-gpu"):
    guard = read(stem + "-guard")
    assert guard["status"] == "resource_stop" and guard["stop_reason"] == "available_memory_reserve"
    assert guard["resource_budget"]["available_reserve_mib"] == 1500
full_reverse = read("geometry-native-step-pressure-accuracy-reverse-split-gpu/result")
sources(full_reverse)
override(full_reverse)
assert full_reverse["modes"] == [] and full_reverse["phase"] == "checkpoint"
contracted = read("geometry-native-step-pressure-accuracy-reverse-contracted-gpu/result")
contracted_guard = read("geometry-native-step-pressure-accuracy-reverse-contracted-gpu-guard")
sources(contracted)
override(contracted)
result = dict(status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parents=parents,
              ordinary_bitwise_equal_fields=124, tangent_bitwise_equal_fields=124, jvp_contraction=contraction,
              analytic_counterexample_restored=True, full_checkpoint_reverse_completed=False,
              production_change_adopted=False, original_trajectory_gate_cleared=False, completed_case=False,
              contracted_reverse_completed=contracted["status"] == "measured")
if result["contracted_reverse_completed"]:
    assert contracted_guard.get("status") is None and "stop_reason" not in contracted_guard
    verify(contracted["field_contractions"])
    with np.load(contracted["field_contractions"]["path"]) as arrays:
        reverse = float(np.sum(np.asarray([arrays[name] for name in arrays.files], dtype=np.longdouble), dtype=np.longdouble))
    assert reverse == contracted["contraction"]
    matches = bool(np.isclose(reverse, contraction, rtol=1e-5, atol=1e-9))
    assert matches == contracted["transpose_matches"]
    assert contracted["reverse_status"][0] == 0
    result.update(contracted_reverse_contraction=reverse, contracted_reverse_transpose_matches=matches, contracted_reverse_gap=reverse-contraction)
else:
    assert contracted_guard["status"] == "resource_stop" and contracted_guard["stop_reason"] == "available_memory_reserve"
result["scope"] = "The sole runtime override tightens relative pressure admission. The ordinary primal and physical JVP remain bitwise unchanged. Preserve all terminal resource stops and explicitly scope any contracted-output reverse result. No native cause, production remedy or full trajectory acceptance follows from the analytic example or forward parity alone."
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: value for key, value in result.items() if key not in ("parents", "producer", "scope")}))
