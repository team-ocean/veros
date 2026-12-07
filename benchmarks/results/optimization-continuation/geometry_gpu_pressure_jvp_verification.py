"""Verify the bounded GPU pressure and timestep-JVP evidence chain."""

from pathlib import Path
import ast
import hashlib
import json
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

root = Path(__file__).resolve().parent
output = root / "geometry-gpu-pressure-jvp-verification.json"
assert not output.exists()
names = (
    "geometry-pressure-coefficient-gpu-tests/result", "geometry-pressure-coefficient-gpu-tests-guard",
    "geometry-pressure-coefficient-gpu-tests-corrected/result", "geometry-pressure-coefficient-gpu-tests-corrected-guard",
    "geometry-native-pressure-transpose-gpu/result", "geometry-native-pressure-transpose-gpu-guard",
    "geometry-native-pressure-capture-gpu/result", "geometry-native-pressure-capture-gpu-guard",
    "geometry-native-pressure-actual-problem-gpu/result", "geometry-native-pressure-actual-problem-gpu-guard",
    "geometry-native-step-jvp-primal-gpu/result", "geometry-native-step-jvp-primal-gpu-guard",
    "geometry-native-step-checkpoint-reverse-gpu/result", "geometry-native-step-checkpoint-reverse-gpu-guard",
)
reports = [json.loads((root / (name + ".json")).read_text()) for name in names]
initial, initial_guard, tests, tests_guard, operator, operator_guard, capture, capture_guard, actual, actual_guard, jvp, jvp_guard, reverse, reverse_guard = reports


def verify(reference):
    with Path(reference["path"]).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == reference["sha256"]


assert initial["status"] == initial_guard["status"] == "error" and initial["tests"] == {}
assert "PluginValidationError" in initial["error"]
assert tests["status"] == "passed" and tests["jit_disabled"] is False
assert tests["devices"] == ["cuda:0"] and len(tests["tests"]) == 3
assert all(row["call"]["outcome"] == "passed" for row in tests["tests"].values())
for path, digest in tests["test_sources"].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
for report, guard in ((tests, tests_guard), (operator, operator_guard), (capture, capture_guard),
                      (actual, actual_guard), (jvp, jvp_guard)):
    assert "stop_reason" not in guard and guard.get("status") is None
    verify(report["producer"])
    verify(report["parent"])
    for path, digest in report["provenance"]["source_sha256"].items():
        if not path.endswith("/triage.py"):
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
assert operator["status"] == "measured" and operator["all_checks_passed"] and len(operator["checks"]) == 11
assert actual["status"] == "measured" and actual["all_checks_passed"] and len(actual["checks"]) == 5
assert all(row["passed"] for row in operator["checks"] + actual["checks"])
assert capture["status"] == "measured" and capture["initial_matches_saved_geometry"]
assert len(capture["endpoint_comparisons"]) == 124 and len(capture["problems"]) == 1
assert all(row["bitwise_equal"] and row["ordinary_sha256"] == row["replay_sha256"] for row in capture["endpoint_comparisons"])
assert actual["captured_primal_bitwise_equal"] and actual["problem"] == capture["problems"][0]
verify(actual["problem"])
with np.load(actual["problem"]["path"]) as arrays:
    data = {name: arrays[name] for name in arrays.files}
shape = data["forcing"].shape
offsets = [tuple(int(value) for value in row) for row in data["offsets"]]
diagonals = [data["diagonal_" + str(index)] for index in range(len(offsets))]


def sparse(diags):
    i, j = np.indices(shape)
    rows, columns, values = [], [], []
    for diagonal, (di, dj) in zip(diags, offsets):
        valid = (i+di >= 0) & (i+di < shape[0]) & (j+dj >= 0) & (j+dj < shape[1])
        rows.extend((i*shape[1]+j)[valid])
        columns.extend(((i+di)*shape[1]+j+dj)[valid])
        values.extend(diagonal[valid])
    return coo_matrix((values, (rows, columns)), shape=(np.prod(shape), np.prod(shape))).tocsc()


matrix = sparse(diagonals)
factor = splu(matrix)
raw_rhs = np.where(data["mask"], data["forcing"], data["boundary"])
reference = factor.solve((raw_rhs * data["scale"]).ravel())
rng = np.random.default_rng(913)
interior = np.zeros(shape, dtype=bool)
interior[2:-2, 2:-2] = data["mask"][2:-2, 2:-2]
directions = [0.02 * value * rng.normal(size=shape) * interior for value in diagonals]
dscale = 0.02 * data["scale"] * rng.normal(size=shape) * interior
df = 0.02 * data["forcing"] * rng.normal(size=shape)
drhs = dscale * raw_rhs + data["scale"] * np.where(data["mask"], df, 0)
tangent = factor.solve(drhs.ravel() - sparse(directions) @ reference)
seed = rng.normal(size=matrix.shape[0])
contraction = float(np.sum(seed.astype(np.longdouble) * tangent.astype(np.longdouble), dtype=np.longdouble))
assert math.isclose(contraction, actual["independent_contraction"], rel_tol=1e-13, abs_tol=1e-13)
for name in ("jvp_contraction", "adjoint_contraction"):
    assert math.isclose(actual[name], contraction, rel_tol=1e-5, abs_tol=1e-9)
assert jvp["status"] == "measured" and jvp["jvp_primal_bitwise_equal"]
assert len(jvp["jvp_primal_comparisons"]) == 124 and all(row["bitwise_equal"] for row in jvp["jvp_primal_comparisons"])
verify(jvp["tangent"])
localization = json.loads(Path(jvp["parent"]["path"]).read_text())
window = next(row["arrays"] for row in localization["windows"] if row["start"] == 0)
verify(window)
with np.load(jvp["tangent"]["path"]) as product, np.load(window["path"]) as seeds:
    terms = [np.sum(product[name].astype(np.longdouble) * seeds["terminal_"+name].astype(np.longdouble), dtype=np.longdouble)
             for name in product.files]
    reconstructed_jvp = float(np.sum(np.asarray(terms, dtype=np.longdouble), dtype=np.longdouble))
assert math.isclose(reconstructed_jvp, jvp["jvp_contraction"], rel_tol=1e-13, abs_tol=1e-13)
queued_source = ast.parse((root / "geometry_native_step_transpose_modes_gpu.py").read_text())
jvp_source = ast.parse(Path(jvp["producer"]["path"]).read_text())


def assignment(tree, name):
    return next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == name for target in node.targets))


for name in ("step", "jvp"):
    assert ast.dump(assignment(queued_source, name)) == ast.dump(assignment(jvp_source, name))
assert reverse_guard["status"] == "resource_stop" and reverse_guard["stop_reason"] == "process_memory_limit"
assert reverse["modes"] == [] and reverse["phase"] == "checkpoint"
verify(reverse["producer"])
verify(reverse["native_jvp"])
report = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(root / (name + ".json")), sha256=hashlib.sha256((root / (name + ".json")).read_bytes()).hexdigest()) for name in names],
    gpu_regressions_passed=3, saved_geometry_pressure_checks_passed=11, captured_pressure_checks_passed=5,
    ordinary_pressure_capture_bitwise_fields=124, ordinary_jvp_primal_bitwise_fields=124,
    independently_reconstructed_actual_pressure_contraction=contraction, independently_reconstructed_timestep_jvp=reconstructed_jvp,
    checkpoint_reverse_result_complete=False, preserved_harness_errors=1, preserved_reverse_resource_stops=1,
    original_trajectory_transpose_gate_cleared=False, completed_case=False, new_ocean_steps=0,
    scope="Verify source-bound GPU records, independent captured-pressure scalar contractions and the saved native "
          "one-step JVP. Bind unchanged queued JVP expressions, bitwise ordinary/observed/JVP endpoint comparisons, "
          "the initial recorder error and the terminal reverse cap stop. Actual pressure test directions and seed "
          "remain synthetic. No original trajectory gate or full reverse comparison is promoted.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print("Verified GPU pressure products and native JVP replay; original transpose gate remains open.")
