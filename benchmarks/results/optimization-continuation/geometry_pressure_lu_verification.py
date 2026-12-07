"""Verify the native pressure-oracle forward evidence and reverse resource stop."""

from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

root = Path(__file__).resolve().parent
output = root / "geometry-pressure-lu-verification.json"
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


smoke = read("pressure-sparse-lu-smoke/result")
assert smoke["status"] == "passed"
sources(smoke)
assert {row["tag"] for row in smoke["records"]} == {0, 1}
assert np.isclose(smoke["jvp_contraction"], smoke["independent_contraction"], rtol=1e-12, atol=1e-13)
assert np.isclose(smoke["adjoint_contraction"], smoke["independent_contraction"], rtol=1e-12, atol=1e-13)
jvp = read("geometry-native-step-pressure-lu-jvp-gpu/result")
guard = read("geometry-native-step-pressure-lu-jvp-gpu-guard")
reverse = read("geometry-native-step-pressure-lu-reverse-gpu/result")
reverse_guard = read("geometry-native-step-pressure-lu-reverse-gpu-guard")
original = read("geometry-native-step-jvp-primal-gpu/result")
capture = read("geometry-native-pressure-capture-gpu/result")
localization = read("geometry-inverse-transpose-localization-gpu/result")
for report in (jvp, reverse, original, capture):
    sources(report)
for metadata in (smoke["oracle"], jvp["pressure_sparse_lu_override"], reverse["pressure_sparse_lu_override"]):
    for name in ("original_source", "experimental_source", "helper"):
        verify(metadata[name])
    assert metadata["physical_gate_unchanged"] and metadata["operator_and_implicit_rule_unchanged"]
    assert metadata["adopted"] is False
assert jvp["status"] == "measured" and guard.get("status") is None
assert jvp["jvp_primal_bitwise_equal"] and len(jvp["jvp_primal_comparisons"]) == 124
assert all(row["bitwise_equal"] for row in jvp["jvp_primal_comparisons"])
assert len(jvp["pressure_solves"]) == 3
assert [row["phase"] for row in jvp["pressure_solves"]] == ["ordinary_step", "jvp", "jvp"]
assert all(not row["transposed"] for row in jvp["pressure_solves"])
problem = capture["problems"][0]
verify(problem)
with np.load(problem["path"]) as data:
    original_data = {name: data[name] for name in data.files}
problems = []
residuals = []
for row in jvp["pressure_solves"]:
    verify(row["arrays"])
    with np.load(row["arrays"]["path"]) as data:
        problem = {name: data[name] for name in data.files}
    problems.append(problem)
    rhs = problem["rhs"]
    assert np.array_equal(problem["offsets"], original_data["offsets"])
    i, j = np.indices(rhs.shape)
    rows, columns, entries = [], [], []
    for index, (di, dj) in enumerate(problem["offsets"]):
        diagonal = problem["diagonal_" + str(index)]
        assert np.array_equal(diagonal, original_data["diagonal_" + str(index)])
        valid = (i+di >= 0) & (i+di < rhs.shape[0]) & (j+dj >= 0) & (j+dj < rhs.shape[1])
        rows.extend((i*rhs.shape[1]+j)[valid])
        columns.extend(((i+di)*rhs.shape[1]+j+dj)[valid])
        entries.extend(diagonal[valid])
    matrix = coo_matrix((entries, (rows, columns)), shape=(rhs.size, rhs.size)).tocsc()
    matrix.eliminate_zeros()
    reference = splu(matrix).solve(rhs.ravel())
    np.testing.assert_allclose(problem["solution"].ravel(), reference, rtol=1e-12, atol=1e-12)
    relative = float(np.linalg.norm(matrix@problem["solution"].ravel()-rhs.ravel())/np.linalg.norm(rhs))
    assert relative < 1e-13 and row["relative_residual"] < 1e-13
    residuals.append(relative)
ordinary_rhs = np.where(original_data["mask"], original_data["forcing"], original_data["boundary"])*original_data["scale"]
assert np.array_equal(problems[0]["rhs"], ordinary_rhs)
assert np.array_equal(problems[1]["rhs"], ordinary_rhs)
verify(jvp["tangent"])
verify(original["tangent"])
window = next(row["arrays"] for row in localization["windows"] if row["start"] == 0)
verify(window)
with np.load(jvp["tangent"]["path"]) as product, np.load(window["path"]) as seed:
    contraction = float(np.sum(np.asarray([np.sum(product[name].astype(np.longdouble)*seed["terminal_"+name].astype(np.longdouble), dtype=np.longdouble) for name in product.files], dtype=np.longdouble), dtype=np.longdouble))
assert contraction == jvp["jvp_contraction"]
changed = [row["field"] for row in jvp["ordinary_original_comparisons"] if not row["bitwise_equal"]]
assert changed == ["u", "v", "w", "ssh", "psi"]
assert abs(contraction-original["jvp_contraction"]) < 1e-12
assert reverse["modes"] == reverse["pressure_solves"] == [] and reverse["phase"] == "checkpoint"
assert reverse_guard["status"] == "resource_stop" and reverse_guard["stop_reason"] == "available_memory_reserve"
assert reverse_guard["resource_budget"]["available_reserve_mib"] == 1500
result = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=parents, ordinary_jvp_primal_bitwise_fields=124, original_primal_changed_fields=changed,
    original_pressure_rhs_bitwise_replayed=True, original_pressure_diagonals_bitwise_replayed=True,
    independently_reconstructed_pressure_relative_residuals=residuals,
    jvp_contraction=contraction, original_jvp_contraction=original["jvp_contraction"],
    jvp_contraction_difference=contraction-original["jvp_contraction"],
    native_transpose_rhs_captured=False, reverse_completed=False, production_change_adopted=False,
    original_trajectory_gate_cleared=False, completed_case=False,
    scope="Independent sparse reconstruction verifies actual native ordinary and physical-tangent pressure solves "
          "under the process-local oracle. Its one-step JVP primal matches its ordinary step. Five fields differ "
          "from the original iterative pressure policy. The reverse stops before executing any pressure solve. "
          "These results do not establish the native transpose RHS, a failure cause, or a production remedy.",
)
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: value for key, value in result.items() if key not in ("parents", "producer", "scope")}))
