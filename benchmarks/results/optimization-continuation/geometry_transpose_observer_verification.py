"""Verify native observer replay and independently evaluate transpose records."""

from pathlib import Path
import ast
import copy
import hashlib
import json
import time

import numpy as np

root = Path(__file__).resolve().parent
output = root / "geometry-transpose-observer-verification.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    path = Path(path)
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def verify(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]


paths = [root / name for name in ("geometry-native-step-transpose-observer-gpu/result.json",
         "geometry-native-step-transpose-observer-gpu-guard.json", "geometry-native-step-transpose-barrier-v2-gpu/result.json",
         "geometry-native-step-transpose-barrier-v2-gpu-guard.json", "geometry-native-step-transpose-barrier-gpu/result.json",
         "geometry-native-step-checkpoint-reverse-reserve-gpu/result.json", "geometry-native-mixing-reduction-gpu/result.json")]
observed, guard, barrier, barrier_guard, error, original, reduction = [json.loads(path.read_text()) for path in paths]
assert observed["status"] == barrier["status"] == original["status"] == "measured"
assert error["status"] == "error" and "UnboundLocalError" in error["error"]
for report in (observed, barrier, original, reduction):
    verify(report["producer"])
for report in (observed, barrier):
    verify(report["controlled_override"]["original_source"])
    verify(report["controlled_override"]["generated_source"])
for report in (guard, barrier_guard):
    assert "status" not in report and "stop_reason" not in report
    assert report["resource_budget"]["available_reserve_mib"] == 1500
    assert report["resource_budget"]["process_memory_mib"] == 4000
source = Path(observed["controlled_override"]["original_source"]["path"])
function = next(node for node in ast.parse(source.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == "tdma")
for report, kind in ((observed, "observer"), (barrier, "barrier")):
    expected = copy.deepcopy(function)
    transpose = next(node for node in expected.body if isinstance(node, ast.FunctionDef) and node.name == "transpose_solve")
    index = next(i for i, node in enumerate(transpose.body) if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "solution" for target in node.targets))
    if kind == "observer":
        transpose.body.insert(index + 1, ast.parse("jax.debug.callback(observe_transpose, lower, b, upper, rhs, solution, ordered=True)").body[0])
    else:
        transpose.body.insert(index, ast.parse("lower, diagonal, upper, rhs = jax.lax.optimization_barrier((lower, b, upper, rhs))").body[0])
        transpose.body[index + 1].value.args[1] = ast.Name(id="diagonal", ctx=ast.Load())
    actual = ast.parse(Path(report["controlled_override"]["generated_source"]["path"]).read_text())
    assert ast.dump(ast.Module(body=[expected], type_ignores=[])) == ast.dump(actual)
    verify(report["modes"][0]["gradient"])
verify(original["modes"][0]["gradient"])
with np.load(original["modes"][0]["gradient"]["path"]) as baseline:
    comparisons = {}
    for report, name in ((observed, "observer"), (barrier, "barrier")):
        with np.load(report["modes"][0]["gradient"]["path"]) as actual:
            assert set(actual.files) == set(baseline.files) and len(actual.files) == 124
            comparisons[name] = all(actual[field].tobytes() == baseline[field].tobytes() for field in baseline.files)
assert comparisons["barrier"], "The barrier comparison needs separate interpretation"
verify(reduction["input_arrays"])
with np.load(reduction["input_arrays"]["path"]) as arrays:
    coefficients = [arrays[f"coefficient_{index}"] for index in range(6)]
expected_matrices = {}
for offset, name in ((0, "redi"), (3, "vertical")):
    lower, diagonal, upper = coefficients[offset:offset + 3]
    expected_matrices[name] = (np.concatenate((np.zeros_like(upper[..., :1]), upper[..., :-1]), axis=-1),
                               diagonal, np.concatenate((lower[..., 1:], np.zeros_like(lower[..., :1])), axis=-1))
rows = []
for index, item in enumerate(observed["transpose_records"]):
    verify(item)
    with np.load(item["path"]) as arrays:
        lower, diagonal, upper, rhs, solution = [arrays[name] for name in ("lower", "diagonal", "upper", "rhs", "solution")]
        a, b, c, d, x = [value.astype(np.longdouble) for value in (lower, diagonal, upper, rhs, solution)]
        residual = b * x - d
        residual[..., 1:] += a[..., 1:] * x[..., :-1]
        residual[..., :-1] += c[..., :-1] * x[..., 1:]
        norm = np.linalg.norm(np.ravel(d))
        relative = float(np.linalg.norm(np.ravel(residual)) / norm) if norm else None
        matches = {}
        if diagonal.shape == coefficients[0].shape:
            for name, expected in expected_matrices.items():
                matches[name] = dict(bitwise_equal=all(value.tobytes() == reference.tobytes() for value, reference in zip((lower, diagonal, upper), expected)),
                                     maximum_absolute_difference=max(float(np.max(abs(value - reference))) for value, reference in zip((lower, diagonal, upper), expected)),
                                     selected_columns=[dict(interior_index=list(column), maximum_absolute_difference=max(float(np.max(abs(value[column] - reference[column]))) for value, reference in zip((lower, diagonal, upper), expected))) for column in ((85,27), (80,31))])
        rows.append(dict(index=index, arrays=item, shape=list(diagonal.shape), rhs_norm=float(norm),
                         relative_residual=relative, maximum_absolute_residual=float(np.max(abs(residual))),
                         ordinary_mixing_comparisons=matches))
result = dict(status="passed", producer=ref(__file__), parents=[ref(path) for path in paths],
              exact_controlled_asts_verified=True, full_gradient_replay=comparisons,
              attribution_admitted=comparisons["observer"], transpose_records=rows,
              resource_budgets=dict(observer=guard["resource_budget"], barrier=barrier_guard["resource_budget"]),
              new_ocean_steps=0, completed_case=False, seconds=time.perf_counter() - started,
              scope="The identity barrier is rejected as a remedy because the full failing gradient is unchanged. Native transpose observations support attribution only when all 124 gradient fields replay bitwise. Residuals and ordinary-matrix comparisons are recomputed from saved float64 operands in extended precision. They do not identify an unobserved compiler pass.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: result[key] for key in ("status", "full_gradient_replay", "attribution_admitted", "seconds")}))
