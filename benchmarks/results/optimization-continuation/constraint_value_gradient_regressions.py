"""Verify lazy constraint derivatives against the retained paired-evaluation solver."""

from pathlib import Path
import ast
import hashlib
import json
import time
import zipfile
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from benchmarks.ad_demos import inverse
from benchmarks.ad_demos.provenance import collect

root = Path(__file__).resolve().parent
parent_path = root / "public-tke-terminal-overturning-audit/result.json"
parent = json.loads(parent_path.read_text())
assert parent["status"] == "passed"
directory = root / "constraint-value-gradient-regressions"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
with zipfile.ZipFile(parent["provenance"]["source_snapshot"]) as archive:
    old_source = archive.read("benchmarks/ad_demos/inverse.py")
assert hashlib.sha256(old_source).hexdigest() == parent["provenance"]["source_sha256"]["benchmarks/ad_demos/inverse.py"]
old, current = ast.parse(old_source), ast.parse(Path("benchmarks/ad_demos/inverse.py").read_bytes())
old_function = next(
    node for node in old.body if isinstance(node, ast.FunctionDef) and node.name == "constrained_minimum"
)
current_function = next(
    node for node in current.body if isinstance(node, ast.FunctionDef) and node.name == "constrained_minimum"
)
old.body.remove(old_function)
current.body.remove(current_function)
assert ast.dump(old) == ast.dump(current)
namespace = dict(vars(inverse))
exec(compile(ast.Module(body=[old_function], type_ignores=[]), "retained_inverse.py", "exec"), namespace)
reference = namespace["constrained_minimum"]


def measured(solver):
    calls = dict(values=0, gradients=0)

    def expression(z):
        return 0.2 - (1 - z[0]) ** 2 - 100 * (z[1] - z[0] ** 2) ** 2

    def scalar(z):
        calls["values"] += 1
        return expression(z)

    def differentiate(z):
        calls["gradients"] += 1
        return jax.value_and_grad(expression)(z)

    point, diagnostic = solver(scalar, jnp.zeros(2), value_and_grad_fn=differentiate)
    return dict(controls=np.asarray(point).tolist(), calls=calls, diagnostic=diagnostic)


before, after = measured(reference), measured(inverse.constrained_minimum)
assert before["diagnostic"]["success"] and after["diagnostic"]["success"]
assert np.array_equal(before["controls"], after["controls"])
assert after["calls"]["gradients"] < before["calls"]["gradients"]
saved = before["calls"]["gradients"] - after["calls"]["gradients"]
extra_values = after["calls"]["values"] - before["calls"]["values"]
names = ["test/ad_finite_test.py", "test/optimization_progress_test.py"]
report = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    provenance=collect(dict(setup="acc", device="cpu"), source_directory=directory / "sources"),
    tests={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in names},
    reference_solver=before,
    current_solver=after,
    fewer_gradient_calls=saved,
    extra_value_calls=extra_values,
    gradient_to_value_break_even_ratio=extra_values / saved,
    only_constrained_minimum_changed=True,
    scope="Same SLSQP feasibility/cost problem, scientific tolerances and constrained solution as the "
    "retained paired-evaluation implementation. Separate scalar trial values from requested derivatives; "
    "rejected trials need no adjoint. The call-count comparison is a nonlinear analytic problem, not an "
    "ocean wall-time benchmark. Only the optimizer function changes; physical derivative evidence remains "
    "on its recorded numerical map. Existing native ocean checks are retained separately.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
code = pytest.main(
    [*names, "--backend", "jax", "-k", "not scientific_ocean", "-q", "--junitxml=" + str(directory / "tests.xml")]
)
report.update(status="passed" if code == 0 else "failed", returncode=int(code), seconds=time.perf_counter() - started)
output.write_text(json.dumps(report, indent=2) + "\n")
raise SystemExit(code)
