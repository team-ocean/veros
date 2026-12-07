"""Reconstruct prepared linear residuals, Armijo acceptance and the root threshold."""

from pathlib import Path
import ast
import hashlib
import json
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
parent_path = root / "global-equilibrium-prepared-linear-gpu/result.json"
output = root / "prepared-linear-verification.json"
assert not output.exists()
parent = json.loads(parent_path.read_text())
assert parent["status"] == "measured" and not parent["completed_case"]
started = time.perf_counter()
for reference in (parent["producer"], parent["restart"], *parent["parents"]):
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
with zipfile.ZipFile(parent["provenance"]["source_snapshot"]) as archive:
    for name, digest in parent["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
    tree = ast.parse(archive.read("veros/adjustment.py"))
    engine = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ImplicitResponse")
    solve = next(node for node in engine.body if isinstance(node, ast.FunctionDef) and node.name == "solve")
    root_gate = [node for node in ast.walk(solve) if isinstance(node, ast.If)
                 and ast.unparse(node.test) == "norm < self.tolerance * 0.1"]
    assert len(root_gate) == 1
    assert "stopping = 'full_state_tolerance'" in ast.unparse(root_gate[0])
assert parent["root_acceptance_threshold"] == 0.1 * parent["tolerance_parameter"] == 1e-12
with np.load(parent["restart"]["path"]) as arrays:
    state, value, inputs = arrays["state"], arrays["value"], arrays["inputs"]
rhs = value - state
norm = lambda vector: float(np.max(np.abs(vector), initial=0))
assert norm(rhs) == parent["initial_state_residual"]
field_audit = []
for row in parent["field_audit"]:
    assert len(row["fields"]) == 16
    passes = []
    for field in row["fields"]:
        passed = bool(np.isfinite(field["error"]) and field["error"] <= 2e-3 * field["tangent_norm"] + 1e-8)
        assert passed == field["passed"]
        passes.append(passed)
    field_audit.append(dict(epsilon=row["epsilon"], all_fields_passed=all(passes)))
assert parent["native_product_verified"] == (sum(row["all_fields_passed"] for row in field_audit) >= 2)
rows = []
for method in parent["methods"]:
    reference = method["arrays"]
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
    with np.load(reference["path"]) as arrays:
        candidate, product = arrays["solution"], arrays["native_product"]
        assert np.array_equal(arrays["rhs"], rhs)
    residual = norm(candidate - product - rhs) / norm(rhs)
    assert residual == method["native_residual"]
    admitted = bool(np.isfinite(residual) and residual < 0.1)
    assert admitted == method["newton_admission"]
    assert method["sensitivity_gate"] == bool(method["info"] == 0 and residual < 1e-5)
    accepted = [trial for trial in method["line_search"] if trial.get("accepted")]
    assert len(accepted) <= 1
    for trial in method["line_search"]:
        assert admitted
        if "residual" in trial:
            assert trial["accepted"] == (trial["residual"] < (1 - 1e-4 * 0.5 ** trial["power"]) * norm(rhs))
    if "accepted_state" in method:
        assert len(accepted) == 1
        reference = method["accepted_state"]
        assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
        with np.load(reference["path"]) as arrays:
            assert np.array_equal(arrays["inputs"], inputs)
            assert np.array_equal(arrays["state"], state + 0.5 ** accepted[0]["power"] * candidate)
            assert norm(arrays["state"] - arrays["value"]) == accepted[0]["residual"]
    else:
        assert not accepted
    rows.append(dict(degree=method["degree"], residual=residual, newton_admission=admitted,
                     accepted_trial=accepted[0] if accepted else None))
report = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    field_audit_arithmetic=field_audit, methods=rows, root_tolerance_parameter=1e-11,
    root_acceptance_threshold=1e-12, prepared_state_gate_passed=bool(norm(rhs) < 1e-12),
    preparation_gate_label_correction="The preparation report uses the 1e-11 tolerance parameter as its labelled state gate. "
                                      "Production root acceptance is strict residual <0.1*tolerance, hence <1e-12. "
                                      "The prepared candidate fails both tests, so its classification is unchanged.",
    new_ocean_steps=0, completed_case=False, seconds=time.perf_counter() - started,
    scope="Independent reconstruction of saved native linear residuals, accepted trial state vectors and Armijo "
          "inequalities. Derive the production root threshold from the archived solver AST. Field-audit arithmetic "
          "is checked from recorded errors; the ocean/JVP/finite differences are not independently replayed here. "
          "No root, sensitivity, spectrum, physical state or case acceptance follows.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print("Verified prepared native linear residuals", rows)
