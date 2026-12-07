"""Reconstruct every saved refined initial-state finite-difference comparison."""

from pathlib import Path
import hashlib
import json
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
parent_path = root / "geometry-refined-initial-product-resume-gpu/result.json"
output = root / "refined-initial-product-verification.json"
assert not output.exists()
parent = json.loads(parent_path.read_text())
assert parent["status"] == "measured" and parent["new_ocean_steps"] == 0 and not parent["completed_case"]
assert parent["new_jvp_evaluations"] == 0
assert all(row["bitwise_equal"] for row in parent["initial_replay"])
started = time.perf_counter()
for reference in (parent["producer"], parent["initial_jvp"], *parent["parents"]):
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
with zipfile.ZipFile(parent["provenance"]["source_snapshot"]) as archive:
    for name, digest in parent["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
rows = []
with np.load(parent["initial_jvp"]["path"]) as initial:
    assert set(initial.files) == {prefix + name for name in parent["floating_fields"] for prefix in ("value_", "tangent_")}
    for sample in parent["samples"]:
        reference = sample["arrays"]
        assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
        fields = []
        with np.load(reference["path"]) as arrays:
            assert set(arrays.files) == {prefix + name for name in parent["floating_fields"] for prefix in ("plus_", "minus_")}
            for measured in sample["fields"]:
                name = measured["field"]
                tangent = initial["tangent_" + name]
                assert np.isfinite(initial["value_" + name]).all() and np.isfinite(tangent).all()
                secant = (arrays["plus_" + name] - arrays["minus_" + name]) / (2 * sample["epsilon"])
                error, norm = float(np.linalg.norm(secant - tangent)), float(np.linalg.norm(tangent))
                passed = bool(np.isfinite(secant).all() and error <= parent["relative_tolerance"] * norm + parent["absolute_tolerance"])
                assert error == measured["error"] and norm == measured["tangent_norm"] and passed == measured["passed"]
                fields.append(dict(field=name, error=error, tangent_norm=norm, passed=passed))
        assert {field["field"] for field in fields} == set(parent["floating_fields"])
        passed = all(field["passed"] for field in fields)
        assert passed == sample["all_fields_passed"]
        rows.append(dict(epsilon=sample["epsilon"], all_fields_passed=passed, fields=fields))
assert parent["refined_initial_product_verified"] == (sum(row["all_fields_passed"] for row in rows) >= 2)
report = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    floating_fields=parent["floating_fields"], samples=rows,
    refined_initial_product_verified=parent["refined_initial_product_verified"],
    new_ocean_steps=0, completed_case=False, seconds=time.perf_counter() - started,
    scope="Independently reconstruct each field's paired secant, tangent error, finite-value checks and "
          "two-scale decision from preserved arrays, with source and producer binding. No model execution, "
          "endpoint projection, thirty-day response, adjoint or case acceptance is performed.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print("Verified refined initialization fields", len(parent["floating_fields"]),
      [(row["epsilon"], row["all_fields_passed"]) for row in rows])
