"""Reconstruct the initial grid control-map audit from saved arrays."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

root = Path(__file__).resolve().parent
parent_path = root / "geometry-grid-initial-product/result.json"
output = root / "geometry-initial-product-verification.json"
assert not output.exists()
parent = json.loads(parent_path.read_text())
assert parent["status"] == "measured" and not parent["completed_case"] and parent["new_ocean_steps"] == 0
started = time.perf_counter()
for reference in (parent["producer"], parent["initial_jvp"], *parent["parents"]):
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
with np.load(parent["initial_jvp"]["path"]) as arrays:
    tangent = {name[8:]: arrays[name] for name in arrays.files if name.startswith("tangent_")}
assert len(tangent) == 22 and all(np.isfinite(array).all() for array in tangent.values())
rows = []
for sample in parent["samples"]:
    reference = sample["arrays"]
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
    groups = []
    with np.load(reference["path"]) as arrays:
        for measured in sample["groups"]:
            name, epsilon = measured["group"], sample["epsilon"]
            secant = (arrays["plus_" + name] - arrays["minus_" + name]) / (2 * epsilon)
            error, norm = float(np.linalg.norm(secant - tangent[name])), float(np.linalg.norm(tangent[name]))
            passed = bool(np.isfinite(secant).all() and error <= parent["relative_tolerance"] * norm + parent["absolute_tolerance"])
            assert error == measured["error"] and norm == measured["tangent_norm"] and passed == measured["passed"]
            groups.append(dict(group=name, error=error, tangent_norm=norm, passed=passed))
    assert len(groups) == 22 and sample["all_groups_passed"] == all(group["passed"] for group in groups)
    rows.append(dict(epsilon=sample["epsilon"], all_groups_passed=sample["all_groups_passed"], groups=groups))
assert parent["initial_product_verified"] == (sum(row["all_groups_passed"] for row in rows) >= 2)
report = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    samples=rows, initial_product_verified=parent["initial_product_verified"], new_ocean_steps=0,
    completed_case=False, seconds=time.perf_counter() - started,
    scope="Independent reconstruction of paired finite differences and tangent discrepancies for sixteen packed "
          "initial prognostic fields, five geometry groups and observations. Verify the recorded per-group "
          "thresholds and two-scale decision. This verifies saved numerical arrays without replaying controls or "
          "covering the refined reference, integrated objective or original thirty-day gate.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print("Verified initial grid control-map groups at", [(row["epsilon"], row["all_groups_passed"]) for row in rows])
