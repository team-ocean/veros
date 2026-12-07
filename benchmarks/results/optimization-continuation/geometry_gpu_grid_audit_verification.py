"""Verify the preserved GPU derivative and continued finite-difference evidence."""
from pathlib import Path
import hashlib
import json
import time
import zipfile
import numpy as np

root = Path(__file__).resolve().parent
continuation_path = root / "geometry-grid-gpu-finer-window/result.json"
output = root / "geometry-gpu-grid-audit-verification.json"
assert not output.exists()
continuation = json.loads(continuation_path.read_text())
assert continuation["status"] == "measured" and not continuation["completed_case"]
parent_path = Path(continuation["parent"]["path"])
parent = json.loads(parent_path.read_text())
started = time.perf_counter()
for reference in (continuation["parent"], continuation["parent_guard"], continuation["producer"], parent["producer"], parent["parent"], parent["compatibility"]):
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
guard = json.loads(Path(continuation["parent_guard"]["path"]).read_text())
assert guard["status"] == "resource_stop" and guard["stop_reason"] == "available_memory_reserve"
for report in (parent, continuation):
    with zipfile.ZipFile(report["provenance"]["source_snapshot"]) as archive:
        for name, digest in report["provenance"]["source_sha256"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
assert {k:v for k,v in parent["config"].items() if k != "artifact_directory"} == {k:v for k,v in continuation["config"].items() if k != "artifact_directory"}
assert continuation["new_objective_derivative_products"] == 0 and continuation["baseline_exactly_equal"]
assert parent["canonical_scalar_exactly_repeatable"]
assert parent["response_steps"] * parent["native_model_settings"]["dt_tracer"] == 30 * 86400
assert len(parent["checks"]) == 3 and all(check["passed"] for check in parent["checks"])
audit = parent["metrics"]["gradient_audits"][0]
assert continuation["retained_derivative"] == audit["derivative"]
assert continuation["retained_value"] == audit["value"]
original = audit["samples"] + continuation["samples"][:3]
assert [sample["epsilon"] for sample in original] == [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]

def reconstruct(samples):
    rows, remainders = [], []
    for sample in samples:
        epsilon = sample["epsilon"]
        derivative = (sample["plus"] - sample["minus"]) / (2 * epsilon)
        remainder = abs(sample["plus"] - audit["value"] - epsilon * audit["derivative"])
        assert derivative == sample.get("central_difference", sample.get("derivative"))
        if "matches" in sample:
            assert sample["matches"] == bool(np.isclose(derivative, audit["derivative"], rtol=2e-3, atol=1e-8))
            assert sample["remainder"] == remainder
        remainders.append(remainder)
        rows.append(dict(epsilon=epsilon, derivative=derivative, remainder=remainder,
                         matches=bool(np.isclose(derivative, audit["derivative"], rtol=2e-3, atol=1e-8))))
    orders = [float(np.log(a / b) / np.log(ea["epsilon"] / eb["epsilon"])) if a > 1e-13 and b > 1e-13 else None
              for a,b,ea,eb in zip(remainders[:-1], remainders[1:], rows[:-1], rows[1:])]
    taylor = any(order is not None and 1.7 < order < 2.3 for order in orders) or max(remainders) <= 1e-9 * max(1, abs(audit["value"]))
    return rows, orders, bool(taylor)

rows, orders, taylor = reconstruct(original)
assert continuation["original_nine_scale_matches"] == sum(row["matches"] for row in rows)
assert continuation["original_nine_scale_taylor_passed"] == taylor
assert continuation["original_nine_scales_resolved"] == (sum(row["matches"] for row in rows) >= 2 and taylor)
finer = continuation["samples"][3:]
assert [sample["epsilon"] for sample in finer] == continuation["predeclared_scales"][:len(finer)]
finer_rows, finer_orders, _ = reconstruct(finer) if finer else ([],[],False)
resolved = False
for index in range(1,len(finer_rows)):
    a,b = finer_rows[index-1:index+1]
    order = finer_orders[index-1]
    resolved |= a["matches"] and b["matches"] and ((order is not None and 1.7 < order < 2.3) or max(a["remainder"],b["remainder"]) <= 1e-9 * max(1,abs(audit["value"])))
assert continuation["resolved_narrow_window"] == resolved
report = dict(status="passed", producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              parents=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (parent_path,continuation_path)],
              derivative=audit["derivative"], original_samples=rows, original_orders=orders, original_taylor_passed=taylor,
              original_nine_scale_gate_passed=continuation["original_nine_scales_resolved"], finer_samples=finer_rows,
              supplementary_narrow_window_resolved=resolved, new_ocean_steps=0, completed_case=False, seconds=time.perf_counter()-started,
              scope="Bind the terminal GPU reserve stop, completed three-check AD prefix and exact forward-only continuation. Reconstruct the nine original finite differences and their gates separately from the predeclared finer-window supplement. No full case, design optimization or CPU audit is promoted.")
output.write_text(json.dumps(report,indent=2)+"\n")
print("Verified continued GPU grid evidence", report["original_nine_scale_gate_passed"],resolved)
