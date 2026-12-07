"""Verify complete local geometry evidence and reject damaged copies."""
from pathlib import Path
import copy
import hashlib
import json
import tempfile
import time
import zipfile

from benchmarks.ad_demos.baseline import configure
configure("cpu")
import pytest
from benchmarks.ad_demos.geometry_evidence import verify_local_geometry
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).parent
output = root / "geometry-local-completion-verified.json"
assert not output.exists()
started = time.perf_counter()
case_path = root / "geometry-local-design-resume/result.json"
original = json.loads(case_path.read_text())
verified = verify_local_geometry(root, "geometry-local-design-resume/result.json")
assert verified["valid"], verified.get("reason")
report = dict(status="running", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    provenance=collect(dict(setup="global_4deg", device="cpu"), source_directory=root / "geometry-local-completion-verified-sources"),
    verification=verified, mutations=[], collected=[], phases=[],
    scope="Complete staged 33-check local global-grid geometry program. Validate exact retained prefix, archives, numerical criteria, measured design targets and fresh canonical grid value/gradient. Reject damaged copies; no ocean evaluations are repeated.")
def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)
save()
with tempfile.TemporaryDirectory(prefix="geometry-proof-", dir=root) as temporary:
    scratch = Path(temporary)
    def reject(name, mutate):
        damaged = copy.deepcopy(original)
        mutate(damaged)
        path = scratch / (name + ".json")
        write_result(path, damaged)
        result = verify_local_geometry(scratch, path.name)
        assert not result["valid"], name
        report["mutations"].append(dict(name=name, rejected=True, reason=result.get("reason")))
        save()
    reject("incomplete", lambda d: d.update(completed_case=False))
    reject("missing_check", lambda d: d["checks"].pop())
    reject("changed_retained_check", lambda d: d["checks"][0].update(passed=False))
    reject("short_retained_prefix", lambda d: d.update(retained_prefix_count=24))
    reject("changed_physics", lambda d: d["config"].update(physics="fixed"))
    reject("changed_horizon", lambda d: d["config"].update(steps=2))
    reject("broken_parent_hash", lambda d: d["parent"].update(sha256="0" * 64))
    reject("missing_fresh_gradient", lambda d: d.update(fresh_grid_gradient_verified=False))
    reject("wrong_canonical", lambda d: d["grid_audit_reuse"].update(canonical_value=0))
    reject("changed_fitted_controls", lambda d: d["metrics"]["fitted"].__setitem__(0, 0.8))
    reject("weakened_depth_product_tolerance", lambda d: d["checks"][27]["detail"].update(rtol=0.1))
    reject("wrong_depth_derivative", lambda d: d["metrics"]["gradient_audits"][2].update(derivative=0))
    reject("insufficient_depth_samples", lambda d: d["metrics"]["gradient_audits"][2].update(samples=d["metrics"]["gradient_audits"][2]["samples"][:1]))
    def unresolved_taylor(d):
        audit = d["metrics"]["gradient_audits"][2]
        for row in audit["samples"]:
            remainder = row["epsilon"] ** 1.1
            row["plus"] = audit["value"] + row["epsilon"] * audit["derivative"] + remainder
            row["minus"] = audit["value"] - row["epsilon"] * audit["derivative"] + remainder
    reject("unresolved_depth_taylor", unresolved_taylor)
    def false_target(d):
        d["checks"][25]["passed"] = False
        d["status"] = "failed"
    reject("false_scientific_target", false_target)
    reject("changed_design_history", lambda d: d["metrics"]["grid_accuracy_history"].__setitem__(-1, 10))
    reject("excess_depth_norm", lambda d: d["metrics"].update(depth_design_controls=[2, 0]))
    def source_change(d, name, suffix, transform):
        path = scratch / (suffix + ".zip")
        with zipfile.ZipFile(d["provenance"]["source_snapshot"]) as before, zipfile.ZipFile(path, "w") as after:
            for member in before.namelist():
                contents = before.read(member)
                if member == name:
                    contents = transform(contents)
                    d["provenance"]["source_sha256"][name] = hashlib.sha256(contents).hexdigest()
                after.writestr(member, contents)
        d["provenance"]["source_snapshot"] = str(path)
    reject("changed_eos_source", lambda d: source_change(d, "veros/core/density/gsw.py", "eos", lambda b: b + b"\n# modified\n"))
    reject("changed_grid_projection", lambda d: source_change(d, "benchmarks/ad_demos/grid_reference.py", "projection", lambda b: b + b"\n# modified\n"))
    reject("changed_response_map", lambda d: source_change(d, "benchmarks/ad_demos/responses.py", "response", lambda b: b.replace(b"def full(self, z):", b"def full(self, z, altered=False):")))
    reject("changed_grid_objective", lambda d: source_change(d, "benchmarks/ad_demos/research.py", "objective", lambda b: b.replace(b"z = fit.at[2].set(grid_coordinate[0])", b"z = fit.at[2].set(2 * grid_coordinate[0])")))
    reject("invalid_target_source", lambda d: source_change(d, "benchmarks/ad_demos/research.py", "syntax", lambda b: b + b"\nnot valid Python !\n"))
    reject("changed_reference_dispatch", lambda d: source_change(d, "benchmarks/ad_demos/geometry_reference.py", "dispatch", lambda b: b.replace(b"error=values[0]", b"error=2 * values[0]")))

measurement = report

class Progress:
    def pytest_collection_finish(self, session):
        report["collected"] = [item.nodeid for item in session.items]
        save()
    def pytest_runtest_logreport(self, report):
        measurement["phases"].append(dict(node=report.nodeid, when=report.when, outcome=report.outcome, seconds=report.duration))
        save()
code = pytest.main(["-q", "test/ad_triage_test.py", "test/geometry_reference_scope_test.py", "--tb=short"], plugins=[Progress()])
report.update(status="passed" if code == 0 else "failed", pytest_exit_code=int(code))
save()
raise SystemExit(code)
