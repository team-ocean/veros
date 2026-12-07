"""Recompute the failed grid derivative gate without new ocean evaluations."""

from pathlib import Path
import hashlib
import json
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
output = root / "geometry-trajectory-grid-gate-audit.json"
assert not output.exists()
started = time.perf_counter()
evidence = []


def read(path, digest=None):
    path = Path(path)
    contents = path.read_bytes()
    actual = hashlib.sha256(contents).hexdigest()
    assert digest is None or actual == digest, path
    evidence.append(dict(path=str(path.resolve()), sha256=actual))
    return json.loads(contents)


def linked(record):
    return read(record["path"], record["sha256"])


validation = read(root / "geometry-trajectory-validation-resume/result.json")
guard = read(root / "geometry-trajectory-validation-resume-guard.json")
assert "status" not in guard and "resource_budget" in guard
inverse = linked(validation["parent"])
initial = linked(inverse["parent"])
assert inverse["status"] == initial["status"] == "passed"
assert inverse["inverse_stage_complete"] and len(inverse["checks"]) == 17
assert initial["initial_derivative_gate_cleared"] and len(initial["checks"]) == 7
assert inverse["checks"][:7] == initial["checks"]
assert validation["status"] == "error" and "finite-difference plateau" in validation["error"]
assert validation["checks"][:17] == inverse["checks"] and len(validation["checks"]) == 26
assert validation["canonical_inverse_values"]["controls"] == inverse["metrics"]["fitted"]
assert not validation["completed_case"] and "grid_accuracy_history" not in validation["metrics"]
assert len(validation["metrics"]["gradient_audits"]) == 2
for report in (initial, inverse, validation):
    with zipfile.ZipFile(report["provenance"]["source_snapshot"]) as archive:
        for name, digest in report["provenance"]["source_sha256"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest, name
    path = Path(report["provenance"]["source_snapshot"])
    evidence.append(dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
for name, digest in inverse["provenance"]["source_sha256"].items():
    if name.startswith("veros/") or name in (
        "benchmarks/ad_demos/research.py",
        "benchmarks/ad_demos/research_ocean.py",
        "benchmarks/ad_demos/responses.py",
        "benchmarks/ad_demos/geometry_response.py",
        "benchmarks/ad_demos/geometry_reference.py",
        "benchmarks/ad_demos/finite_response.py",
        "benchmarks/ad_demos/common.py",
    ):
        assert validation["provenance"]["source_sha256"][name] == digest, name
audit = validation["metrics"]["gradient_audits"][1]
epsilon = np.asarray([sample["epsilon"] for sample in audit["samples"]])
plus = np.asarray([sample["plus"] for sample in audit["samples"]])
minus = np.asarray([sample["minus"] for sample in audit["samples"]])
assert np.array_equal(epsilon, [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6])
assert np.isfinite(np.r_[epsilon, plus, minus, audit["value"], audit["derivative"]]).all()
differences = (plus - minus) / (2 * epsilon)
gate = validation["checks"][24]
assert gate["name"] == "finite-difference plateau" and not gate["passed"]
np.testing.assert_array_equal(differences, gate["detail"]["derivatives"])
assert gate["detail"]["ad"] == audit["derivative"]
matches = np.isclose(differences, audit["derivative"], rtol=2e-3, atol=1e-8)
assert int(matches.sum()) == 0
assert [item["name"] for item in validation["checks"] if not item["passed"]] == ["finite-difference plateau"]
settings = validation["native_model_settings"]
assert settings == initial["native_model_settings"]
assert validation["metrics"]["steps"] * settings["dt_tracer"] == 30 * 86400
report = dict(
    status="passed",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    evidence=evidence,
    derivative_gate_passed=False,
    completed_case=False,
    finite_difference_matches=int(matches.sum()),
    required_matches=2,
    tangent=audit["derivative"],
    finite_differences=differences.tolist(),
    epsilons=epsilon.tolist(),
    tolerance=dict(rtol=2e-3, atol=1e-8),
    preserved_checks=26,
    passing_checks=25,
    scope="Verified numerical blocker at the fitted thirty-day refined-grid objective on its declared "
    "global/default-physics configuration. No grid or depth optimization is accepted. "
    "This does not establish a unique failure mechanism, universal infeasibility or ten-year derivative validity.",
    new_ocean_evaluations=0,
    seconds=time.perf_counter() - started,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(dict(status=report["status"], matches=report["finite_difference_matches"], seconds=report["seconds"]))
