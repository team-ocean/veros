"""Verify terminal schedule selection and retained scientific audit contracts."""

from pathlib import Path
import hashlib
import json
import time
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import pytest
from benchmarks.ad_demos.provenance import collect

root = Path(__file__).resolve().parent
directory = root / "terminal-feature-schedule-regressions"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
names = [
    "test/ad_finite_test.py",
    "test/ad_matrix_test.py",
    "test/ad_triage_test.py",
    "test/ad_feasibility_test.py",
    "test/reference_alignment_verifier_test.py",
]
report = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    provenance=collect(dict(setup="acc", device="cpu"), source_directory=directory / "sources"),
    tests={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in names},
    scope="Terminal-only affine objective adapter against direct AD for initial, forcing and runtime-parameter "
    "controls, held-out windows and RAM/disk checkpoint replay. Native three-step ACC checks cover default, "
    "positive-diffusion and fixed mixing. Retain the complete finite-response, matrix and evidence-verifier "
    "regressions. Check direct-versus-segmented schedule selection and the low-memory fallback products. This is short-system adapter verification, not a full global scientific case.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
started = time.perf_counter()
code = pytest.main([*names, "--backend", "jax", "-q", "--junitxml=" + str(directory / "tests.xml")])
report.update(status="passed" if code == 0 else "failed", returncode=int(code), seconds=time.perf_counter() - started)
output.write_text(json.dumps(report, indent=2) + "\n")
raise SystemExit(code)
