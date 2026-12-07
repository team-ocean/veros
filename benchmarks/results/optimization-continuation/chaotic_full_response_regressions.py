"""Verify analytic, density, shadowing and nonlinear-map response controls."""

from pathlib import Path
import hashlib
import json
import time
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import pytest

root = Path(__file__).resolve().parent
directory = root / "chaotic-full-response-regressions"
assert not directory.exists()
directory.mkdir()
started = time.perf_counter()
names = ["test/ad_feasibility_test.py", "test/chaotic_response_test.py"]
code = pytest.main([*names, "--backend", "jax", "-q", "--junitxml=" + str(directory / "tests.xml")])
report = dict(
    status="passed" if code == 0 else "failed",
    returncode=int(code),
    seconds=time.perf_counter() - started,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    source_sha256={
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
        for name in [*names, "benchmarks/ad_demos/chaotic_response.py", "benchmarks/ad_demos/feasibility.py"]
    },
)
(directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")
raise SystemExit(code)
