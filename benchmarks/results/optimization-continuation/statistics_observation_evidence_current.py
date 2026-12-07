"""Check that the inventory requires verified ensemble completion and retains failures."""

from pathlib import Path
import hashlib
import json
import time

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import pytest

root = Path(__file__).resolve().parent
directory = root / "statistics-observation-evidence-current"
assert not directory.exists()
directory.mkdir()
started = time.perf_counter()
code = pytest.main(["test/ad_triage_test.py", "--backend", "jax", "-q", "--junitxml=" + str(directory / "tests.xml")])
report = dict(
    status="passed" if code == 0 else "failed",
    returncode=int(code),
    seconds=time.perf_counter() - started,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    source_sha256={
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
        for name in (
            "benchmarks/ad_demos/observation_evidence.py",
            "benchmarks/ad_demos/triage.py",
            "test/ad_triage_test.py",
        )
    },
)
(directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")
raise SystemExit(code)
