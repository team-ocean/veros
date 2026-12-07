"""Run existing native pressure/streamfunction solver regressions."""

from pathlib import Path
import hashlib
import time
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import pytest
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect

root = Path(__file__).resolve().parent
output = root / "pressure-solver-native-regressions.json"
assert not output.exists()
started = time.perf_counter()
test = Path("test/linear_solver_test.py")
snapshot = root / "pressure-solver-native-regressions-test.py"
assert not snapshot.exists()
snapshot.write_bytes(test.read_bytes())
report = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    provenance=collect(dict(setup="forward_gradient_test", device="cpu"), source_directory=root / "pressure-solver-native-regressions-sources"),
    test=dict(path=str(snapshot), sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()),
    scope="Four existing 400x200 JAX solver cases: pressure/streamfunction, closed/cyclic, "
    "including nonzero boundary values and independent assembled-matrix residual checks.",
)
write_result(output, report)
code = pytest.main(["-q", str(test), "-k", "scipy_jax", "--tb=short"])
report.update(status="passed" if code == 0 else "failed", pytest_exit_code=int(code), seconds=time.perf_counter()-started)
write_result(output, report)
raise SystemExit(code)
