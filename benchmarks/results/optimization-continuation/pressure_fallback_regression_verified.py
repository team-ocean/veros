"""Verify fallback selection against unchanged physical and small-RHS gates."""

from pathlib import Path
import hashlib
import time
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import pytest
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect

root = Path(__file__).resolve().parent
output = root / "pressure-fallback-regression-verified.json"
assert not output.exists()
started = time.perf_counter()
test = Path("test/scipy_jax_residual_test.py")
snapshot = root / "pressure-fallback-regression-verified-test.py"
assert not snapshot.exists()
snapshot.write_bytes(test.read_bytes())
report = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    provenance=collect(
        dict(setup="forward_gradient_test", device="cpu"),
        source_directory=root / "pressure-fallback-regression-verified-sources",
    ),
    test=dict(path=str(snapshot), sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()),
    scope="A finite biased BiCGSTAB solution passes its relative check but fails the physical residual "
    "gate. Exact GMRES must be selected; tiny-RHS accuracy and unsuccessful-fallback rejection remain required.",
)
write_result(output, report)
code = pytest.main(["-q", str(test), "--tb=short"])
report.update(
    status="passed" if code == 0 else "failed", pytest_exit_code=int(code), seconds=time.perf_counter() - started
)
write_result(output, report)
raise SystemExit(code)
