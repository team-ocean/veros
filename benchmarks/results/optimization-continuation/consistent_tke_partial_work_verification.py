"""Verify the current partial-cell thermodynamic redistribution integration."""

from pathlib import Path
import hashlib
import json
import sys
import time

root = Path(__file__).resolve().parent
parent = root / "consistent-tke-current-energy/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "passed"
physics = parent.parent / "physics"
for name, digest in prior["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
sys.path.insert(0, str(physics))
sys.path.insert(1, str(Path("test").resolve()))
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import pytest
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

output = root / "consistent-tke-partial-work-verification.json"
assert not output.exists()
started = time.perf_counter()
test = root / "consistent_tke_partial_work_test.py"
report = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(
        dict(setup="forward_gradient_test", device="cpu"), source_directory=root / "consistent-tke-partial-work-sources"
    ),
    tests={str(test): dict(path=str(test), sha256=hashlib.sha256(test.read_bytes()).hexdigest())},
    adopted=False,
    scope="Manufactured nominal W-work replaces the input to native thermodynamic redistribution. "
    "Positive/negative work conservation, occupied-volume drain capacity and geometry JVP/VJP/FD are "
    "tested for cyclic and closed boundaries. This does not validate the upstream advection-energy calculation.",
)
for name in ("test/wgrid_geometry_test.py", "test/wgrid_energy_test.py", "test/bathymetry_helpers.py"):
    target = root / ("consistent-tke-partial-work-" + Path(name).name)
    assert not target.exists()
    target.write_bytes(Path(name).read_bytes())
    report["tests"][name] = dict(path=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest())
write_result(output, report)
code = pytest.main(["-q", str(test), "--tb=short"])
report.update(
    status="passed" if code == 0 else "failed", pytest_exit_code=int(code), seconds=time.perf_counter() - started
)
write_result(output, report)
raise SystemExit(code)
