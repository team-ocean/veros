"""Retain per-node results through a bounded coupled channel experiment."""

from pathlib import Path
import hashlib
import time

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import pytest
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).parent
path = root / "wgrid-wet-energy-verification.json"
assert not path.exists()
started = time.perf_counter()
report = dict(
    status="running", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    provenance=collect(dict(setup="forward_gradient_test", device="cpu"), source_directory=root / (path.stem + "-sources")),
    nodes=["test/wgrid_wet_geometry_test.py"], tests={}, collected=[], phases=[],
    scope="Allocated turbulence fields on closed/cyclic nonuniform basins separated by dry barriers. New-wet energy/history/work inventories, nonlinear-EOS/neutral/skew two-step energy records and checkpoint gradients, discrete forward realization and a separately initialized open-grid cyclic comparison. Setup guards remain active.",
)
for name in ("test/wgrid_wet_geometry_test.py", "test/wgrid_turbulence_helpers.py", "test/bathymetry_helpers.py"):
    target = root / (path.stem + "-" + Path(name).name)
    target.write_bytes(Path(name).read_bytes())
    report["tests"][name] = dict(path=str(target.resolve()), sha256=hashlib.sha256(target.read_bytes()).hexdigest())


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(path, report)


class Progress:
    def pytest_collection_finish(self, session):
        report["collected"] = [item.nodeid for item in session.items]
        save()

    def pytest_runtest_logreport(self, result):
        report["phases"].append(dict(node=result.nodeid, when=result.when, outcome=result.outcome, seconds=result.duration))
        save()


save()
code = pytest.main(["-x", "-q", *report["nodes"], "--tb=short"], plugins=[Progress()])
report.update(status="passed" if code == 0 else "failed", pytest_exit_code=int(code))
save()
raise SystemExit(code)
