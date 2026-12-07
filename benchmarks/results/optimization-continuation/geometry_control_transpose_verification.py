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
path = root / "geometry-control-transpose-verification.json"
assert not path.exists()
started = time.perf_counter()
measurement = dict(
    status="running", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    provenance=collect(dict(setup="forward_gradient_test", device="cpu"), source_directory=root / (path.stem + "-sources")),
    nodes=["test/control_objective_test.py", "test/tracing_thread_context_test.py", "test/geometry_reference_scope_test.py", "test/geometry_reference_response_test.py"], tests={}, collected=[], phases=[],
    scope="Independent saved-face reference alignment validation, rejection of tampered or incomplete evidence, closure stop before fitting invalid targets, and existing evidence-inventory regressions.",
)
for name in ("test/control_objective_test.py", "test/geometry_reference_response_test.py", "test/geometry_reference_initial_test.py", "test/bathymetry_helpers.py", "test/tracing_thread_context_test.py", "test/geometry_reference_scope_test.py"):
    target = root / (path.stem + "-" + Path(name).name)
    target.write_bytes(Path(name).read_bytes())
    measurement["tests"][name] = dict(path=str(target.resolve()), sha256=hashlib.sha256(target.read_bytes()).hexdigest())


def save():
    measurement["seconds"] = time.perf_counter() - started
    write_result(path, measurement)


class Progress:
    def pytest_collection_finish(self, session):
        measurement["collected"] = [item.nodeid for item in session.items]
        save()

    def pytest_runtest_logreport(self, report):
        measurement["phases"].append(dict(node=report.nodeid, when=report.when, outcome=report.outcome, seconds=report.duration))
        save()


save()
pytest.PytestPluginManager().register(Progress())
code = pytest.main(["-x", "-q", *measurement["nodes"], "--tb=short"], plugins=[Progress()])
measurement.update(status="passed" if code == 0 else "failed", pytest_exit_code=int(code))
save()
raise SystemExit(code)
