"""Verify annual native geometry-reference products on a damped numerical fixture."""

from pathlib import Path
import hashlib
import time

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import pytest
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).parent
path = root / "adjusted-geometry-annual-progress-preflight.json"
assert not path.exists()
started = time.perf_counter()
measurement = dict(
    status="running", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    provenance=collect(dict(setup="forward_gradient_test", device="cpu"), source_directory=root / (path.stem + "-sources")),
    nodes=["test/adjusted_geometry_reference_test.py::test_annual_geometry_reference_uses_native_year_and_resolved_products"], tests={}, collected=[], phases=[],
    scope="Native strongly damped partial-cell annual fixture with explicit horizontal/Coriolis timestep factors held at their short-fixture values; coarse/fine seasonal and invariant-periodic statistical errors; twelve matched phases, implicit JVP/VJP, two finite differences, JIT, and independent statistical forward climates. This verifies the declared numerical fixture only; global geometry acceptance remains separate.",
)
for name in ("test/adjusted_geometry_reference_test.py",):
    target = root / (path.stem + "-" + Path(name).name)
    target.write_bytes(Path(name).read_bytes())
    measurement["tests"][name] = dict(path=str(target.resolve()), sha256=hashlib.sha256(target.read_bytes()).hexdigest())


def save():
    measurement["seconds"] = time.perf_counter() - started
    write_result(path, measurement)


from veros.adjustment import ImplicitResponse
original_init = ImplicitResponse.__init__

def measured_init(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    product = self.product
    row = dict(products=0, linear_solves=0)
    measurement.setdefault("engines", []).append(row)
    def measured_product(*args, **kwargs):
        row["products"] += 1
        if row["products"] % 25 == 0:
            row["linear_solves"] = self.linear_solve_count
            row["last_stability"] = self.last_stability
            save()
            print(dict(products=row["products"], state_size=args[0].size, linear_solves=row["linear_solves"]), flush=True)
        return product(*args, **kwargs)
    self.product = measured_product

ImplicitResponse.__init__ = measured_init

class Progress:
    def pytest_collection_finish(self, session):
        measurement["collected"] = [item.nodeid for item in session.items]
        save()

    def pytest_runtest_logreport(self, report):
        measurement["phases"].append(dict(node=report.nodeid, when=report.when, outcome=report.outcome, seconds=report.duration))
        save()


save()
pytest.PytestPluginManager().register(Progress())
code = pytest.main(["-x", "-q", "-s", *measurement["nodes"], "--tb=short"], plugins=[Progress()])
measurement.update(status="passed" if code == 0 else "failed", pytest_exit_code=int(code))
save()
raise SystemExit(code)
