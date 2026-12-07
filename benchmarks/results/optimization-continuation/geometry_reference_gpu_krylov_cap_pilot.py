"""Retain per-node results through a bounded coupled channel experiment."""

from pathlib import Path
import hashlib
import time

import os
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_COMPILATION_CACHE_DIR=str(Path('.cache/optimization-debug/resume/jax-gpu').resolve()))
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import pytest
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).parent
path = root / "geometry-reference-gpu-krylov-cap-pilot.json"
assert not path.exists()
started = time.perf_counter()
measurement = dict(
    status="running", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    provenance=collect(dict(setup="forward_gradient_test", device="gpu"), source_directory=root / (path.stem + "-sources")),
    nodes=['test/geometry_reference_response_test.py'], tests={}, collected=[], phases=[],
    scope='CUDA native finite geometry fixture: endpoint parity, JVP, checkpoint VJP, finite differences, JIT, control transpose and reconstruction after reference release. No global case or speedup is inferred.',
)
for name in ("test/geometry_reference_response_test.py",):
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


import faulthandler
import jax.scipy.sparse.linalg as sparse
from benchmarks.ad_demos.geometry_response import FiniteGeometryError
from veros.checkpointing import CheckpointedIntegrator
measurement["experimental_policy"] = dict(bicgstab_maximum_iterations=100, original_maximum_iterations=10000, stopping_tolerance_changed=False, true_residual_gate_changed=False, gmres_fallback_changed=False)
measurement["events"] = []
def mark(stage):
    measurement["phase"] = stage
    measurement["events"].append(dict(stage=stage, seconds=time.perf_counter()-started))
    save()
original_bicgstab = sparse.bicgstab
def capped_bicgstab(*args, **kwargs):
    assert kwargs["maxiter"] == 10000
    kwargs["maxiter"] = 100
    return original_bicgstab(*args, **kwargs)
sparse.bicgstab = capped_bicgstab
original_init = FiniteGeometryError.__init__
def measured_init(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    self.progress = mark
FiniteGeometryError.__init__ = measured_init
for name in ("evaluate", "jvp", "vjp"):
    original = getattr(FiniteGeometryError, name)
    def measured(self, *args, _original=original, _name=name, **kwargs):
        mark(_name)
        result = _original(self, *args, **kwargs)
        mark(_name + "_complete")
        return result
    setattr(FiniteGeometryError, name, measured)
faulthandler.dump_traceback_later(60,repeat=True)
save()
pytest.PytestPluginManager().register(Progress())
code = pytest.main(["-x", "-q", *measurement["nodes"], "--tb=short"], plugins=[Progress()])
faulthandler.cancel_dump_traceback_later()
measurement.update(status="passed" if code == 0 else "failed", pytest_exit_code=int(code))
save()
raise SystemExit(code)
