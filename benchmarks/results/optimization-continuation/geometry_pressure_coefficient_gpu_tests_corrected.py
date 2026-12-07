"""Run the isolated coefficient/boundary pressure regressions on native CUDA."""

from pathlib import Path
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
parent_path = root / "geometry-inverse-transpose-localization-gpu/result.json"
parent = json.loads(parent_path.read_text())
for name, digest in parent["provenance"]["source_sha256"].items():
    if not name.endswith("/triage.py"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_FLAGS=parent["config"]["xla_flags"],
                  XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.90",
                  JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import pytest
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect

assert not jax.config.jax_disable_jit and jax.default_backend() == "gpu"
directory = root / "geometry-pressure-coefficient-gpu-tests-corrected"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
arguments = ["test/scipy_jax_residual_test.py", "--backend", "jax", "-k", "geometry_coefficients", "-v", "-s"]
report = dict(
    status="running", arguments=arguments, device="gpu", devices=[str(device) for device in jax.devices()],
    jit_disabled=bool(jax.config.jax_disable_jit),
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    test_sources={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in (Path("test/scipy_jax_residual_test.py"), Path("test/conftest.py"))},
    provenance=collect(dict(setup="isolated_pressure", device="gpu", execution_variant="deterministic_serial_compile",
                            xla_flags=os.environ["XLA_FLAGS"]), source_directory=directory / "sources"),
    tests={}, new_ocean_steps=0, completed_case=False,
    scope="The unchanged three four-coordinate coefficient/preconditioner/boundary regressions, explicitly on "
          "CUDA with JIT enabled and the failed native trajectory's deterministic compiler flags. This does not "
          "exercise its actual pressure matrix, RHS, seed or complete timestep and cannot accept that case.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


class Recorder:
    def pytest_runtest_logreport(self, report):
        self.record(report)

    def record(self, row):
        item = report["tests"].setdefault(row.nodeid, {})
        item[row.when] = dict(outcome=row.outcome, seconds=row.duration)
        if row.failed:
            item[row.when]["failure"] = str(row.longrepr)
        save()


save()
try:
    status = int(pytest.main(arguments, plugins=[Recorder()]))
    assert status == 0, status
    assert len(report["tests"]) == 3
    assert all(row["call"]["outcome"] == "passed" for row in report["tests"].values())
    assert jax.default_backend() == "gpu" and not jax.config.jax_disable_jit
    report.update(status="passed", exit_code=status)
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
