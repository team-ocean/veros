"""Retain per-node results through a bounded coupled channel experiment."""

from pathlib import Path
import hashlib
import time
import json

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import pytest
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).parent
path = root / "ocean-diagnostic-device-cpu-completion.json"
assert not path.exists()
started = time.perf_counter()
measurement = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    provenance=collect(
        dict(setup="forward_gradient_test", device="cpu"), source_directory=root / (path.stem + "-sources")
    ),
    nodes=["test/adjustment_stability_test.py::test_public_native_response_separates_stability_providers[statistics]"],
    tests={},
    collected=[],
    phases=[],
    scope="Public native equilibrium and periodic statistical references, supplied eigensolver identity/residual gates, JVP/VJP/finite differences and JIT after restoring diagnostic callback device context. Small native CPU fixtures; no global case acceptance.",
)
for name in (
    "test/adjusted_geometry_reference_test.py",
    "test/statistical_reference_test.py",
    "test/adjustment_stability_test.py",
):
    target = root / (path.stem + "-" + Path(name).name)
    target.write_bytes(Path(name).read_bytes())
    measurement["tests"][name] = dict(
        path=str(target.resolve()), sha256=hashlib.sha256(target.read_bytes()).hexdigest()
    )


parent = root / "ocean-diagnostic-device-cpu-current.json"
prior = json.loads(parent.read_text())
guard_path = root / "ocean-diagnostic-device-cpu-current-guard.json"
guard = json.loads(guard_path.read_text())
assert guard["status"] == "resource_stop" and guard["stop_reason"] == "process_memory_limit"
retained = [phase for phase in prior["phases"] if phase["when"] == "call"]
assert len(prior["collected"]) == 16 and len(retained) == 15 and all(phase["outcome"] == "passed" for phase in retained)
for name, digest in prior["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert measurement["provenance"]["source_sha256"][name] == digest, name
measurement["parent"] = dict(path=str(parent.resolve()), sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
measurement["parent_guard"] = dict(
    path=str(guard_path.resolve()), sha256=hashlib.sha256(guard_path.read_bytes()).hexdigest()
)
measurement["retained_passing_nodes"] = [phase["node"] for phase in retained]


def save():
    measurement["seconds"] = time.perf_counter() - started
    write_result(path, measurement)


class Progress:
    def pytest_collection_finish(self, session):
        measurement["collected"] = [item.nodeid for item in session.items]
        save()

    def pytest_runtest_logreport(self, report):
        measurement["phases"].append(
            dict(node=report.nodeid, when=report.when, outcome=report.outcome, seconds=report.duration)
        )
        save()


save()
pytest.PytestPluginManager().register(Progress())
code = pytest.main(["-x", "-q", *measurement["nodes"], "--tb=short"], plugins=[Progress()])
completed = [
    phase["node"] for phase in measurement["phases"] if phase["when"] == "call" and phase["outcome"] == "passed"
]
measurement["all_sixteen_nodes_covered"] = set(measurement["retained_passing_nodes"] + completed) == set(
    prior["collected"]
)
assert code != 0 or measurement["all_sixteen_nodes_covered"]
measurement.update(status="passed" if code == 0 else "failed", pytest_exit_code=int(code))
save()
raise SystemExit(code)
