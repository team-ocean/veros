"""Check native solver configuration coverage before larger-grid repeats."""

from pathlib import Path
import hashlib
import inspect
import time
from benchmarks.ad_demos.baseline import configure

configure("cpu")
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
import importlib.util
spec = importlib.util.spec_from_file_location("pressure_native_tests", "test/linear_solver_test.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)

root = Path(__file__).resolve().parent
directory = root / "pressure-solver-small-native-regressions"
assert not directory.exists()
directory.mkdir()
started = time.perf_counter()
source = inspect.getsource(native.solver_state.__wrapped__)
changes = {
    "settings.nx = 400": "settings.nx = 32", "settings.ny = 200": "settings.ny = 24",
    "boundary_mask[:100, :2]": "boundary_mask[:, :2]",
    "boundary_mask[50:100, 50:100]": "boundary_mask[10:14, 10:14]",
}
for old, new in changes.items():
    assert source.count(old) == 1
    source = source.replace(old, new)
snapshot = directory / "fixture.py"
snapshot.write_text(source)
namespace = dict(vars(native))
exec(compile(source, str(snapshot), "exec"), namespace)
report = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    fixture=dict(path=str(snapshot), sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()),
    test=dict(path=str(Path(native.__file__).resolve()), sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()),
    provenance=collect(dict(setup="forward_gradient_test", device="cpu"), source_directory=directory / "sources"),
    changes=changes, checks=[],
    scope="Existing native pressure/streamfunction, closed/cyclic and nonzero-boundary assertions "
    "on a 32x24 grid with an interior island. This does not complete the resource-stopped 400x200 suite.",
)
output = directory / "result.json"
write_result(output, report)
for problem in ("streamfunction", "pressure"):
    for cyclic in (True, False):
        state = namespace["solver_state"].__wrapped__(cyclic, problem)
        native.test_solver("scipy_jax", state, cyclic, problem)
        report["checks"].append(dict(problem=problem, cyclic=cyclic, passed=True))
        report["seconds"] = time.perf_counter()-started
        write_result(output, report)
report.update(status="passed", seconds=time.perf_counter()-started)
write_result(output, report)
