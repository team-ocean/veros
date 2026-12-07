from pathlib import Path
import hashlib
import time
from benchmarks.ad_demos.baseline import configure
configure("cpu")
import pytest
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

path = Path(__file__).parent / "forward-gradient-verification.json"
assert not path.exists()
started = time.perf_counter()
provenance = collect(dict(setup="forward_gradient_test", device="cpu"), source_directory=path.parent / "sources")
tests = ["test/optimization_progress_test.py", "test/ad_finite_test.py"]
snapshots = {}
for name in tests:
    target = path.with_name(path.stem + "-" + Path(name).name)
    target.write_bytes(Path(name).read_bytes())
    snapshots[name] = dict(path=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest())
status = pytest.main(["-q", *tests, "--tb=short"])
write_result(path, dict(status="passed" if status == 0 else "failed", pytest_exit_code=int(status),
                        seconds=time.perf_counter() - started, provenance=provenance, tests=snapshots,
                        probe_source_snapshot=__file__, probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
