from pathlib import Path
import hashlib
import time
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import pytest
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
path = Path(__file__).parent / 'staggered-grid-repro.json'
assert not path.exists()
start = time.perf_counter()
status = pytest.main(['-q', 'test/remapping_test.py::test_positive_widths_with_negative_staggered_spacing_are_rejected', '--tb=short'])
write_result(path, dict(status='passed' if status == 0 else 'failed', pytest_exit_code=int(status),
                       seconds=time.perf_counter()-start, provenance=collect(dict(device='cpu')),
                       probe_source_snapshot=__file__, probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
