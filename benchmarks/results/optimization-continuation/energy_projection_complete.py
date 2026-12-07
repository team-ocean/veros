from pathlib import Path
import hashlib,time
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import pytest
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
path=Path(__file__).parent/'energy-projection-complete.json'
assert not path.exists()
started=time.perf_counter()
provenance=collect(dict(setup='energy_projection_test',device='cpu'),source_directory=path.parent/'sources')
snapshot=path.with_suffix('.test.py');snapshot.write_text(Path('test/energy_projection_test.py').read_text())
neutral_snapshot=path.with_suffix('.neutral-test.py');neutral_snapshot.write_text(Path('test/partial_neutral_test.py').read_text())
status=pytest.main(['-q','test/energy_projection_test.py','test/partial_neutral_test.py::test_neutral_projected_work_matches_the_frozen_tracer_functional','--tb=short'])
write_result(path,dict(status='passed' if status==0 else 'failed',pytest_exit_code=int(status),seconds=time.perf_counter()-started,
                       provenance=provenance,probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       neutral_test_source_snapshot=str(neutral_snapshot),neutral_test_source_sha256=hashlib.sha256(neutral_snapshot.read_bytes()).hexdigest(),test_source_snapshot=str(snapshot),test_source_sha256=hashlib.sha256(Path('test/energy_projection_test.py').read_bytes()).hexdigest()))
