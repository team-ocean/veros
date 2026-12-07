from pathlib import Path
import time,json
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import pytest
from benchmarks.ad_demos.provenance import collect
start=time.perf_counter()
status=pytest.main(['test/bathymetry_test.py','test/integration_test.py','-k','full_cells or resting or mixed_bottom or unsupported or vertical_mixing or failures_zero or hook_trace or traceable_plugin or parameterization_inputs','--backend','jax','-q','-s'])
Path('benchmarks/results/optimization-continuation/volume-remap-integration-tests.json').write_text(json.dumps(dict(status='passed' if status==0 else 'failed',exit_code=int(status),seconds=time.perf_counter()-start,provenance=collect(dict(setup='adjusted_basin'))),indent=2)+'\n')
raise SystemExit(status)
