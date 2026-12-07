from pathlib import Path
import json,time
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import pytest
from benchmarks.ad_demos.provenance import collect
start=time.perf_counter()
status=pytest.main(['test/wet_geometry_test.py::test_adjusted_coordinates_retain_new_wet_topology_and_prognostic_fields','test/ocean_adjustment_test.py','--backend','jax','-v','-s'])
Path('benchmarks/results/optimization-continuation/wet-adjusted-coordinates-tests.json').write_text(json.dumps(dict(status='passed' if status==0 else 'failed',seconds=time.perf_counter()-start,exit_code=int(status),provenance=collect(dict(setup='adjusted_basin'))),indent=2)+'\n')
raise SystemExit(status)
