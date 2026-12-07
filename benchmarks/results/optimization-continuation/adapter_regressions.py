from pathlib import Path
import time,json
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import pytest
from benchmarks.ad_demos.provenance import collect
start=time.perf_counter()
status=pytest.main(['test/ad_triage_test.py','test/ad_matrix_test.py','test/ad_finite_test.py','test/ad_feasibility_test.py','--backend','jax','-v','-s'])
Path('benchmarks/results/optimization-continuation/adapter-regressions.json').write_text(json.dumps(dict(status='passed' if status==0 else 'failed',exit_code=int(status),seconds=time.perf_counter()-start,provenance=collect(dict(setup='adjusted_basin'))),indent=2)+'\n')
raise SystemExit(status)
