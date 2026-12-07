from pathlib import Path
import time,json
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import pytest
from benchmarks.ad_demos.provenance import collect
start=time.perf_counter()
status=pytest.main(['test/partial_neutral_test.py','test/neutral_policy_test.py','--backend','jax','-q','-s'])
Path('benchmarks/results/optimization-continuation/partial-neutral-tests.json').write_text(json.dumps(dict(status='passed' if status==0 else 'failed',exit_code=int(status),seconds=time.perf_counter()-start,provenance=collect(dict(setup='adjusted_basin'))),indent=2)+'\n')
raise SystemExit(status)
