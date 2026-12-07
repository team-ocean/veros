"""Verify optional finite-difference scales with the complete affected test modules."""

from pathlib import Path
import hashlib
import json
import time
from benchmarks.ad_demos.baseline import configure

configure('cpu')
import pytest

root=Path(__file__).resolve().parent
directory=root/'finite-scale-regressions-current'
assert not directory.exists()
directory.mkdir()
output=directory/'result.json'
paths=['benchmarks/ad_demos/common.py','benchmarks/ad_demos/responses.py','test/ad_finite_test.py','test/ad_demo_test.py','test/ad_matrix_test.py']
report=dict(status='running',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
            source_sha256={path:hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths})
output.write_text(json.dumps(report,indent=2)+'\n')
started=time.perf_counter()
code=pytest.main([*paths[2:],'-q','--junitxml='+str(directory/'tests.xml')])
report.update(status='passed' if code==0 else 'failed',returncode=int(code),seconds=time.perf_counter()-started)
output.write_text(json.dumps(report,indent=2)+'\n')
raise SystemExit(code)
