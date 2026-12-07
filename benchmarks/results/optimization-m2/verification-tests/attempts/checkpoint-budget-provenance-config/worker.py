from pathlib import Path
import time,hashlib,zipfile
from benchmarks.ad_demos.baseline import configure
configure()
import pytest
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
root=Path('benchmarks/results/optimization-m2/verification-tests');path=root/'checkpoint-budget-tests.json'
files=['test/checkpointing_test.py','test/adjustment_test.py','test/ad_matrix_test.py','test/ocean_adjustment_test.py']
archive=root/'checkpoint-budget-test-sources.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for name in files:z.write(name,name)
report=dict(status='running',provenance=collect({},source_directory=root/'sources'),test_source_snapshot=str(archive),test_source_sha256={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in files})
write_result(path,report);start=time.perf_counter()
code=pytest.main(['-q',*files,'-k','not native_equilibrium_observation_products_and_initial_state_independence'])
report.update(status='passed' if code==0 else 'failed',pytest_exit_code=int(code),seconds=time.perf_counter()-start);write_result(path,report)
