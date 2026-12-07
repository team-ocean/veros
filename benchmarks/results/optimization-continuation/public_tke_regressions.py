"""Record the complete public TKE kernel, caller, TDMA and configuration regressions."""
from pathlib import Path
import hashlib,json,time
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import pytest
from benchmarks.ad_demos.provenance import collect
root=Path(__file__).resolve().parent
directory=root/'public-tke-regressions';assert not directory.exists();directory.mkdir()
output=directory/'result.json'
names=['test/tke_energy_test.py','test/tke_energy_policy_test.py','test/wgrid_energy_test.py','test/tdma_ad_test.py','test/pyom_compat_policy_test.py','test/ad_matrix_test.py']
report=dict(status='running',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),provenance=collect(dict(setup='acc',device='cpu'),source_directory=directory/'sources'),tests={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in names})
output.write_text(json.dumps(report,indent=2)+'\n');started=time.perf_counter()
code=pytest.main([*names,'--backend','jax','-q','--junitxml='+str(directory/'tests.xml')])
report.update(status='passed' if code==0 else 'failed',returncode=int(code),seconds=time.perf_counter()-started)
output.write_text(json.dumps(report,indent=2)+'\n');raise SystemExit(code)
