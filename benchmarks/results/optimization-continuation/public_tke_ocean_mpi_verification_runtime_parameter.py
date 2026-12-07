"""Record single-, two- and four-rank public turbulence kernel verification."""
from pathlib import Path
import hashlib,json,time
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import pytest
root=Path(__file__).resolve().parent
directory=root/'public-tke-ocean-mpi-verification-runtime-parameter';assert not directory.exists();directory.mkdir()
output=directory/'result.json'
paths=['test/distributed/integration_kernel.py','veros/settings.py','veros/core/tke.py','veros/core/thermodynamics.py','veros/core/operators.py','veros/core/tke_energy.py','veros/distributed.py','veros/_distributed_jax.py','test/distributed/tke_energy_mpi_test.py','test/distributed/tke_energy_kernel.py','test/tke_energy_test.py']
report=dict(status='running',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),source_sha256={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in paths},scope='Full positive-policy ocean timestep on one and two ranks: compiled/ordinary forward parity, control and runtime-mixing derivatives, checkpoint replay, diagnostics and partition independence. This is a small three-step ACC pressure-solver case with positive initial TKE and active mixing sensitivity, not a global scientific horizon.')
output.write_text(json.dumps(report,indent=2)+'\n');started=time.perf_counter()
code=pytest.main(['test/distributed/tke_energy_mpi_test.py::test_positive_tke_compiled_ocean_and_checkpoint_mpi','-q','--junitxml='+str(directory/'tests.xml')])
report.update(status='passed' if code==0 else 'failed',returncode=int(code),seconds=time.perf_counter()-started)
output.write_text(json.dumps(report,indent=2)+'\n');raise SystemExit(code)
