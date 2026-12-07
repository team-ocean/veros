"""Record single-, two- and four-rank public turbulence kernel verification."""
from pathlib import Path
import hashlib,json,time
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import pytest
root=Path(__file__).resolve().parent
directory=root/'public-tke-mpi-verification-single-wet-cell';assert not directory.exists();directory.mkdir()
output=directory/'result.json'
paths=['veros/core/operators.py','veros/core/tke_energy.py','veros/distributed.py','veros/_distributed_jax.py','test/distributed/tke_energy_mpi_test.py','test/distributed/tke_energy_kernel.py','test/tke_energy_test.py']
report=dict(status='running',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),source_sha256={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in paths},scope='Owned-cell positive diffusion and conservative global work allocation: NumPy/JAX primal partition independence on one, two and four ranks; JAX JIT/JVP/VJP/finite differences. This is kernel MPI coverage, not a complete distributed ocean case.')
output.write_text(json.dumps(report,indent=2)+'\n');started=time.perf_counter()
code=pytest.main(['test/distributed/tke_energy_mpi_test.py','-q','--junitxml='+str(directory/'tests.xml')])
report.update(status='passed' if code==0 else 'failed',returncode=int(code),seconds=time.perf_counter()-started)
output.write_text(json.dumps(report,indent=2)+'\n');raise SystemExit(code)
