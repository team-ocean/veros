from pathlib import Path
import hashlib,time
from benchmarks.ad_demos.baseline import configure
configure("cpu")
import pytest
import faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(60)
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
root=Path(__file__).parent
path=root/'wgrid-tke-pyom-corrected-verification.json'
assert not path.exists()
started=time.perf_counter()
provenance=collect(dict(setup="forward_gradient_test",device="cpu"),source_directory=root/(path.stem+"-sources"))
nodes=['test/pyom_consistency/tke_test.py::test_integrate_tke[env/verification-work/pyom/py_src/pyOM_code.cpython-314-x86_64-linux-gnu.so-eke+no-idemix]']
snapshots={}
for name in ['test/pyom_consistency/advection_test.py','test/pyom_compat_policy_test.py']:
    target=root/(path.stem+"-"+Path(name).name)
    target.write_bytes(Path(name).read_bytes())
    snapshots[name]=dict(path=str(target.resolve()),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
code=pytest.main(["-p","no:pytest_forked","-q",*nodes,"--tb=short",*['--backend=jax', '--pyom2-lib=env/verification-work/pyom/py_src/pyOM_code.cpython-314-x86_64-linux-gnu.so']])
faulthandler.cancel_dump_traceback_later()
write_result(path,dict(status="passed" if code==0 else "failed",pytest_exit_code=int(code),seconds=time.perf_counter()-started,
                       provenance=provenance,tests=snapshots,nodes=nodes,scope='Unmodified original PyOM energy integration comparison on the original 70x60x50 full-cell fixture. No output or reference normalization is applied in this comparison.',
                       producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
raise SystemExit(code)
