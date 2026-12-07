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
path=root/'wgrid-pyom-runtime-verification.json'
assert not path.exists()
started=time.perf_counter()
provenance=collect(dict(setup="forward_gradient_test",device="cpu"),source_directory=root/(path.stem+"-sources"))
nodes=['test/pyom_consistency/advection_test.py::test_calculate_velocity_on_wgrid','test/pyom_compat_policy_test.py']
snapshots={}
for name in ['test/pyom_consistency/advection_test.py','test/pyom_compat_policy_test.py']:
    target=root/(path.stem+"-"+Path(name).name)
    target.write_bytes(Path(name).read_bytes())
    snapshots[name]=dict(path=str(target.resolve()),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
code=pytest.main(["-p","no:pytest_forked","-q",*nodes,"--tb=short",*['--backend=jax', '--pyom2-lib=env/verification-work/pyom/py_src/pyOM_code.cpython-314-x86_64-linux-gnu.so']])
faulthandler.cancel_dump_traceback_later()
write_result(path,dict(status="passed" if code==0 else "failed",pytest_exit_code=int(code),seconds=time.perf_counter()-started,
                       provenance=provenance,tests=snapshots,nodes=nodes,scope='PyOM comparison with its surface horizontal W-grid velocities explicitly normalized by two to the half-cell energy quadrature; all other fields and scalar flux calculations retain their ordinary comparison.',
                       producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
raise SystemExit(code)
