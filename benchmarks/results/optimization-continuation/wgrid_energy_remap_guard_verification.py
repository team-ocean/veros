from pathlib import Path
import hashlib,time
from benchmarks.ad_demos.baseline import configure
configure("cpu")
import pytest
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
root=Path(__file__).parent
path=root/'wgrid-energy-remap-guard-verification.json'
assert not path.exists()
started=time.perf_counter()
provenance=collect(dict(setup="forward_gradient_test",device="cpu"),source_directory=root/(path.stem+"-sources"))
nodes=['test/partial_energy_test.py::test_partial_energy_keeps_unimplemented_physics_guarded','test/pyom_compat_policy_test.py','test/ad_triage_test.py']
snapshots={}
for name in ['test/partial_energy_test.py','test/pyom_compat_policy_test.py','test/ad_triage_test.py']:
    target=root/(path.stem+"-"+Path(name).name)
    target.write_bytes(Path(name).read_bytes())
    snapshots[name]=dict(path=str(target.resolve()),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
code=pytest.main(["-q",*nodes,"--tb=short",*[]])
write_result(path,dict(status="passed" if code==0 else "failed",pytest_exit_code=int(code),seconds=time.perf_counter()-started,
                       provenance=provenance,tests=snapshots,nodes=nodes,scope='Public partial-cell unsupported-physics guards and PyOM policy guards remain active; optimization inventory and scientific-evidence regressions.',
                       producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
raise SystemExit(code)
