from pathlib import Path
import hashlib,time
from benchmarks.ad_demos.baseline import configure
configure("cpu")
import pytest
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
root=Path(__file__).parent
path=root/'wgrid-energy-corrected-verification.json'
assert not path.exists()
started=time.perf_counter()
provenance=collect(dict(setup="forward_gradient_test",device="cpu"),source_directory=root/(path.stem+"-sources"))
nodes=['test/wgrid_energy_test.py','test/wgrid_transport_test.py']
snapshots={}
for name in ['test/wgrid_energy_test.py','test/wgrid_geometry_test.py','test/wgrid_transport_test.py','test/partial_energy_test.py','test/bathymetry_helpers.py']:
    target=root/(path.stem+"-"+Path(name).name)
    target.write_bytes(Path(name).read_bytes())
    snapshots[name]=dict(path=str(target.resolve()),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
code=pytest.main(["-q",*nodes,"--tb=short",*[]])
write_result(path,dict(status="passed" if code==0 else "failed",pytest_exit_code=int(code),seconds=time.perf_counter()-started,
                       provenance=provenance,tests=snapshots,nodes=nodes,scope='Kernel-only occupied-volume TKE/EKE mixing, source/sink power and clipped surface-flux budgets; energy diagnostic weights and geometry JVP/VJP/finite differences. Includes full-cell transport and constant-energy regressions. Full-cell-limit parity includes strong negative surface forcing. Native surface clipping precedes lateral mixing and does not guarantee nonnegative final TKE under that forcing; the earlier counterexample is retained. Public partial-cell turbulence guards remain active; turbulent advection, grid remapping and setup-level support remain unfinished.',
                       producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
raise SystemExit(code)
