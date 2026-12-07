from pathlib import Path
import hashlib,time
from benchmarks.ad_demos.baseline import configure
configure("cpu")
import pytest
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
root=Path(__file__).parent
path=root/'wgrid-advection-budget-verification.json'
assert not path.exists()
started=time.perf_counter()
provenance=collect(dict(setup="forward_gradient_test",device="cpu"),source_directory=root/(path.stem+"-sources"))
nodes=['test/wgrid_advection_test.py::test_energy_advection_constant_and_inventory']
snapshots={}
for name in ['test/wgrid_advection_test.py','test/wgrid_energy_test.py','test/wgrid_geometry_test.py','test/wgrid_transport_test.py','test/partial_energy_test.py','test/bathymetry_helpers.py']:
    target=root/(path.stem+"-"+Path(name).name)
    target.write_bytes(Path(name).read_bytes())
    snapshots[name]=dict(path=str(target.resolve()),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
code=pytest.main(["-q",*nodes,"--tb=short",*[]])
write_result(path,dict(status="passed" if code==0 else "failed",pytest_exit_code=int(code),seconds=time.perf_counter()-started,
                       provenance=provenance,tests=snapshots,nodes=nodes,scope='Occupied energy advection and native donor-fraction Courant scaling, closed/cyclic nonuniform stepped geometry, full-cell limit, constant fields, inventories, geometry products, CFL diagnostic agreement and nonfinite-CFL rejection. Includes prior occupied energy source and diffusion regressions; public turbulence guards remain active.',
                       producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
raise SystemExit(code)
