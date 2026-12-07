from pathlib import Path
import hashlib,json
from benchmarks.ad_demos.baseline import configure
configure("cpu")
import pytest
root=Path(__file__).parent
source=Path("test/wgrid_transport_test.py")
(root/"wgrid-transport-regression-red-test.py").write_bytes(source.read_bytes())
code=pytest.main(["-q","test/wgrid_transport_test.py::test_native_energy_advection_preserves_constant"])
(root/"wgrid-transport-regression-red.json").write_text(json.dumps(dict(pytest_exit_code=int(code),test_sha256=hashlib.sha256(source.read_bytes()).hexdigest())))
raise SystemExit(code)
