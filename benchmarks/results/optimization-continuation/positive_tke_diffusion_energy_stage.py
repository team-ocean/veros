"""Port the verified column and test actual occupied-volume energy budgets."""

from pathlib import Path
import hashlib
import json
import shutil
import sys
import time

root=Path(__file__).resolve().parent
parent=root/"pressure-failure-step-replay/result.json"
prior=json.loads(parent.read_text());assert prior["status"]=="passed"
proof_path=root/"positive-tke-diffusion-native-verification-cpu.json"
proof=json.loads(proof_path.read_text());assert proof["status"]=="passed"
helper=Path(proof["helper"]["path"])
assert hashlib.sha256(helper.read_bytes()).hexdigest()==proof["helper"]["sha256"]
directory=root/"positive-tke-diffusion-stage"
assert not directory.exists()
directory.mkdir()
physics=directory/"physics"
shutil.copytree(parent.parent/"physics",physics,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
for name,digest in prior["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics/name).read_bytes()).hexdigest()==digest,name
(physics/"veros/core/positive_tke_diffusion.py").write_bytes(helper.read_bytes())
path=physics/"veros/core/tke.py"
program=path.read_text()
old="from veros.core.consistent_tke import damped_column"
assert program.count(old)==1
program=program.replace(old,"from veros.core.positive_tke_diffusion import positive_diffusion_column as damped_column")
path.write_text(program)
sys.path.insert(0,str(physics))
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import pytest
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect

started=time.perf_counter()
output=directory/"result.json"
report=dict(status="running",producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    helper_verification=dict(path=str(proof_path),sha256=hashlib.sha256(proof_path.read_bytes()).hexdigest()),
    provenance=collect(dict(setup="forward_gradient_test",device="cpu"),source_directory=directory/"sources"),
    adopted=False,tests={},nodes=["test/wgrid_energy_test.py"],
    scope="Frozen coupled-TKE prototype changing only the implicit column to diffuse positive updated "
    "energy. Existing occupied-volume source/sink budgets, surface correction, geometry derivatives "
    "and full-cell identity tests. This is a forward-model change, not a trajectory acceptance run.")
for name in ("test/wgrid_energy_test.py","test/wgrid_geometry_test.py","test/bathymetry_helpers.py"):
    snapshot=directory/Path(name).name;snapshot.write_bytes(Path(name).read_bytes())
    report["tests"][name]=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
write_result(output,report)
code=pytest.main(["-q",*report["nodes"],"--tb=short"])
report.update(status="passed" if code==0 else "failed",pytest_exit_code=int(code),seconds=time.perf_counter()-started)
write_result(output,report)
raise SystemExit(code)
