"""Freeze the equivalent force formulation and verify its native GPU helper."""

from pathlib import Path
import hashlib
import json
import shutil
import sys

root = Path(__file__).resolve().parent
proof_path = root / "hydrostatic-gradient-verification-cpu.json"
proof = json.loads(proof_path.read_text())
assert proof["status"] == "passed"
helper = Path(proof["helper"]["path"])
assert hashlib.sha256(helper.read_bytes()).hexdigest() == proof["helper"]["sha256"]
parent = root / "pressure-failure-step-replay/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "passed"
directory = root / "hydrostatic-gradient-stage"
assert not directory.exists()
directory.mkdir()
physics = directory / "physics"
shutil.copytree(parent.parent/"physics", physics, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
for name,digest in prior["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics/name).read_bytes()).hexdigest() == digest,name
native_helper = physics/"veros/core/external/hydrostatic_gradient.py"
native_helper.write_bytes(helper.read_bytes())
path = physics/"veros/core/external/solve_stream.py"
program = path.read_text()
marker = "    # add hydrostatic pressure gradient"
assert program.count(marker) == 1
program = program.replace(marker, """    from veros.core.external.hydrostatic_gradient import hydrostatic_gradient
    gradient_u, gradient_v = hydrostatic_gradient(
        vs.rho[..., vs.tau], vs.dzw, vs.maskU, vs.maskV, vs.cost, vs.dxu, vs.dyu, settings.grav, settings.rho_0,
    )

"""+marker)
old = """        -(vs.p_hydro[3:-1, 2:-2, :] - vs.p_hydro[2:-2, 2:-2, :])
        / (vs.cost[npx.newaxis, 2:-2, npx.newaxis] * vs.dxu[2:-2, npx.newaxis, npx.newaxis])
        * vs.maskU[2:-2, 2:-2, :],"""
assert program.count(old)==1
program = program.replace(old,"        gradient_u,")
old = """        -(vs.p_hydro[2:-2, 3:-1, :] - vs.p_hydro[2:-2, 2:-2, :])
        / vs.dyu[npx.newaxis, 2:-2, npx.newaxis]
        * vs.maskV[2:-2, 2:-2, :],"""
assert program.count(old)==1
program = program.replace(old,"        gradient_v,")
path.write_text(program)
compile(program,str(path),"exec")
manifest = dict(status="frozen", adopted=False,
    producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    primitive_verification=dict(path=str(proof_path),sha256=hashlib.sha256(proof_path.read_bytes()).hexdigest()),
    helper=dict(path=str(native_helper),sha256=hashlib.sha256(native_helper.read_bytes()).hexdigest()),
    changed_existing_sources=["veros/core/external/solve_stream.py"],
    scope="Equivalent hydrostatic force evaluation on wet full-cell faces, integrating horizontal density "
    "differences before differencing large pressure columns. Preserve pressure diagnostics and all physics. "
    "The parent coupled-TKE model is unadopted; full trajectory and partial-cell validation remain open.")
(directory/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
sys.path.insert(0,str(physics))
source = root/"hydrostatic_gradient_verification.py"
program = source.read_text().replace("from hydrostatic_gradient_native import hydrostatic_gradient", "from veros.core.external.hydrostatic_gradient import hydrostatic_gradient")
program = program.replace('"hydrostatic-gradient-verification-"+device','"hydrostatic-gradient-stage-verification-"+device')
program = program.replace('helper = root / "hydrostatic_gradient_native.py"', 'helper = Path('+repr(str(native_helper))+')')
generated = root/"hydrostatic_gradient_stage_verification_program.py"
assert not generated.exists()
generated.write_text(program)
exec(compile(program,str(generated),"exec"),dict(__file__=str(generated),__name__="__main__"))
