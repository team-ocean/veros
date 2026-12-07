"""Port the prototype to frozen current physics and verify occupied energy budgets."""

from pathlib import Path
import hashlib
import json
import shutil
import sys
import time

root = Path(__file__).resolve().parent
parent = root / "consistent-tke-full-step-gpu/result.json"
proof = json.loads(parent.read_text())
assert proof["status"] == "passed"
helper_proof = json.loads((root / "consistent-tke-native-verification-current.json").read_text())
native_helper = Path(helper_proof["helper"]["path"])
assert hashlib.sha256(native_helper.read_bytes()).hexdigest() == helper_proof["helper"]["sha256"]
directory = root / "consistent-tke-current-energy"
assert not directory.exists()
directory.mkdir()
physics = directory / "physics"
base_sources = {}
for source in Path("veros").rglob("*.py"):
    contents = source.read_bytes()
    target = physics / source
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(contents)
    base_sources[str(source)] = hashlib.sha256(contents).hexdigest()
shutil.copyfile("veros/setups/global_4deg/assets.json", physics / "veros/setups/global_4deg/assets.json")
for source in Path("veros").rglob("*.so"):
    target = physics / source
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())
(physics / "veros/core/consistent_tke.py").write_bytes(native_helper.read_bytes())
tke = physics / "veros/core/tke.py"
text = tke.read_text()
anchor = (
    "    sol = utilities.solve_implicit(a_tri, b_tri, c_tri, d_tri, water_mask, b_edge=b_tri_edge, edge_mask=edge_mask)"
)
assert text.count(anchor) == 1
text = text.replace(
    anchor,
    """
    from veros.core.consistent_tke import damped_column
    old_rate = settings.c_eps * vs.sqrttke / vs.mxl
    buoyancy_rate = settings.c_eps * npx.sqrt(npx.maximum(1e-12, vs.Nsqr[..., vs.tau])) / npx.sqrt(2.0)
    damping_rate = npx.maximum(old_rate, buoyancy_rate)
    old_interior = old_rate[2:-2, 2:-2]
    sol, surface_rhs = damped_column(
        a_tri, b_tri - dt_tke * old_interior, c_tri, d_tri, water_mask, edge_mask,
        b_tri_edge - dt_tke * old_interior, dt_tke * damping_rate[2:-2, 2:-2],
    )
""",
)
anchor = "    vs.tke_diss = settings.c_eps / vs.mxl * vs.sqrttke * vs.tke[:, :, :, vs.taup1]"
assert text.count(anchor) == 1
text = text.replace(anchor, "    vs.tke_diss = damping_rate * npx.maximum(vs.tke[:, :, :, vs.taup1], 0.0)")
anchor = "npx.where(mask, -vs.tke[2:-2, 2:-2, -1, vs.taup1] * interior_width[:, :, -1] / dt_tke, 0.0)"
assert text.count(anchor) == 1
text = text.replace(anchor, "surface_rhs * interior_width[:, :, -1] / dt_tke")
tke.write_text(text)
thermo = physics / "veros/core/thermodynamics.py"
text = thermo.read_text()
start = text.index("        tke_mask = vs.tke[")
last = "        vs.P_diss_adv = update(vs.P_diss_adv, at[2:-2, 2:-2, -1], fxa / fxb)"
end = text.index(last, start) + len(last)
text = text[:start] + """
        from veros.core.consistent_tke import redistribute
        volume = vs.area_t[2:-2, 2:-2, npx.newaxis] * vs.dzw * vs.maskW[2:-2, 2:-2]
        volume = update(volume, at[..., -1], volume[..., -1] * 0.5)
        available = vs.tke[2:-2, 2:-2, :, vs.tau]
        if settings.enable_partial_cells:
            from veros.core.geometry import wgrid_thickness
            nominal = npx.broadcast_to(vs.dzw, vs.maskW.shape)
            nominal = update(nominal, at[..., -1], nominal[..., -1] * 0.5)
            available = available * wgrid_thickness(state)[2:-2, 2:-2] / nominal[2:-2, 2:-2]
        work = redistribute(global_sum(fxa), available, volume, settings.dt_mom)
        vs.P_diss_adv = update(vs.P_diss_adv, at[2:-2, 2:-2], work)
""" + text[end:]
thermo.write_text(text)
sys.path.insert(0, str(physics))

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import pytest
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect

started = time.perf_counter()
output = directory / "result.json"
report = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    current_base_sources=base_sources,
    provenance=collect(dict(setup="forward_gradient_test", device="cpu"), source_directory=directory / "sources"),
    tests={},
    nodes=["test/wgrid_energy_test.py"],
    adopted=False,
    scope="Prototype port onto current frozen physics, including current density arithmetic. Occupied "
    "W-volume energy budgets, surface correction, geometry JVP/VJP/FD and full-cell identity. The actual "
    "thermodynamic redistribution stage and full trajectories remain unverified on this source version.",
)
for name in ("test/wgrid_energy_test.py", "test/wgrid_geometry_test.py", "test/bathymetry_helpers.py"):
    target = directory / Path(name).name
    target.write_bytes(Path(name).read_bytes())
    report["tests"][name] = dict(path=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest())
write_result(output, report)
code = pytest.main(["-q", *report["nodes"], "--tb=short"])
report.update(
    status="passed" if code == 0 else "failed", pytest_exit_code=int(code), seconds=time.perf_counter() - started
)
write_result(output, report)
raise SystemExit(code)
