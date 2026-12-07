"""Bind the expanded native turbulence preflight to the remapping stage."""

from pathlib import Path
import hashlib
import json
import zipfile

root = Path(__file__).parent
output = root / "wgrid-turbulence-settings-completion.json"
assert not output.exists()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(ref):
    path = Path(ref["path"])
    assert reference(path)["sha256"] == ref["sha256"]
    return path


path = root / "wgrid-turbulence-settings-verification.json"
native = json.loads(path.read_text())
assert native["status"] == "passed" and native["pytest_exit_code"] == 0
checked(native["producer"])
assert native["nodes"] == ["test/wgrid_turbulence_settings_test.py"]
for name, ref in native["tests"].items():
    assert reference(Path(name))["sha256"] == ref["sha256"]
    checked(ref)
with zipfile.ZipFile(native["provenance"]["source_snapshot"]) as archive:
    assert {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()} == native["provenance"]["source_sha256"]
stage_path = root / "wgrid-energy-remap-completion.json"
stage = json.loads(stage_path.read_text())
assert stage["status"] == "passed" and not stage["public_turbulence_guards_removed"]
checked(stage["producer"])
for name, ref in stage["current_core_sources"].items():
    assert reference(Path(name))["sha256"] == ref["sha256"]
    assert native["provenance"]["source_sha256"][name] == ref["sha256"]
log = root / "wgrid-turbulence-settings-verification-guard.log"
assert "2 passed in" in log.read_text()
guard_path = root / "wgrid-energy-remap-guard-verification.json"
guards = json.loads(guard_path.read_text())
assert guards["status"] == "passed" and guards["pytest_exit_code"] == 0
checked(guards["producer"])
assert "46 passed in" in (root / "wgrid-energy-remap-guard-verification-guard.log").read_text()
report = dict(
    status="passed", producer=reference(Path(__file__)), remapping_stage=reference(stage_path),
    native=reference(path), native_log=reference(log), guards=reference(guard_path),
    verified=dict(closed_and_cyclic_coupled_tests=2, guard_and_inventory_regressions=46),
    configuration="Nonlinear EOS5, neutral/skew diffusion, harmonic friction, global_4deg turbulence coefficients and mixing-length choice, native energy advection, dt_mom=150 s and dt_tracer=300 s. Two timesteps on an 8x10x4 nonuniform stepped basin, independent energy-record contents/rates, geometry finite differences and checkpoint pullbacks.",
    scope="Allocated-field native preflight. Basin metrics, forcing and timestep sizes differ from the global setup. Public partial-cell setup and full-horizon geometry acceptance remain unverified.",
    complete_partial_cell_turbulence_support=False, public_turbulence_guards_removed=False,
    remaining=["Coupled newly wet and discrete-channel energy verification", "Public partial-cell turbulence setup acceptance",
               "Declared global geometry, setup-specific references, and all five geometry matrix cases"],
    new_ocean_operator_calls=0,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: report[key] for key in ("status", "verified", "scope", "remaining")}, indent=2))
