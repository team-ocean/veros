"""Audit energy geometry, remapping, and coupled replay without enabling settings."""

from pathlib import Path
import ast
import hashlib
import json
import re
import zipfile

root = Path(__file__).parent
output = root / "wgrid-energy-remap-completion.json"
assert not output.exists()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    path = Path(item["path"])
    assert reference(path)["sha256"] == item["sha256"], path
    return path


def load(name, passed=True):
    path = root / name
    item = json.loads(path.read_text())
    checked(item["producer"])
    assert item["status"] == ("passed" if passed else "failed")
    assert item["pytest_exit_code"] == (0 if passed else 1)
    with zipfile.ZipFile(item["provenance"]["source_snapshot"]) as archive:
        sources = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
    assert sources == item["provenance"]["source_sha256"]
    for ref in item["tests"].values():
        checked(ref)
    return item, reference(path)


eke, eke_ref = load("wgrid-eke-diffusivity-verification.json")
pyom, pyom_ref = load("wgrid-eke-diffusivity-pyom-verification.json")
initial, initial_ref = load("wgrid-remapping-corrected-verification.json", False)
volume, volume_ref = load("wgrid-remapping-volume-verification.json")
full, full_ref = load("wgrid-coupled-remapping-corrected-verification.json")
partial, partial_ref = load("wgrid-partial-coupled-corrected-verification.json")
existing, existing_ref = load("wgrid-remapping-existing-verification.json")

for name in ("veros/core/eke.py", "veros/core/geometry.py"):
    assert eke["provenance"]["source_sha256"][name] == pyom["provenance"]["source_sha256"][name]
    assert eke["provenance"]["source_sha256"][name] == reference(Path(name))["sha256"]
core = ("veros/core/eke.py", "veros/core/geometry.py", "veros/remapping.py", "veros/integration.py")
for item in (initial, volume, full, partial, existing):
    for name in core:
        assert item["provenance"]["source_sha256"][name] == reference(Path(name))["sha256"], name
for key in ("versions", "runtime", "devices", "native_extensions"):
    assert initial["provenance"][key] == volume["provenance"][key], key
name = "test/wgrid_remapping_test.py"
old = ast.parse(checked(initial["tests"][name]).read_bytes())
new = ast.parse(checked(volume["tests"][name]).read_bytes())
for tree in (old, new):
    tree.body = [node for node in tree.body if getattr(node, "name", None) != "test_constant_energies_dilute_with_changed_covered_w_volume"]
assert ast.dump(old) == ast.dump(new)
for name, ref in volume["tests"].items():
    assert reference(Path(name))["sha256"] == ref["sha256"]
    if name != "test/wgrid_remapping_test.py":
        assert ref["sha256"] == initial["tests"][name]["sha256"]
for item in (eke, pyom, full, partial, existing):
    for node in item["nodes"]:
        name = node.split("::")[0]
        assert reference(Path(name))["sha256"] == item["tests"][name]["sha256"]
initial_log = root / "wgrid-remapping-corrected-verification-guard.log"
assert re.search("2 failed, 18 passed in", initial_log.read_text())
failed = re.findall(r"^FAILED (\S+)", initial_log.read_text(), re.MULTILINE)
assert len(failed) == len(set(failed)) == 2
assert all("::test_constant_energies_dilute_with_changed_covered_w_volume[" in node for node in failed)
assert volume["nodes"] == ["test/wgrid_remapping_test.py::test_constant_energies_dilute_with_changed_covered_w_volume"]
for filename, count in (("wgrid-eke-diffusivity-verification", 12), ("wgrid-remapping-volume-verification", 2),
                        ("wgrid-coupled-remapping-corrected-verification", 1),
                        ("wgrid-partial-coupled-corrected-verification", 2), ("wgrid-remapping-existing-verification", 9)):
    assert re.search(rf"{count} passed in", (root / (filename + "-guard.log")).read_text())
assert pyom["nodes"] == ["test/pyom_consistency/eke_test.py::test_set_eke_diffusivities"]

settings = ast.parse(Path("veros/settings.py").read_text())
function = next(node for node in settings.body if isinstance(node, ast.FunctionDef) and node.name == "check_setting_conflicts")
unsupported = next(node for node in ast.walk(function) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "unsupported" for target in node.targets))
assert {"enable_tke", "enable_eke", "enable_idemix"} <= set(ast.literal_eval(unsupported.value))
failures = [root / name for name in (
    "wgrid-remapping-verification-guard.json", "wgrid-remapping-corrected-verification-guard.json",
    "wgrid-coupled-remapping-verification-guard.json", "wgrid-partial-coupled-verification-guard.json")]
assert all(json.loads(path.read_text())["status"] == "error" for path in failures)
report = dict(
    status="passed", producer=reference(Path(__file__)), eke_integral=eke_ref, eke_pyom=pyom_ref,
    remapping=dict(initial=initial_ref, selective_volume_rerun=volume_ref, unchanged_passing_tests=18, rerun_tests=2),
    public_full_cell_coupled=full_ref, native_partial_cell_coupled=partial_ref, existing_regressions=existing_ref,
    current_core_sources={name: reference(Path(name)) for name in core},
    verified=dict(eke_geometry_tests=12, native_remap_tests=20, public_full_cell_coupled_replay_tests=1,
                  allocated_partial_cell_coupled_replay_tests=2, existing_fixed_mixing_regressions=9,
                  original_pyom_diffusivity_cases=1),
    convention="TKE/EKE and all their stored tendencies conserve occupied-W inventories. Moving levels can change covered W depth, so the energy remap uses relative-depth inventory stretching. Newly wet columns receive the same conservative domain pooling policy. Lagged K_diss_v conserves nominal-W work, and density, continuity, and active diffusivities rebuild after remapping. EKE stratification clips native dzw weights by occupied/native W fractions.",
    reuse="The two original constant-energy tests did not move an admissible full-cell grid. The corrected test checks geometry status and a nonzero W-volume change. Its selective rerun passes; all other test ASTs, dependencies, and core numerical sources match the eighteen passing checks.",
    retained_failures=[reference(path) for path in failures],
    failure_scope="Fixture failures concerned shallow columns with unchanged covered depth, an inadmissible full-cell level movement, inconsistent cyclic halos, an incorrect checkpoint keyword, and a shadowed fixture helper. No original matrix criterion was relaxed.",
    full_cell_energy_vertical_grid_support=True, complete_partial_cell_turbulence_support=False,
    public_turbulence_guards_removed=False,
    remaining=["Coupled partial-cell verification under declared nonlinear-EOS and neutral/skew turbulence settings",
               "Coupled newly wet and realized-channel energy verification", "Public setup acceptance before removing TKE/EKE guards",
               "Setup-specific geometry references and all five geometry matrix cases"],
    new_ocean_operator_calls=0,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: report[key] for key in ("status", "verified", "complete_partial_cell_turbulence_support", "remaining")}, indent=2))
