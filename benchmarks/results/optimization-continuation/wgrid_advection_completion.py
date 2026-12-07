"""Bind disjoint advection checks and fresh native PyOM comparisons."""

from pathlib import Path
import ast
import hashlib
import json
import re
import zipfile

root = Path(__file__).parent
output = root / "wgrid-advection-completion.json"
assert not output.exists()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(ref):
    path = Path(ref["path"])
    assert reference(path)["sha256"] == ref["sha256"], path
    return path


def read(name, passed=True):
    path = root / name
    result = json.loads(path.read_text())
    checked(result["producer"])
    assert result["status"] == ("passed" if passed else "failed")
    assert result["pytest_exit_code"] == (0 if passed else 1)
    with zipfile.ZipFile(result["provenance"]["source_snapshot"]) as archive:
        sources = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
    assert sources == result["provenance"]["source_sha256"]
    assert all(reference(Path(name))["sha256"] == digest for name, digest in sources.items())
    for ref in result["tests"].values():
        checked(ref)
    return result, reference(path)


initial, initial_ref = read("wgrid-advection-verification.json", passed=False)
rerun, rerun_ref = read("wgrid-advection-budget-verification.json")
for key in ("source_sha256", "versions", "runtime", "devices", "native_extensions"):
    assert initial["provenance"][key] == rerun["provenance"][key], key
changed = "test/wgrid_advection_test.py"
for name, ref in rerun["tests"].items():
    assert reference(Path(name))["sha256"] == ref["sha256"]
    if name != changed:
        assert ref["sha256"] == initial["tests"][name]["sha256"]
old = ast.parse(checked(initial["tests"][changed]).read_bytes())
new = ast.parse(checked(rerun["tests"][changed]).read_bytes())
excluded = {"test_energy_advection_constant_and_inventory", "face_transfer_scale"}
for tree in (old, new):
    tree.body = [node for node in tree.body if getattr(node, "name", None) not in excluded]
assert ast.dump(old) == ast.dump(new)
initial_log = root / "wgrid-advection-verification-guard.log"
rerun_log = root / "wgrid-advection-budget-verification-guard.log"
assert re.search(r"8 failed, 26 passed in", initial_log.read_text())
assert re.search(r"8 passed in", rerun_log.read_text())
failures = re.findall(r"^FAILED (\S+)", initial_log.read_text(), re.MULTILINE)
assert len(failures) == len(set(failures)) == 8
assert all(node.startswith(changed + "::test_energy_advection_constant_and_inventory[") for node in failures)
assert rerun["nodes"] == [changed + "::test_energy_advection_constant_and_inventory"]

fortran = []
for energy in ("tke", "eke"):
    result, ref = read(f"wgrid-advection-{energy}-pyom-verification.json")
    assert result["provenance"]["source_sha256"] == rerun["provenance"]["source_sha256"]
    name = result["nodes"][0].split("::")[0]
    assert name == f"test/pyom_consistency/{energy}_test.py"
    assert reference(Path(name))["sha256"] == result["tests"][name]["sha256"]
    fortran.append(ref)

report = dict(
    status="passed", producer=reference(Path(__file__)), initial=initial_ref, selective_rerun=rerun_ref,
    initial_log=reference(initial_log), selective_log=reference(rerun_log), pyom=fortran,
    verified=dict(unchanged_tests_from_initial_batch=26, corrected_budget_cases=8,
                  total_distinct_native_tests=34, original_full_cell_pyom_cases=2),
    test_reuse="All production sources, numerical runtimes, and other test dependencies agree. Python ASTs of the advection test are identical outside the corrected budget test and its new face-transfer helper. The eight initial failures are exactly the eight selectively rerun cases; both constant and random fields execute in the successful rerun.",
    retained_failure="The initial eight constant-field budget checks normalized roundoff by the near-zero resulting tendency. The corrected checks normalize by physical face transfers. Both reports and logs remain unchanged; no original matrix criterion changes.",
    physical_convention="Native W fluxes are converted from nominal to occupied receiving volumes. Superbee Courant spacings retain native full-cell metrics and scale by donor occupied/nominal W width. The energy CFL diagnostic uses the same spacings and rejects all nonfinite fields in host and compiled paths.",
    complete_partial_cell_turbulence_support=False, public_turbulence_guards_removed=False,
    remaining=["Geometry-aware EKE diffusivity integral", "Energy state, multistep-history and lagged-work remapping",
               "Newly wet energy initialization", "Coupled timestep, diagnostics and checkpoint verification",
               "Setup-specific geometry references and all five geometry cases"],
    new_ocean_operator_calls=0,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: report[key] for key in ("status", "verified", "complete_partial_cell_turbulence_support")}, indent=2))
