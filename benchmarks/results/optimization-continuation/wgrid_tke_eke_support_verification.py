"""Bind coupled and public setup evidence for partial-cell TKE/EKE support."""

from pathlib import Path
import ast
import hashlib
import json
import zipfile

root = Path(__file__).parent
output = root / "wgrid-tke-eke-support-verification.json"
assert not output.exists()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(ref):
    path = Path(ref["path"])
    assert reference(path)["sha256"] == ref["sha256"], path
    return path


def load(name, calls=None):
    path = root / name
    item = json.loads(path.read_text())
    assert item["status"] in ("passed", "measured")
    checked(item["producer"])
    with zipfile.ZipFile(item["provenance"]["source_snapshot"]) as archive:
        source = {name: archive.read(name) for name in archive.namelist()}
    assert {name: hashlib.sha256(raw).hexdigest() for name, raw in source.items()} == item["provenance"]["source_sha256"]
    if calls is not None:
        assert item["pytest_exit_code"] == 0 and len(item["collected"]) == calls
        assert len(set(item["collected"])) == calls
        for node in item["collected"]:
            phases = [r for r in item["phases"] if r["node"] == node]
            assert {r["when"] for r in phases} == {"setup", "call", "teardown"}
            assert len(phases) == 3 and all(r["outcome"] == "passed" for r in phases)
    return item, source, reference(path)


native, native_sources, native_ref = load("wgrid-wet-energy-corrected-verification.json", 2)
public, public_sources, public_ref = load("wgrid-public-turbulence-verification.json", 4)
policy, policy_sources, policy_ref = load("wgrid-turbulence-policy-verification.json", 48)
global_probe, global_sources, global_ref = load("global-partial-turbulence-probe.json")
for item in (public, policy, global_probe):
    for key in ("versions", "runtime", "devices", "native_extensions"):
        assert item["provenance"][key] == native["provenance"][key], key
for name, digest in native["provenance"]["native_extensions"].items():
    assert reference(Path(name))["sha256"] == digest
changed = {name for name, raw in native_sources.items() if name.startswith("veros/") and Path(name).read_bytes() != raw}
assert changed == {"veros/settings.py"}
old_settings = ast.parse(native_sources["veros/settings.py"])
function = next(n for n in old_settings.body if isinstance(n, ast.FunctionDef) and n.name == "check_setting_conflicts")
unsupported = next(n for n in ast.walk(function) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "unsupported" for t in n.targets))
removed = {"enable_tke", "enable_eke"}
assert removed <= set(ast.literal_eval(unsupported.value))
unsupported.value.elts = [n for n in unsupported.value.elts if n.value not in removed]
assert ast.dump(old_settings) == ast.dump(ast.parse(Path("veros/settings.py").read_bytes()))
for sources in (public_sources, policy_sources, global_sources):
    assert all(Path(name).read_bytes() == raw for name, raw in sources.items() if name.startswith("veros/"))


class CompatibilityExpectation(ast.NodeTransformer):
    def visit_Import(self, node):
        if len(node.names) == 1 and node.names[0].name == "pytest":
            return None
        return node

    def visit_With(self, node):
        for item in node.items:
            expr = item.context_expr
            if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
                and isinstance(expr.func.value, ast.Name) and expr.func.value.id == "pytest"
                and expr.func.attr == "raises" and any(k.arg == "match" and isinstance(k.value, ast.Constant)
                                                       and k.value.value == "enable_tke" for k in expr.keywords)):
                return node.body
        return self.generic_visit(node)


reuse = []
for name in ("wgrid-partial-coupled-corrected-verification.json", "wgrid-turbulence-settings-verification.json", "wgrid-wet-energy-corrected-verification.json"):
    item, source, ref = load(name)
    for filename in item["nodes"]:
        filename = filename.split("::")[0]
        old = ast.parse(checked(item["tests"][filename]).read_bytes())
        current = ast.parse(Path(filename).read_bytes())
        assert ast.dump(CompatibilityExpectation().visit(old)) == ast.dump(CompatibilityExpectation().visit(current)), filename
    for filename, test_ref in item["tests"].items():
        if filename not in item["nodes"] and filename != "test/partial_energy_test.py":
            assert reference(Path(filename))["sha256"] == test_ref["sha256"], filename
    reuse.append(ref)
for item in (public, policy):
    for filename, test_ref in item["tests"].items():
        assert reference(Path(filename))["sha256"] == test_ref["sha256"]
assert global_probe["dimensions"] == [90, 40, 15]
assert global_probe["iteration"] == 13 and global_probe["time_seconds"] == 13 * 86400
assert max(global_probe["cfl"].values()) < 1
assert global_probe["physics"]["enable_partial_cells"] and global_probe["physics"]["enable_tke"] and global_probe["physics"]["enable_eke"]
report = dict(
    status="passed", producer=reference(Path(__file__)), native_wet_preflight=native_ref,
    public_setups=public_ref, policy=policy_ref, global_primal_probe=global_ref,
    reused_coupled_derivatives=reuse,
    reuse="All native physical sources and binary extensions match across the guard change. The only production edit removes TKE/EKE from the unsupported tuple. Archived test ASTs match after replacing their former rejection expectation by a positive compatibility call and removing unused pytest imports. Public combined setup matches every initialized variable, setting, and two-step forward field of the allocated preflight, retaining its finite-difference and checkpoint evidence.",
    verified=dict(newly_wet_coupled_cases=2, fresh_public_cases=4, policy_and_inventory_tests=48,
                  global_default_preparation_steps=12, global_default_response_steps=1),
    partial_cell_tke_eke_support=True,
    supported_configuration="Serial JAX with surface pressure and the variable-coefficient scipy_jax solver. TKE-only, EKE-only, and combined configurations, occupied-W source/diffusion/advection, stratification quadrature, energy/history and lagged-work remapping, new-wet pooling and discrete forward realizations have their scoped verification records.",
    removed_guards=sorted(removed),
    remaining_unsupported_physics=["enable_streamfunction", "enable_idemix", "enable_TEM_friction", "enable_biharmonic_friction", "enable_biharmonic_mixing"],
    global_scope="Stock 90x40x15 default geometry physics and neutral policy run 13 native days without numerical failure; measured CFL values are below one. No global geometry derivative, independent reference, optimization or full-horizon acceptance is inferred.",
    missing_global_geometry_interfaces=global_probe["missing_geometry_interfaces"],
    geometry_matrix_cases_cleared=0, complete_geometry_milestone=False,
    remaining=["Setup-specific channel and forcing definitions", "Independent response-specific grid_reference_error provider and common-measure policy",
               "All five complete geometry matrix programs with original derivative, reference and realization gates"],
    retained_harness_error=reference(root / "wgrid-wet-energy-verification-guard.json"),
    new_ocean_operator_calls=0,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: report[key] for key in ("status", "partial_cell_tke_eke_support", "verified", "removed_guards", "remaining")}, indent=2))
