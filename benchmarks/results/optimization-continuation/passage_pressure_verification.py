"""Independently reconstruct the experimental pressure passage and retained gates."""

import ast
import copy
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
output = root / "passage-pressure-verification.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


path = root / "passage-pressure-study-v3-gpu/result.json"
report = json.loads(path.read_text())
guard_path = root / "passage-pressure-study-v3-gpu-guard.json"
guard = json.loads(guard_path.read_text())
assert report["status"] == "measured" and report["stage"] == "complete"
assert "stop_reason" not in guard
spec = json.loads(checked(report["specification"]).read_text())
checked(report["producer"])
for item in spec["prior_evidence"] + [spec[key] for key in ("source", "tests", "producer", "guard", "pressure_candidate", "pressure_installer", "analytical_tests")]:
    checked(item)
with zipfile.ZipFile(report["provenance"]["source_snapshot"]) as archive:
    for name, digest in report["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        assert ref(name)["sha256"] == digest
    original_solver = archive.read("veros/core/external/solve_pressure.py").decode()
    assert "vs.itt == 0" in original_solver and "linear_sol[..., npx.newaxis]" in original_solver


# Bind the process-local override to exactly the declared pressure changes.
installation = report["experimental_pressure"]
for key in ("original", "override", "installer", "helper"):
    checked(installation[key])
assert installation["helper"] == spec["pressure_candidate"]
assert installation["installer"] == spec["pressure_installer"]
original_tree = ast.parse(original_solver)
original_function = next(node for node in original_tree.body if isinstance(node, ast.FunctionDef) and node.name == "prepare_forcing")
actual_tree = ast.parse(checked(installation["override"]).read_text())
actual_function = next(node for node in actual_tree.body if isinstance(node, ast.FunctionDef))
expected_function = copy.deepcopy(original_function)
expected_function.body[2:5] = ast.parse("""
assert settings.enable_partial_cells and not settings.enable_conserve_energy
assert settings.eq_of_state_type == 1 and not settings.enable_streamfunction
vs.p_hydro, pressure_jump_u, pressure_jump_v = face_average_pressure(
    vs.rho[..., vs.tau], vs.dzt * vs.hfacT, vs.dzt * vs.hfacU,
    vs.dzt * vs.hfacV, vs.zw, grav=settings.grav, rho0=settings.rho_0)
""").body
replacements = {
    ast.dump(ast.parse("vs.p_hydro[3:-1, 2:-2, :] - vs.p_hydro[2:-2, 2:-2, :]", mode="eval").body): "pressure_jump_u[2:-2, 2:-2, :]",
    ast.dump(ast.parse("vs.p_hydro[2:-2, 3:-1, :] - vs.p_hydro[2:-2, 2:-2, :]", mode="eval").body): "pressure_jump_v[2:-2, 2:-2, :]",
}
class ReplacePressureJumps(ast.NodeTransformer):
    changes = 0
    def visit_BinOp(self, node):
        key = ast.dump(node)
        if key in replacements:
            self.changes += 1
            return ast.parse(replacements[key], mode="eval").body
        return self.generic_visit(node)
transformer = ReplacePressureJumps()
expected_function = transformer.visit(expected_function)
assert transformer.changes == 2
assert ast.dump(actual_function) == ast.dump(expected_function)
original_v2_path = root / "passage-response-verification.json"
original_v2 = json.loads(original_v2_path.read_text())
original_rest_path = root / "passage-stratified-rest-verification.json"
original_rest = json.loads(original_rest_path.read_text())
assert original_rest["reconstructions"][0]["rest_passes"] is False
assert [row["threshold"] for row in original_v2["refinement_comparisons"]] == [.05, .1, .1]
assert any(not row["passed"] for row in original_v2["checks"] if "spatial" in row["name"] or "coarse to fine" in row["name"])

initial_failure_path = root / "passage-response-study-gpu/result.json"
initial_failure = json.loads(initial_failure_path.read_text())
assert initial_failure["status"] == "failed" and initial_failure["tangent_steps"] == 1
assert initial_failure["ordinary_steps"] == 0
assert "0.018878621983493896" in initial_failure["error"]
test_log = root / "passage-response-startup-tests.log"
assert "4 passed in 12.12s" in test_log.read_text()


def transport(arrays, r, dt):
    tau, previous = int(arrays["tau"]), int(arrays["taum1"])
    face = 6 * r + 1
    velocity = arrays["u"][face, 2:-2, :, tau].astype(np.longdouble)
    area = arrays["dyt"][2:-2, None] * arrays["dzt"] * arrays["hfacU"][face, 2:-2]
    east = np.sum(np.maximum(velocity, 0) * area, dtype=np.longdouble)
    west = np.sum(np.maximum(-velocity, 0) * area, dtype=np.longdouble)
    region = (slice(2, 6 * r + 2), slice(2, -2))
    pressure_difference = (arrays["psi"][region + (tau,)].astype(np.longdouble)
                           - arrays["psi"][region + (previous,)])
    storage = np.sum(arrays["area_t"][region] * arrays["maskT"][region + (-1,)]
                     * pressure_difference / np.longdouble(9.81) / dt, dtype=np.longdouble)
    return np.asarray([east, west, east - west, min(east, west), storage], dtype=float) / 1e6



def independently_integrated_pressure(arrays):
    # Two-point Gauss integration of pressure through a reconstructed linear
    # density cell is exact for its quadratic pressure profile.
    rho = arrays["rho"][..., int(arrays["taum1"])].astype(np.longdouble)
    height = (arrays["dzt"] * arrays["hfacT"]).astype(np.longdouble)
    center = arrays["zw"].astype(np.longdouble) - height / 2
    wet = height > 0
    slope = np.zeros_like(rho)
    for level in range(rho.shape[-1]):
        below = level > 0 and wet[..., level - 1]
        above = level + 1 < rho.shape[-1] and wet[..., level + 1]
        if level > 0:
            d_below = center[..., level] - center[..., level - 1]
            g_below = (rho[..., level] - rho[..., level - 1]) / np.where(below, d_below, 1)
        else:
            d_below = g_below = np.zeros(rho.shape[:2], dtype=np.longdouble)
        if level + 1 < rho.shape[-1]:
            d_above = center[..., level + 1] - center[..., level]
            g_above = (rho[..., level + 1] - rho[..., level]) / np.where(above, d_above, 1)
        else:
            d_above = g_above = np.zeros(rho.shape[:2], dtype=np.longdouble)
        both = below & above
        centered = (d_above * g_below + d_below * g_above) / np.where(both, d_above + d_below, 1)
        slope[..., level] = np.where(both, centered, np.where(below, g_below, np.where(above, g_above, 0))) * wet[..., level]
    result = np.zeros_like(rho)
    above_integral = np.zeros(rho.shape[:2], dtype=np.longdouble)
    for level in range(rho.shape[-1] - 1, -1, -1):
        h = height[..., level]
        values = []
        for fraction in (np.longdouble(.5) - 1 / np.sqrt(np.longdouble(12)), np.longdouble(.5) + 1 / np.sqrt(np.longdouble(12))):
            distance = fraction * h
            values.append(above_integral + rho[..., level] * distance + slope[..., level] * distance * (h - distance) / 2)
        result[..., level] = (values[0] + values[1]) / 2 * wet[..., level]
        above_integral += rho[..., level] * h
    return result * np.longdouble(9.81) / np.longdouble(1024.)

strict_fraction_failures = []
reconstructed = {}
samples = []
for row in report["runs"]:
    r, depth = row["refinement"], row["depth_m"]
    with np.load(checked(row["initial"])) as a:
        expected = np.full((12 * r, 12 * r), 800.)
        expected[6 * r:7 * r] = 0
        expected[6 * r:7 * r, 4 * r:8 * r] = depth
        np.testing.assert_allclose(a["ht"][2:-2, 2:-2], expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(a["xu"][2] - a["dxt"][2], 0, atol=1e-12)
        np.testing.assert_allclose(a["yu"][2] - a["dyt"][2], 0, atol=1e-12)
        fraction = a["hfacT"]
        minimum_fraction = float(np.min(fraction[a["maskT"]]))
        assert minimum_fraction > 0 and np.max(fraction) <= 1
        layer = 50. / r
        layers = int(np.ceil(depth / layer))
        assert depth >= (layers - 1) * layer + .1 * layer
        if minimum_fraction < .1:
            # Keep the strict stored-fraction failure, alongside native depth admission.
            strict_fraction_failures.append(dict(label=row["label"], stored_minimum_fraction=minimum_fraction,
                strict_fraction_ge_point_one=False, exact_depth_bound_m=(layers - 1) * layer + .1 * layer,
                physical_depth_m=depth, native_depth_bound_passes=True))
        if r in (2, 4):
            np.testing.assert_array_equal(fraction, a["maskT"].astype(float))
        area = np.sum(a["dyt"][2:-2, None] * a["dzt"] * a["hfacU"][6 * r + 1, 2:-2])
        np.testing.assert_allclose(area, 40_000 * depth, rtol=1e-14)
        volume = a["area_t"][2:-2, 2:-2, None] * a["dzt"] * fraction[2:-2, 2:-2]
        np.testing.assert_allclose(volume.sum(), 132 * 1e8 * 800 + 4e8 * depth, rtol=1e-14)
        anomaly = np.where(a["xt"][2:-2] < 60_000, -.5, np.where(a["xt"][2:-2] >= 70_000, .5, 0))
        heat_column = (10 + anomaly[:, None]) * expected - .001 * expected**2
        expected_heat = np.sum(heat_column * a["area_t"][2:-2, 2:-2])
        if row["label"] == "uniform-rest":
            expected_heat = 10 * volume.sum()
        if row["label"] == "stratified-zero-mixing-rest":
            expected_heat = np.sum((10 * expected - .001 * expected**2) * a["area_t"][2:-2, 2:-2])
            assert row["settings"]["kappaH_0"] == 0
            assert np.all(a["Nsqr"][..., int(a["tau"])][a["maskW"]] >= 0)
            rest_initial_temperature = a["temp"][..., int(a["tau"])].copy()
        initial = np.asarray([np.sum(a[name][2:-2, 2:-2, :, int(a["tau"])] * volume)
                              for name in ("temp", "salt")])
        np.testing.assert_allclose(initial, [expected_heat, 35 * volume.sum()], rtol=1e-14)
        np.testing.assert_allclose(initial, row["initial_inventory"], rtol=1e-14)
        assert not np.any(a["psi"])
    if "endpoint" not in row:
        continue
    with np.load(checked(row["endpoint"])) as a:
        actual = transport(a, r, row["dt_seconds"])
        reconstructed_pressure = independently_integrated_pressure(a)
        np.testing.assert_allclose(reconstructed_pressure, a["p_hydro"], rtol=1e-10, atol=1e-9)
        pressure_error = float(np.max(abs(reconstructed_pressure - a["p_hydro"])))
        np.testing.assert_allclose(actual, row["flow_sv"], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(actual, row["samples"][-1]["flow_sv"], rtol=1e-10, atol=1e-12)
        tau = int(a["tau"])
        final_inventory = np.asarray([np.sum(a[name][2:-2, 2:-2, :, tau] * volume) for name in ("temp", "salt")])
        drift = (final_inventory - initial) / initial
        assert np.max(abs(drift)) <= 1e-12
        assert abs(actual[2] + actual[4]) <= 1e-5 * max(actual[0], actual[1], abs(actual[4]), 1e-6)
        assert int(a["itt"]) == round(14400 / row["dt_seconds"])
        assert float(a["time"]) == 14400
        if row["label"] in ("uniform-rest", "stratified-zero-mixing-rest"):
            assert max(np.max(abs(a[name])) for name in ("u", "v", "w")) <= 1e-12
        if row["label"] == "stratified-zero-mixing-rest":
            assert not np.any(a["kappaH"])
            assert np.max(abs(a["temp"][..., tau] - rest_initial_temperature)) <= 1e-12
    reconstructed[row["label"]] = actual
    samples.append(dict(label=row["label"], depth_m=depth, refinement=r, entrance_area_m2=float(area),
                        excavation_volume_m3=4e8 * depth, independently_integrated_pressure_maximum_error=pressure_error, flow_sv=actual.tolist(), relative_inventory_drift=drift.tolist()))

adjoint = report.get("adjoint")
if adjoint:
    with np.load(checked(adjoint["endpoint"])) as a, np.load(checked(report["tangent"]["endpoint"])) as b:
        assert a.files == b.files
        assert all(np.array_equal(a[name], b[name]) for name in a.files)
        native_fields = len(a.files)
    with np.load(checked(adjoint["gradient"])) as a:
        floating_fields = [name for name in a.files if np.issubdtype(a[name].dtype, np.floating)]
        assert set(floating_fields) == set(adjoint["finite_gradient_fields"])
        assert all(np.isfinite(a[name]).all() for name in floating_fields)
    tangent = np.asarray(report["tangent"]["derivative_sv_per_m"])
    assert np.isclose(tangent[3], adjoint["derivative_sv_per_m"], rtol=1e-5, atol=1e-9)
    for row in report.get("FD", []):
        eps = row["epsilon_m"]
        difference = (reconstructed[f"FD-{eps}-plus"] - reconstructed[f"FD-{eps}-minus"]) / (2 * eps)
        np.testing.assert_allclose(difference, row["derivative_sv_per_m"], rtol=1e-9, atol=1e-12)
        assert np.array_equal(np.isclose(difference, tangent, rtol=.002, atol=1e-9), row["passed"])

for row in report.get("finite_changes", []):
    actual = reconstructed[f"finite-{row['depth_m']}"][3]
    baseline = reconstructed["coarse-baseline"][3]
    predicted = baseline + tangent[3] * (row["depth_m"] - 175)
    np.testing.assert_allclose([actual, predicted], [row["paired_exchange_sv"], row["predicted_sv"]], rtol=1e-12, atol=1e-12)
    assert (abs(actual - predicted) <= .2 * abs(actual - baseline) + 1e-6) == row["twenty_percent_change_gate"]

if report["stage"] == "complete":
    for row, (left, right) in zip(report["refinement_comparisons"],
              (("coarse-baseline", "coarse-half-dt"), ("refined-2", "refined-4"), ("coarse-baseline", "refined-4"))):
        error = abs((reconstructed[left][[0, 1, 3]] - reconstructed[right][[0, 1, 3]]) / reconstructed[right][[0, 1, 3]])
        np.testing.assert_allclose(error, row["relative_errors"], rtol=1e-9, atol=1e-12)

assert report["reverse_compiler_options"] is None
assert report["completed_matrix_case"] is False and report["optimized"] is False
result = dict(status="passed", producer=ref(__file__), parents=[ref(path), ref(guard_path), ref(initial_failure_path), ref(test_log), ref(original_v2_path), ref(original_rest_path)],
              worker_status=report["status"], worker_stage=report["stage"],
              original_startup_diagnostic_failure_preserved=True, numerical_tolerances_changed=False,
              original_rest_and_refinement_failures_preserved=True, experimental_pressure=installation,
              override_AST_matches_exact_declared_changes=True, physical_adoption=False,
              stratified_rest_endpoint_actual_kappaH_zero=True,
              strict_stored_fraction_failures=strict_fraction_failures, samples=samples, all_native_fields_bitwise=native_fields if adjoint else None,
              finite_full_gradient_fields=len(floating_fields) if adjoint else None,
              checks=report["checks"], FD=report.get("FD"), finite_changes=report.get("finite_changes"),
              refinement_comparisons=report.get("refinement_comparisons"), memory=report["memory"],
              resource_budget=guard["resource_budget"], new_ocean_steps=0, completed_matrix_case=False,
              scope="Independent source-archive and exact process-local pressure AST audit, matched geometry, analytic inventories, saved transport/storage balances, strict native replay, full finite gradients and original derivative/refinement criteria. Stratified rest has nonnegative initial Nsqr and zero actual endpoint kappaH; no assertion of complete per-step coefficient archival is made. Original V2 and newly retained failures remain failed. Experimental linear-EOS energy-disabled scope only; no adopted energetic formulation, optimization, annual exchange or excavation-event redistribution.",
              seconds=time.perf_counter() - started)
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status=result["status"], worker_status=result["worker_status"], verified_runs=len(samples), seconds=result["seconds"])))
