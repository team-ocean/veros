"""Independent saved-array verification of the completed native energy slice."""

import ast
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
STARTED = time.perf_counter()
LD = np.longdouble
SPEC_PATH = ROOT / "native-finite-energy-derivatives-v1-saved-verification-specification.json"
SPEC = json.loads(SPEC_PATH.read_text())


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def norm(value):
    value = np.asarray(value, dtype=LD)
    return np.sqrt(np.sum(value * value, dtype=LD))


def solve(matrix, rhs):
    """Small dense pivoted elimination, independently in long double."""
    a, b = np.asarray(matrix, dtype=LD).copy(), np.asarray(rhs, dtype=LD).copy()
    for index in range(len(b)):
        pivot = index + np.argmax(abs(a[index:, index]))
        assert a[pivot, index] != 0
        a[[index, pivot]], b[[index, pivot]] = a[[pivot, index]], b[[pivot, index]]
        for row in range(index + 1, len(b)):
            scale = a[row, index] / a[index, index]
            a[row, index:] -= scale * a[index, index:]
            b[row] -= scale * b[index]
    result = np.zeros_like(b)
    for index in range(len(b) - 1, -1, -1):
        result[index] = (b[index] - np.sum(a[index, index + 1:] * result[index + 1:])) / a[index, index]
    return result


def matrix(kappa, h, distance, dt):
    m = np.eye(len(h), dtype=LD)
    for index in range(len(h) - 1):
        conductance = dt * LD(kappa[index]) / distance[index]
        m[index, index] += conductance / h[index]
        m[index, index + 1] -= conductance / h[index]
        m[index + 1, index] -= conductance / h[index + 1]
        m[index + 1, index + 1] += conductance / h[index + 1]
    return m


report_path = checked(SPEC["parent"])
r = json.loads(report_path.read_text())
assert r["status"] == "failed" and r["stage"] == "finite-exhaustion-0.0"
checked(r["producer"])
checked(r["policy"])
campaign_spec = json.loads(checked(r["specification"]).read_text())
primal_verification = json.loads(checked(campaign_spec["prerequisite"]).read_text())
primal = json.loads(checked(primal_verification["parent"]).read_text())
checked(primal_verification["producer"])
assert primal_verification["status"] == "passed" and primal["status"] == "measured"
critical_sources = ("veros/core/thermodynamics.py", "veros/core/friction.py", "veros/core/tke.py",
                    "veros/core/geometry.py", "veros/core/numerics.py", "veros/core/density/linear_eq.py",
                    "veros/core/operators.py", "veros/core/utilities.py", "veros/veros.py")
for name in critical_sources:
    assert ref(REPO / name)["sha256"] == primal["provenance"]["source_sha256"][name]
settings = r["settings"]
assert settings["eq_of_state_type"] == 1 and not settings["enable_partial_cells"]
assert settings["nx"] == settings["ny"] == 2 and settings["dt_mom"] == settings["dt_tracer"]
constants = {}
source = REPO / "veros/core/density/linear_eq.py"
for node in ast.parse(source.read_text()).body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        constants[node.targets[0].id] = eval(compile(ast.Expression(node.value), str(source), "eval"), {}, constants)
BT, BS, RHO_EOS = (LD(constants[name]) for name in ("betaT", "betaS", "rho0"))
DT, RHO, GRAV = (LD(settings[name]) for name in ("dt_mom", "rho_0", "grav"))


def feature(endpoint):
    tau = int(endpoint["tau"])
    interior = (slice(2, -2), slice(2, -2), slice(None), tau)
    nominal = endpoint["kappaM"][2:-2, 2:-2, :-1] / endpoint["Prandtlnumber"][2:-2, 2:-2, :-1]
    ratios = np.ones_like(nominal)
    np.divide(endpoint["kappaH"][2:-2, 2:-2, :-1], nominal, out=ratios, where=nominal > 0)
    return np.concatenate((endpoint["temp"][interior].ravel(), (endpoint["salt"][interior] - 35).ravel(),
        endpoint["u"][interior].ravel(), endpoint["v"][interior].ravel(),
        (endpoint["tke"][interior] / 1e-6).ravel(), np.mean(ratios, axis=-1).ravel()))


def shear_source(endpoint):
    tau = int(endpoint["tau"])
    nu = endpoint["kappaM"].astype(LD)
    distance = endpoint["dzw"].astype(LD)
    source = np.zeros_like(nu)
    for name, grid in (("u", "U"), ("v", "V")):
        velocity = endpoint[name][..., tau].astype(LD)
        face = np.zeros_like(nu)
        following = nu[2:-1, 1:-2, :-1] if grid == "U" else nu[1:-2, 2:-1, :-1]
        viscosity = (nu[1:-2, 1:-2, :-1] + following) / 2
        mask = endpoint["mask" + grid][1:-2, 1:-2, 1:] & endpoint["mask" + grid][1:-2, 1:-2, :-1]
        face[1:-2, 1:-2, :-1] = viscosity * (np.diff(velocity[1:-2, 1:-2], axis=-1) / distance[:-1])**2 * mask
        if grid == "U":
            face[2:-2] = (endpoint["dxu"][2:-2, None, None].astype(LD) * face[2:-2]
                         + endpoint["dxu"][1:-3, None, None].astype(LD) * face[1:-3]) / (2 * endpoint["dxt"][2:-2, None, None].astype(LD))
        else:
            face[:, 2:-2] = (endpoint["area_v"][:, 2:-2, None].astype(LD) * face[:, 2:-2]
                            + endpoint["area_v"][:, 1:-3, None].astype(LD) * face[:, 1:-3]) / (2 * endpoint["area_t"][:, 2:-2, None].astype(LD))
        source += face
    return source


def audit(initial_item, endpoint_item, label, *, strict):
    with np.load(checked(initial_item), allow_pickle=False) as a, np.load(checked(endpoint_item), allow_pickle=False) as b:
        assert all(np.isfinite(b[name]).all() for name in b.files)
        t0, t1 = int(a["tau"]), int(b["tau"])
        h, distance = a["dzt"].astype(LD), a["dzw"].astype(LD)
        assert float(b["time"] - a["time"]) == float(DT)
        volume = a["area_t"][2:-2, 2:-2, None].astype(LD) * h * a["maskT"][2:-2, 2:-2]
        width = np.broadcast_to(distance, b["maskW"].shape).copy()
        width[..., -1] /= 2
        wvolume = b["area_t"][..., None].astype(LD) * width * b["maskW"]
        old_energy = a["tke"][..., t0].astype(LD)
        new_energy = b["tke"][..., t1].astype(LD)
        transported = b["tke"][..., t0].astype(LD)
        assert np.min(new_energy[2:-2, 2:-2]) >= 0 and np.all(b["tke_surf_corr"] == 0)
        beta = 2 * DT * LD("1e6") / LD(a["dxt"][2])**2
        expected_transport = ((1 + beta) * old_energy[2:-2, 2:-2] + beta * old_energy[2:-2, 2:-2][::-1]) / (1 + 2 * beta)
        np.testing.assert_allclose(transported[2:-2, 2:-2], expected_transport, rtol=1e-12, atol=1e-30)
        source = shear_source(b)
        available = transported + DT * source
        temperature = b["temp"][..., t1].astype(LD)
        salinity = b["salt"][..., t1].astype(LD)
        buoyancy = GRAV * RHO_EOS / RHO * (BT * np.diff(temperature, axis=-1) - BS * np.diff(salinity, axis=-1)) / distance[:-1]
        independent_work = np.zeros_like(new_energy)
        independent_work[..., :-1] = DT * b["kappaH"][..., :-1].astype(LD) * buoyancy
        np.testing.assert_allclose(b["Nsqr"][2:-2, 2:-2, :-1, t1], buoyancy[2:-2, 2:-2], rtol=1e-11, atol=1e-14)
        work = DT * b["kappaH"].astype(LD) * b["Nsqr"][..., t1].astype(LD)
        work[..., -1] = 0
        gamma = LD(settings["c_eps"]) * b["sqrttke"].astype(LD) / b["mxl"].astype(LD)
        bank_residual = (1 + DT * gamma) * new_energy - available + work
        mask = b["maskW"][2:-2, 2:-2]
        bank_scale = np.maximum(np.maximum(abs(available), abs(work)), LD("1e-300"))
        bank_error = float(np.max((abs(bank_residual) / bank_scale)[2:-2, 2:-2][mask]))
        assert bank_error <= 500 * np.finfo(float).eps
        nominal = b["kappaM"].astype(LD) / b["Prandtlnumber"].astype(LD)
        factors = np.ones_like(nominal)
        np.divide(b["kappaH"], nominal, out=factors, where=nominal > 0)
        roots, maximum_equation_error = [], LD(0)
        for x in range(2, 4):
            for y in range(2, 4):
                kappa = b["kappaH"][x, y].astype(LD)
                for name in ("temp", "salt"):
                    before, after = a[name][x, y, :, t0].astype(LD), b[name][x, y, :, t1].astype(LD)
                    maximum_equation_error = max(maximum_equation_error, np.max(abs(matrix(kappa, h, distance, DT) @ after - before)))
                    np.testing.assert_allclose(after, solve(matrix(kappa, h, distance, DT), before), rtol=1e-12, atol=1e-11)
                viscosity = (b["kappaM"][x, y].astype(LD) + b["kappaM"][x + 1, y].astype(LD)) / 2
                np.testing.assert_allclose(b["u"][x, y, :, t1], solve(matrix(viscosity, h, distance, DT), a["u"][x, y, :, t0]), rtol=1e-12, atol=1e-11)
                positive = nominal[x, y, :-1] > 0
                if not positive.any():
                    assert np.all(kappa == 0)
                    roots.append(dict(column=[x - 2, y - 2], factor=1., factor_irrelevant=True, active_interface=None))
                    continue
                got = np.mean(factors[x, y, :-1][positive])
                assert np.max(abs(factors[x, y, :-1][positive] - got)) <= 1e-12
                bank = available[x, y, :-1]
                scale = max(np.max(abs(bank)), LD("1e-300"))

                def evaluate(logfactor, *, derivative=False):
                    factor = LD(np.exp(logfactor))
                    m = matrix(nominal[x, y] * factor, h, distance, DT)
                    oldT, oldS = a["temp"][x, y, :, t0].astype(LD), a["salt"][x, y, :, t0].astype(LD)
                    T, S = solve(m, oldT), solve(m, oldS)
                    ns = GRAV * RHO_EOS / RHO * (BT * np.diff(T) - BS * np.diff(S)) / distance[:-1]
                    cost = DT * nominal[x, y, :-1] * factor * ns
                    if not derivative:
                        return (cost - bank) / scale
                    dT, dS = solve(m, T - oldT), solve(m, S - oldS)
                    dns = GRAV * RHO_EOS / RHO * (BT * np.diff(dT) - BS * np.diff(dS)) / distance[:-1]
                    return (cost + DT * nominal[x, y, :-1] * factor * dns) / scale

                full_margin = evaluate(0.)
                funded = bool(np.all(full_margin[positive] <= 0))
                if funded:
                    expected_factor, logroot = 1., 0.
                else:
                    logroot = brentq(lambda value: float(np.max(evaluate(value)[positive])), -700., 0., xtol=1e-12)
                    expected_factor = float(np.exp(logroot)) * (1 - 1e-10)
                relative_error = abs(float(got) - expected_factor) / max(expected_factor, 1e-300)
                assert relative_error <= 1e-8
                margins = evaluate(logroot)
                active = int(np.argmax(np.where(positive, margins, -np.inf)))
                sorted_margins = np.sort(margins[positive])
                gap = float(sorted_margins[-1] - sorted_margins[-2]) if len(sorted_margins) > 1 else None
                slope = float(evaluate(logroot, derivative=True)[active])
                if strict:
                    assert not funded and 0 < got < 1 and gap is not None
                    assert gap > 1000 * np.finfo(float).eps and slope > 1000 * np.finfo(float).eps
                roots.append(dict(column=[x - 2, y - 2], factor=float(got), factor_irrelevant=False,
                    independently_rooted_factor=expected_factor, relative_root_error=relative_error,
                    active_interface=active, next_interface_gap_normalized=gap,
                    active_constraint_logfactor_derivative=slope, funded=funded))
        dT = temperature[2:-2, 2:-2] - a["temp"][2:-2, 2:-2, :, t0].astype(LD)
        dS = salinity[2:-2, 2:-2] - a["salt"][2:-2, 2:-2, :, t0].astype(LD)
        pe_change = GRAV * RHO_EOS * np.sum((-BT * dT + BS * dS) * volume * a["zt"].astype(LD))
        ke_change, qbe, ke0, ke1 = LD(0), LD(0), LD(0), LD(0)
        for name, grid in (("u", "U"), ("v", "V")):
            before, after = a[name][2:-2, 2:-2, :, t0].astype(LD), b[name][2:-2, 2:-2, :, t1].astype(LD)
            vv = b["area_" + name][2:-2, 2:-2, None].astype(LD) * h * b["mask" + grid][2:-2, 2:-2]
            ke_change += RHO / 2 * np.sum((after - before) * (after + before) * vv)
            qbe += RHO / 2 * np.sum((after - before)**2 * vv)
            ke0 += RHO / 2 * np.sum(before**2 * vv)
            ke1 += RHO / 2 * np.sum(after**2 * vv)
        old_tke = RHO * np.sum((old_energy * wvolume)[2:-2, 2:-2])
        new_tke = RHO * np.sum((new_energy * wvolume)[2:-2, 2:-2])
        shear = RHO * DT * np.sum((source * wvolume)[2:-2, 2:-2])
        flux_work = RHO * np.sum((work * wvolume)[2:-2, 2:-2])
        independent_flux_work = RHO * np.sum((independent_work * wvolume)[2:-2, 2:-2])
        heat = RHO * DT * np.sum((b["tke_diss"].astype(LD) * wvolume)[2:-2, 2:-2])
        pe0 = GRAV * RHO_EOS * np.sum((-BT * (a["temp"][2:-2, 2:-2, :, t0].astype(LD) - LD(constants["theta0"]))
                                    + BS * (a["salt"][2:-2, 2:-2, :, t0].astype(LD) - LD(constants["S0"]))) * volume * a["zt"].astype(LD))
        pe1 = pe0 + pe_change
        recovery_bound = 500 * np.finfo(float).eps * (abs(ke0) + abs(ke1) + abs(pe0) + abs(pe1)
            + abs(old_tke) + abs(new_tke) + abs(shear) + abs(flux_work) + abs(qbe) + abs(heat) + 1)
        balance = ke_change + pe_change + new_tke - old_tke + qbe + heat
        assert heat >= 0 and qbe >= 0
        assert abs(balance) <= recovery_bound and abs(pe_change - flux_work) <= recovery_bound
        assert abs(pe_change - independent_flux_work) <= recovery_bound
        assert abs(ke_change + shear + qbe) <= recovery_bound
        historical = RHO * DT * np.sum((b["K_diss_v"].astype(LD) * wvolume)[2:-2, 2:-2])
        assert abs(historical - shear - 2 * qbe) <= recovery_bound
        transport_error = RHO * np.sum(((transported - old_energy) * wvolume)[2:-2, 2:-2])
        assert abs(transport_error) <= recovery_bound
        for name, change in (("temp", dT), ("salt", dS)):
            inventory0 = np.sum(a[name][2:-2, 2:-2, :, t0].astype(LD) * volume)
            assert abs(np.sum(change * volume)) <= 1e-12 * max(abs(inventory0), 1)
        advection_increment = max(float(np.max(abs(b[name][2:-2, 2:-2, :, t0])) * DT) for name in ("dtemp", "dsalt"))
        assert advection_increment <= 1e-11
        summary = dict(label=label, minimum_specific_TKE=float(np.min(new_energy[2:-2, 2:-2])),
            energy_residual_J=float(balance), recovery_bound_J=float(recovery_bound),
            PE_gain_minus_actual_flux_work_J=float(pe_change - flux_work),
            PE_gain_minus_independently_reconstructed_flux_work_J=float(pe_change - independent_flux_work),
            KE_loss_minus_physical_shear_and_BE_heat_J=float(-ke_change - shear - qbe),
            physical_shear_J=float(shear), BE_heat_J=float(qbe), TKE_heat_J=float(heat),
            relative_W_bank_equation_error=bank_error, maximum_native_tracer_equation_residual=float(maximum_equation_error),
            conservative_transport_error_J=float(transport_error), advection_increment=advection_increment, roots=roots)
        return feature(b), summary


baseline, baseline_summary = audit(r["baseline_input"], r["baseline_endpoint"], "baseline", strict=True)
with np.load(checked(r["baseline_features"]), allow_pickle=False) as a:
    np.testing.assert_allclose(baseline, a["values"], rtol=1e-12, atol=1e-12)
    maximum_projection_reconstruction_error = float(np.max(abs(baseline - a["values"])))
    baseline = a["values"].copy()
columns, product_checks = [], []
for row in r["products"]:
    if row["kind"] != "JVP":
        continue
    with np.load(checked(row["arrays"]), allow_pickle=False) as a:
        assert np.isfinite(a["tangent"]).all() and a["tangent"].shape == (84,)
        np.testing.assert_allclose(a["primal"], baseline, rtol=1e-10, atol=1e-9)
        columns.append((row["index"], a["tangent"].copy()))
        product_checks.append(dict(index=row["index"], maximum_primal_error=float(np.max(abs(a["primal"] - baseline)))))
assert [item[0] for item in columns] == [0, 1, 2]
jacobian = np.stack([item[1] for item in columns], axis=1)
vjp = next(row for row in r["products"] if row["kind"] == "VJP")
with np.load(checked(vjp["arrays"]), allow_pickle=False) as a:
    assert np.array_equal(a["jacobian"], jacobian)
    np.testing.assert_allclose(a["primal"], baseline, rtol=1e-10, atol=1e-9)
    expected_seed = np.cos(np.arange(84) + .5)
    expected_seed /= np.linalg.norm(expected_seed)
    np.testing.assert_array_equal(a["seed"], expected_seed)
    transpose = a["seed"].astype(LD) @ jacobian.astype(LD)
    gradient = a["gradient"].copy()
    np.testing.assert_allclose(gradient, transpose, rtol=1e-5, atol=1e-9)
    transpose_error = float(np.max(abs(gradient.astype(LD) - transpose)))

ordinary, physical = {}, [baseline_summary]
zero_bank = None
for row in r["evaluations"]:
    strict = row["label"].startswith("FD-")
    values, summary = audit(row["initial"], row["endpoint"], row["label"], strict=strict)
    physical.append(summary)
    with np.load(checked(row["arrays"]), allow_pickle=False) as a:
        if strict:
            expected_control = np.zeros(3)
            expected_control[row["index"]] = row["sign"] * row["epsilon"]
            np.testing.assert_array_equal(a["controls"], expected_control)
            np.testing.assert_allclose(values, a["features"], rtol=1e-12, atol=1e-12)
            maximum_projection_reconstruction_error = max(maximum_projection_reconstruction_error,
                                                           float(np.max(abs(values - a["features"]))))
            ordinary[row["index"], row["epsilon"], row["sign"]] = a["features"].copy()
            with np.load(checked(r["initial"]), allow_pickle=False) as original, np.load(checked(row["initial"]), allow_pickle=False) as actual:
                z = expected_control.astype(LD)
                np.testing.assert_allclose(actual["tke"], original["tke"].astype(LD) * np.exp(z[0]), rtol=1e-13, atol=1e-30)
                np.testing.assert_allclose(actual["u"], original["u"].astype(LD) * np.exp(z[1]), rtol=1e-13, atol=1e-15)
                weights = original["dzt"].astype(LD)[None, None, :, None]
                before = original["temp"].astype(LD)
                mean = np.sum(before * weights, axis=2, keepdims=True) / np.sum(original["dzt"].astype(LD))
                expected_T = before + np.expm1(z[2]) * (before - mean) * original["maskT"][..., None]
                np.testing.assert_allclose(actual["temp"], expected_T, rtol=1e-13, atol=1e-14)
        else:
            assert row["energy_multiplier"] == 0 and summary["minimum_specific_TKE"] == 0
            assert np.isfinite(a["features"][:80]).all() and np.isnan(a["features"][-4:]).all()
            np.testing.assert_array_equal(values[:80], a["features"][:80])
            assert np.all(values[-4:] == 1) and all(root["factor_irrelevant"] for root in summary["roots"])
            zero_bank = dict(physical_endpoint_verified=True, original_feature_NaNs=4,
                cause="Four0/0kappaH-to-nominal ratios in the reporting projection; all native fields and physical energy/bank equations pass.",
                reconstructed_irrelevant_factors=[1., 1., 1., 1.], original_failed_report_preserved=True)
assert len(ordinary) == 12 and zero_bank is not None
fd_results = []
bounds = ((0, 16), (16, 32), (32, 48), (48, 64), (64, 80), (80, 84))
for index in range(3):
    for epsilon in (1e-3, 3e-4):
        fd = (ordinary[index, epsilon, 1] - ordinary[index, epsilon, -1]) / (2 * epsilon)
        errors = [float(norm(fd[lo:hi] - jacobian[lo:hi, index])) for lo, hi in bounds]
        norms = [float(norm(jacobian[lo:hi, index])) for lo, hi in bounds]
        passes = [error <= 1e-8 + 2e-3 * scale for error, scale in zip(errors, norms)]
        assert all(passes)
        source_check = next(check for check in r["checks"] if check["name"] == f"finite differences {index} {epsilon}")
        np.testing.assert_allclose(errors, source_check["detail"]["errors"], rtol=1e-12, atol=1e-15)
        fd_results.append(dict(control=index, epsilon=epsilon, errors=errors, norms=norms, groups_passed=passes))
baseline_active = [root["active_interface"] for root in baseline_summary["roots"]]
assert all([root["active_interface"] for root in summary["roots"]] == baseline_active for summary in physical if summary["label"].startswith("FD-"))
failed = [check for check in r["checks"] if not check["passed"]]
assert len(failed) == 1 and failed[0]["name"] == "finite-exhaustion-0.0 finite nonnegative banks"
result = dict(status="verified_completed_slice", producer=ref(__file__), specification=ref(SPEC_PATH), parent=ref(report_path),
    parent_failure_preserved=True, parent_failed_check=failed[0], prerequisite=campaign_spec["prerequisite"],
    physical_native_endpoints_verified=len(physical), physical=physical, JVP=product_checks,
    complete_transpose_error=transpose_error, VJP_gradient=gradient.tolist(), FD=fd_results,
    completed_group_FD_comparisons=36, zero_bank=zero_bank,
    maximum_feature_projection_reconstruction_error=maximum_projection_reconstruction_error,
    minimum_unique_active_gap_normalized=min(root["next_interface_gap_normalized"] for summary in physical
        if summary["label"] != "finite-exhaustion-0.0" for root in summary["roots"]),
    minimum_positive_active_root_slope=min(root["active_constraint_logfactor_derivative"] for summary in physical
        if summary["label"] != "finite-exhaustion-0.0" for root in summary["roots"]),
    missing_work="The prescribed1e-12ordinary corner was not executed. No completed AD/model evaluations need repetition; no derivative is claimed at the zero-energy corner.",
    model_steps=0, AD_calls=0, seconds=time.perf_counter() - STARTED,
    decision="The saved strict limited composition passes independent physical/root/transport and complete product/FD reconstruction. The zero-bank stop is a feature-projection failure, with its physical endpoint verified separately. Preserve that failure and finish only the missing ordinary finite corner before closing this bounded campaign. No global/default TKE adoption follows.")
output = ROOT / "native-finite-energy-derivatives-v1-saved-verification.json"
assert not output.exists()
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: result[key] for key in ("status", "physical_native_endpoints_verified", "completed_group_FD_comparisons", "complete_transpose_error", "minimum_unique_active_gap_normalized", "minimum_positive_active_root_slope", "seconds")}), flush=True)
