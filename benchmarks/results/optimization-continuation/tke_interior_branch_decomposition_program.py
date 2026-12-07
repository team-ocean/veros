"""Reconstruct the interior damping-branch defect from saved time histories."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

root = Path(__file__).resolve().parent
output = root / "tke-interior-branch-decomposition.json"
assert not output.exists()
started = time.perf_counter()
parent = root / "tke-surface-constraint-column-growth/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "measured" and prior["trigger_day"] == 852
annual_path = Path(prior["parent"]["path"])
assert hashlib.sha256(annual_path.read_bytes()).hexdigest() == prior["parent"]["sha256"]
annual = json.loads(annual_path.read_text())
settings = annual["response_settings"]
assert not settings["enable_tke_hor_diffusion"] and not settings["enable_idemix"]
assert settings["enable_eke"] and not settings["enable_store_cabbeling_heat"]
references = []


def load(label):
    item = next(row for row in prior["snapshots"] if row["day"] == 851 and row["case"] == label)
    path = Path(item["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
    references.append(item)
    with np.load(path) as archive:
        return {name: archive[name] for name in archive.files}


data = {label: load(label) for label in ("base", "plus", "minus")}
i, j, level = 74, 14, 11
dt = settings["dt_mom"]
dt_tracer = settings["dt_tracer"]
eps = settings["AB_eps"]
width = data["base"]["dzw"].copy()
width[-1] *= 0.5
bottom = int(data["base"]["kbot"][i, j]) - 1
names = (
    ("K_diss_v", 1),
    ("P_diss_v", -1),
    ("P_diss_adv", -1),
    ("P_diss_nonlin", -1),
    ("eke_diss_tke", 1),
    ("eke_diss_iw", 1),
    ("K_diss_bot", 1),
)
results = {}


def matrix(viscosity, rate):
    nz = len(width)
    delta = dt / data["base"]["dzt"][1:] * settings["alpha_tke"] * 0.5 * (viscosity[:-1] + viscosity[1:])
    result = np.eye(nz)
    for k in range(bottom, nz):
        result[k, k] += dt * rate[k]
        if k > bottom:
            result[k, k] += delta[k - 1] / width[k]
            result[k, k - 1] = -delta[k - 1] / width[k]
        if k < nz - 1:
            result[k, k] += delta[k] / width[k]
            result[k, k + 1] = -delta[k] / width[k]
    return result


for label, state in data.items():
    current, old, older = (int(state[name]) for name in ("tau", "taum1", "taup1"))
    rate = settings["c_eps"] * state["sqrttke"][i, j] / state["mxl"][i, j]
    operator = matrix(state["kappaM"][i, j], rate)
    forcing = sum(sign * state[name][i, j] for name, sign in names)
    rhs = state["tke"][i, j, :, old] + dt * forcing
    rhs[-1] += dt * (state["forc_tke_surface"][i, j] + state["tke_surf_corr"][i, j]) / width[-1]
    rhs[:bottom] = 0
    raw = np.linalg.solve(operator, rhs)
    advection = dt_tracer * ((1.5 + eps) * state["dtke"][i, j, :, old] - (0.5 + eps) * state["dtke"][i, j, :, older])
    predicted = raw + advection
    np.testing.assert_allclose(predicted[bottom:-1], state["tke"][i, j, bottom:-1, current], rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(rate * raw, state["tke_diss"][i, j], rtol=1e-11, atol=1e-20)
    results[label] = dict(
        operator=operator,
        rhs=rhs,
        raw=raw,
        advection=advection,
        rate=rate,
        new=predicted,
        old_energy=float(state["tke"][i, j, level, old]),
        max_reconstruction_error=float(np.max(abs(predicted[bottom:-1] - state["tke"][i, j, bottom:-1, current]))),
    )

base = data["base"]
current, old, older = (int(base[name]) for name in ("tau", "taum1", "taup1"))
sqrt, length = base["sqrttke"][i, j], base["mxl"][i, j]
dsqrt, dlength = base["tangent_sqrttke"][i, j], base["tangent_mxl"][i, j]
drate = settings["c_eps"] * (dsqrt / length - sqrt * dlength / length**2)
doperator = matrix(base["tangent_kappaM"][i, j], drate) - np.eye(len(width))
dforcing = sum(sign * base["tangent_" + name][i, j] for name, sign in names)
drhs = base["tangent_tke"][i, j, :, old] + dt * dforcing
drhs[-1] += dt * (base["tangent_forc_tke_surface"][i, j] + base["tangent_tke_surf_corr"][i, j]) / width[-1]
drhs[:bottom] = 0
draw = np.linalg.solve(results["base"]["operator"], drhs - doperator @ results["base"]["raw"])
dadvection = dt_tracer * (
    (1.5 + eps) * base["tangent_dtke"][i, j, :, old] - (0.5 + eps) * base["tangent_dtke"][i, j, :, older]
)
predicted_tangent = draw + dadvection
native_tangent = base["tangent_tke"][i, j, :, current]
np.testing.assert_allclose(predicted_tangent[bottom:-1], native_tangent[bottom:-1], rtol=1e-11, atol=1e-14)
assert results["base"]["old_energy"] < 0 and results["plus"]["old_energy"] < 0 < results["minus"]["old_energy"]
assert results["base"]["rate"][level] == 0
minus = data["minus"]
buoyancy_rate = settings["c_eps"] * np.sqrt(max(1e-12, minus["Nsqr"][i, j, level, old])) / np.sqrt(2)
np.testing.assert_allclose(results["minus"]["rate"][level], buoyancy_rate, rtol=1e-13)

# Isolate the branch contribution with every other minus-side coefficient and
# source fixed. No altered ocean trajectory is evaluated or adopted.
counterfactual = results["minus"]["operator"].copy()
counterfactual[level, level] -= dt * results["minus"]["rate"][level]
minus_without_branch = np.linalg.solve(counterfactual, results["minus"]["rhs"]) + results["minus"]["advection"]
epsilon = prior["epsilon"]
actual_secant = (results["plus"]["new"][level] - results["minus"]["new"][level]) / (2 * epsilon)
branch_removed_secant = (results["plus"]["new"][level] - minus_without_branch[level]) / (2 * epsilon)
actual_defect = actual_secant - native_tangent[level]
remaining_defect = branch_removed_secant - native_tangent[level]

operator = results["base"]["operator"]
coefficient_defect = -(
    (results["plus"]["operator"] - operator) @ results["plus"]["raw"]
    - (results["minus"]["operator"] - operator) @ results["minus"]["raw"]
) / (2 * epsilon) + doperator @ results["base"]["raw"]
pieces = {"coefficients": np.linalg.solve(operator, coefficient_defect)}
pieces["advection"] = (results["plus"]["advection"] - results["minus"]["advection"]) / (2 * epsilon) - dadvection
incoming = (data["plus"]["tke"][i, j, :, old] - data["minus"]["tke"][i, j, :, old]) / (2 * epsilon) - base["tangent_tke"][i, j, :, old]
incoming[:bottom] = 0
pieces["incoming_tke"] = np.linalg.solve(operator, incoming)
for name, sign in names:
    rhs_piece = dt * sign * ((data["plus"][name][i, j] - data["minus"][name][i, j]) / (2 * epsilon) - base["tangent_" + name][i, j])
    rhs_piece[:bottom] = 0
    pieces[name] = np.linalg.solve(operator, rhs_piece)
surface = np.zeros(len(width))
for name in ("forc_tke_surface", "tke_surf_corr"):
    surface[-1] += dt / width[-1] * ((data["plus"][name][i, j] - data["minus"][name][i, j]) / (2 * epsilon) - base["tangent_" + name][i, j])
pieces["surface_flux_and_correction"] = np.linalg.solve(operator, surface)
reconstructed_defect = sum(pieces.values())
direct_defect = (results["plus"]["new"] - results["minus"]["new"]) / (2 * epsilon) - native_tangent
np.testing.assert_allclose(reconstructed_defect[bottom:-1], direct_defect[bottom:-1], rtol=1e-9, atol=1e-13)
allocation = {}
for label, state in data.items():
    old_index = int(state["taum1"])
    active = state["tke"][2:-2, 2:-2, :-1, old_index] > 0
    value = float(state["P_diss_adv"][2, 2, -1])
    np.testing.assert_array_equal(state["P_diss_adv"][2:-2, 2:-2, :-1], value * active)
    if label == "base":
        derivative_value = state["tangent_P_diss_adv"][2, 2, -1]
        np.testing.assert_array_equal(state["tangent_P_diss_adv"][2:-2, 2:-2, :-1], derivative_value * active)
    volume = state["area_t"][2:-2, 2:-2, None] * state["dzw"] * state["maskW"][2:-2, 2:-2]
    denominator = np.sum(volume[..., :-1] * active) + 0.5 * np.sum(volume[..., -1])
    allocation[label] = dict(local_eligible=bool(active[i-2, j-2, level]), local_dissipation=float(state["P_diss_adv"][i, j, level]),
                             allocation_rate=value, eligible_volume=float(denominator),
                             reconstructed_total_power=float(value * denominator))
assert not allocation["base"]["local_eligible"] and not allocation["plus"]["local_eligible"] and allocation["minus"]["local_eligible"]
assert allocation["minus"]["local_dissipation"] != 0

report = dict(
    status="measured",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    snapshots=references,
    interior_index=[72, 12, level],
    source_day=850,
    output_day=851,
    new_ocean_evaluations=0,
    primal_max_reconstruction_error={label: result["max_reconstruction_error"] for label, result in results.items()},
    tangent_max_reconstruction_error=float(np.max(abs(predicted_tangent[bottom:-1] - native_tangent[bottom:-1]))),
    old_energy={label: result["old_energy"] for label, result in results.items()},
    damping_rate={label: float(result["rate"][level]) for label, result in results.items()},

    coefficient_only_99_percent_expectation_met=bool(abs(remaining_defect) < 0.01 * abs(actual_defect)),
    failed_expectation_source=dict(path='/home/dion/codes/veros/benchmarks/results/optimization-continuation/tke_interior_damping_branch_audit.py', sha256='ad9fd6a6baedb63c5ae1417573da0a941e4421d6e6fa8f0c951edd6f5e699799'),
    exact_defect_contributions={name: float(value[level]) for name, value in pieces.items()},
    exact_defect_reconstruction_error=float(np.max(abs(reconstructed_defect[bottom:-1] - direct_defect[bottom:-1]))),
    binary_energy_allocation=allocation,
    native_tangent=float(native_tangent[level]),
    actual_secant=float(actual_secant),
    branch_removed_secant=float(branch_removed_secant),
    actual_defect=float(actual_defect),
    branch_removed_defect=float(remaining_defect),
    defect_reduction_fraction=float(1 - abs(remaining_defect / actual_defect)),
    base_floor_transition_energy=float(0.5 * max(1e-12, base["Nsqr"][i, j, level, old]) * settings["mxl_min"] ** 2),
    scope="Independent full-column primal/tangent/source/advection reconstruction from day-851 time "
    "histories. The coefficient intervention isolates the lagged buoyancy-damping branch in this paired "
    "defect; it establishes neither a model remedy nor a unique ten-year explanation.",
    next_gate="Resolve both lagged damping and binary energy redistribution at this saved column before any "
    "new model trajectory. Preserve energy diagnostics and differentiate the actual implicit equation.",
    seconds=time.perf_counter() - started,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: value for key, value in report.items() if key not in ("producer", "parent", "snapshots")}))
