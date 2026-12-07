"""Measure the complete defect after a coefficient-only expectation failed."""

from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent
source = root / "tke_interior_damping_branch_audit.py"
program = source.read_text()
changes = {
    'output = root / "tke-interior-damping-branch-audit.json"': 'output = root / "tke-interior-branch-decomposition.json"',
    'status="passed",': 'status="measured",',
    'next_gate="Test a bounded, consistent new-energy damping solve at this saved column before any "': 'next_gate="Resolve both lagged damping and binary energy redistribution at this saved column before any "',
}
for old, new in changes.items():
    assert program.count(old) == 1, old
    program = program.replace(old, new)
assertion = "assert abs(remaining_defect) < 0.01 * abs(actual_defect)"
assert program.count(assertion) == 1
program = program.replace(
    assertion,
    """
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
""",
)
marker = "    native_tangent=float(native_tangent[level]),"
assert program.count(marker) == 1
extra = """
    coefficient_only_99_percent_expectation_met=bool(abs(remaining_defect) < 0.01 * abs(actual_defect)),
    failed_expectation_source=dict(path=ORIGINAL_SOURCE, sha256=ORIGINAL_SHA256),
    exact_defect_contributions={name: float(value[level]) for name, value in pieces.items()},
    exact_defect_reconstruction_error=float(np.max(abs(reconstructed_defect[bottom:-1] - direct_defect[bottom:-1]))),
    binary_energy_allocation=allocation,
""".replace("ORIGINAL_SOURCE", repr(str(source))).replace(
    "ORIGINAL_SHA256", repr(hashlib.sha256(source.read_bytes()).hexdigest())
)
program = program.replace(marker, extra + marker)
generated = root / "tke_interior_branch_decomposition_program.py"
assert not generated.exists()
generated.write_text(program)
exec(compile(program, str(generated), "exec"), dict(__file__=str(generated), __name__="__main__"))
