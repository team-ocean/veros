"""Classify surface-work signs using both the archived kernel and independent EOS evaluation."""

import json
from pathlib import Path
import time

import numpy as np
from numpy.polynomial.legendre import leggauss

from global_adjustment_boundary_work_v3 import coefficients, document, phase_zero_fields, specific_volume, tracers
from passage_prescribed_density_runtime_v1 import checked, ref


ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-boundary-coverage-v3"


def write(path, data):
    with path.open("x") as output:
        json.dump(data, output, indent=2)
        output.write("\n")


def independent_surface(spec, phase, final, native, eos, rho, grav):
    owned = np.s_[2:-2, 2:-2]
    area = phase["area_t"][owned]
    wet = phase["maskT"][owned][..., -1]
    donor = wet & ~native["geometry_reference_wet"][owned]
    x = native["geometry_forcing_x"][owned][donor] - 2
    y = native["geometry_forcing_y"][owned][donor] - 2
    assert np.all((0 <= x) & (x < wet.shape[0]) & (0 <= y) & (y < wet.shape[1]))
    assert np.all(native["geometry_reference_wet"][owned][x, y])
    baseline = phase_zero_fields(spec["forcing"], spec["atmospheric"], area)
    for name, raw in zip(("qnet", "qnec", "sst_clim", "sss_clim"), baseline, strict=True):
        raw[donor] = raw[x, y]
        np.testing.assert_allclose(raw[wet], native[name][owned][..., 0][wet], rtol=2e-13, atol=1e-12)
    qnet, qnec, sst, sss = baseline
    old_temp = phase["constructed_temp"][owned][..., -1, 0]
    old_salt = phase["constructed_salt"][owned][..., -1, 0]
    cp = 3991.86795711963
    temp_flux = (qnet + qnec * (sst - old_temp)) / (cp * rho)
    salt_flux = (sss - old_salt) * native["dzt"][-1] / (30 * 86400)
    no_ice = ~((old_temp < -1.8) & (temp_flux < 0))
    temp_flux = np.where(wet & no_ice, temp_flux, 0)
    salt_flux = np.where(wet & no_ice, salt_flux, 0)
    eligible = wet & (old_temp >= -1.8)
    weights = area * eligible
    control_maxima = {}
    for kind, flux, conversion in (("heat", temp_flux, 1 / (cp * rho)), ("salt", salt_flux, 1)):
        control = (native[f"research_{kind}_mean"] + native[f"research_{kind}_seasonal"])[owned] * wet
        control_maxima[kind] = float(np.max(np.abs(control)))
        flux += np.where(eligible, control - np.sum(control * weights) / weights.sum(), 0) * conversion
    np.testing.assert_allclose(temp_flux, native["forc_temp_surface"][owned], rtol=2e-13, atol=1e-16)
    np.testing.assert_allclose(salt_flux, native["forc_salt_surface"][owned], rtol=2e-13, atol=1e-16)

    u = 0.5 * (native["surface_taux"][owned] + native["surface_taux"][1:-3, 2:-2])
    v = 0.5 * (native["surface_tauy"][owned] + native["surface_tauy"][2:-2, 1:-3])
    wind = rho * (np.hypot(u, v) / rho) ** 1.5
    np.testing.assert_allclose(wind[wet], rho * native["forc_tke_surface"][owned][wet], rtol=2e-13)

    pressure = abs(phase["zt"][-1])
    temp = final["temp"][..., -1, 0][wet, None]
    salt = final["salt"][..., -1, 0][wet, None]
    assert np.all(temp > -12) and np.all(salt > 0.1)

    def enthalpy_derivatives(order):
        nodes, weights = leggauss(order)
        p = pressure * (nodes + 1) / 2
        step = 1e-24
        values = (specific_volume(salt, temp + 1j * step, p, eos), specific_volume(salt + 1j * step, temp, p, eos))
        return 1e4 * pressure / 2 * np.asarray([value.imag @ weights / step for value in values])

    derivatives = enthalpy_derivatives(12)
    np.testing.assert_allclose(derivatives, enthalpy_derivatives(24), rtol=2e-13, atol=1e-16)
    heat, salt_work = np.zeros_like(area), np.zeros_like(area)
    heat[wet], salt_work[wet] = rho * derivatives * np.asarray([temp_flux[wet], salt_flux[wet]])
    archived = rho * (phase["dzw"][-1] / 2) * native["P_diss_v"][owned][..., -1]
    native_heat = -grav * native["int_drhodT_surface"][owned] * native["forc_temp_surface"][owned]
    native_salt = -grav * native["int_drhodS_surface"][owned] * native["forc_salt_surface"][owned]
    relative = spec["relative_tolerance"]
    absolute = spec["absolute_tolerance_w_m2"]
    np.testing.assert_allclose((native_heat + native_salt)[wet], archived[wet], rtol=2e-13, atol=1e-16)
    heat_tol = absolute + relative * np.abs(native_heat)
    salt_tol = absolute + relative * np.abs(native_salt)
    disagreement = {}
    for label, estimate, reference, tolerance in (
        ("heat", heat, native_heat, heat_tol),
        ("salt", salt_work, native_salt, salt_tol),
        ("signed_sum", heat + salt_work, archived, absolute + relative * np.abs(archived)),
    ):
        error = np.abs(estimate - reference)
        disagreement[label] = dict(
            prior_tolerance_misses=int(np.count_nonzero(wet & (error > tolerance))),
            maximum_absolute_difference_w_m2=float(np.max(error[wet])),
        )
    assert disagreement["heat"]["prior_tolerance_misses"] > 0
    padding = heat_tol + salt_tol + 1e-16
    gap_low = np.minimum(heat + salt_work, archived) - wind - padding
    gap_high = np.maximum(heat + salt_work, archived) - wind + padding
    both_debit = (np.minimum(heat, native_heat) > heat_tol) & (np.minimum(salt_work, native_salt) > salt_tol)
    return wet, donor, heat, salt_work, wind, gap_low, gap_high, both_debit, archived, control_maxima, disagreement


def worker(spec, output):
    started = time.monotonic()
    prep = document(spec["preparation"])
    proof = document(spec["deficit_support"])
    prior = document(spec["two_column_verification"])
    layout = document(spec["packed_layout"])["fields"]
    settings = prep["model_settings"]
    rho = settings["rho_0"]
    phase = np.load(checked(spec["phase_arrays"]), allow_pickle=False)
    shape = tuple(settings[key] for key in ("nx", "ny", "nz"))
    final = tracers(phase["packed_replay"], layout, shape)
    payload = checked(spec["native_forcing_payload"])
    with np.load(payload, allow_pickle=False) as archive:
        native = dict(archive)
    eos = coefficients(spec["archived_source"], prep["provenance"]["source_sha256"])
    wet, donor, heat, salt, wind, gap_low, gap_high, both_debit, work, controls, disagreement = independent_surface(
        spec, phase, final, native, eos, rho, settings["grav"]
    )
    assert int(wet.sum()) == proof["wet_columns"]
    area = phase["area_t"][2:-2, 2:-2]
    empty = wet & np.all(phase["constructed_tke"][2:-2, 2:-2, :, 0] <= 0, axis=-1)
    certified = np.zeros_like(wet)
    x, y = np.asarray(proof["certified_owned_horizontal_indices"]).T
    certified[x, y] = True
    assert np.all(~certified | wet) and int(certified.sum()) == proof["certified_negative_rhs_columns"]
    assert int((empty & certified).sum()) == proof["certified_negative_rhs_all_zero_input_columns"]
    for row in prior["columns"].values():
        location = tuple(row["owned_index"])
        np.testing.assert_allclose(
            work[location],
            row["archived_work_debit_w_m2"],
            rtol=spec["relative_tolerance"],
            atol=spec["absolute_tolerance_w_m2"],
        )
    gap = heat + salt - wind
    unresolved = (gap_low <= 0) & (gap_high >= 0)
    surplus = gap_low > 0
    assert np.all((gap[surplus] > 0) & ((work - wind)[surplus] > 0))

    def group(mask):
        return dict(
            columns=int(mask.sum()),
            restored_donor_columns=int((mask & donor).sum()),
            boundary_debit_exceeds_wind=int((mask & surplus).sum()),
            sign_indeterminate=int((mask & unresolved).sum()),
            heating_and_freshening_both_debit=int((mask & both_debit).sum()),
            net_boundary_debit_w=float(np.sum(area[mask] * gap[mask])),
        )

    rows = [
        dict(
            owned_index=[int(i), int(j)],
            zero_incoming_tke=bool(empty[i, j]),
            used_donor=bool(donor[i, j]),
            heat_w_m2=float(heat[i, j]),
            salt_w_m2=float(salt[i, j]),
            wind_w_m2=float(wind[i, j]),
            net_boundary_debit_w_m2=float(gap[i, j]),
            native_net_boundary_debit_w_m2=float(work[i, j] - wind[i, j]),
            padded_sign_interval_w_m2=[float(gap_low[i, j]), float(gap_high[i, j])],
        )
        for i, j in zip(x, y, strict=True)
    ]
    report = dict(
        status="verified_archived_surface_work_coverage",
        ordinary_steps=0,
        AD_calls=0,
        scope="The archived 4° phase-zero boundary work and wind input. Coverage measures only the surface terms. Other TKE sources, fluxes, and damping enter the full column balance.",
        diagnosed_columns=dict(
            all_wet=group(wet), certified=group(certified), certified_zero_stock=group(certified & empty)
        ),
        certified_columns=rows,
        heat_and_salt_control_maxima=controls,
        native_forcing_payload=ref(payload),
        retained_component_disagreements=disagreement,
        specification=ref(ROOT / (PREFIX + "-specification.json")),
        producer=ref(__file__),
        host_seconds=time.monotonic() - started,
    )
    write(output, report)


if __name__ == "__main__":
    specification = document(ref(ROOT / (PREFIX + "-specification.json")))
    checked(specification["producer"])
    worker(specification, ROOT / (PREFIX + "-decision.json"))
