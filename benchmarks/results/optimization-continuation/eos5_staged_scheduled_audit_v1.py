"""Audit staged tracer and turbulence mixing using separately owned kinetic work."""
import numpy as np
import mpmath as mp
from eos5_preceding_shear_reference_v2 import reference_mapping
from eos5_column_reference_v2 import exact as binary_mpf, cn, finite_energy
from eos5_increment_column_v1 import conjugates

L = np.longdouble


def audit_column(
    entry, out, trace, host, before, s, profile, G, F, report, check, save, snapshot, arrays, pe_bound, label
):
    dt_mom = float(host["dt_mom"])
    dt_tracer = float(host["dt_tracer"])
    ratio = dt_tracer / dt_mom
    rho = L(host["rho0"])
    area = L(profile["area_t"])
    h = host["h"]
    d = host["d"]
    p = host["pressure"]
    width = host["width"]
    n = len(h)
    old = host["high"].astype(L) + host["low"].astype(L)
    oldmp = np.array(
        [[binary_mpf(a) + binary_mpf(b) for a, b in zip(host["high"][i], host["low"][i])] for i in range(2)],
        dtype=object,
    )
    eps = L(np.finfo(float).eps)
    bank_weights = rho * area * width.astype(L)
    debit = L(dt_mom) * host["eke_rate"].astype(L)
    EKE1 = before["EKE"].astype(L) - debit
    SPEC = dict(PE_recovery_bound_J=pe_bound)
    check(np.all(EKE1 >= 0) and np.all(host["eke_rate"] >= 0), "strictfiniteEKEdonor " + label)
    check(
        np.all(abs(EKE1 - before["EKE"] + debit) <= 500 * eps * np.maximum(before["EKE"], debit)),
        "finitedonoridentity " + label,
    )
    kh = out["input_kh"]
    E0 = out["incoming_energy"].astype(L)
    current_mp = [binary_mpf(x) for x in E0]
    references = []
    for phase in range(2):
        prefix = f"phase{phase}_"
        item = {key[len(prefix) :]: value for key, value in trace.items() if key.startswith(prefix)}
        native_initial = E0 if phase == 0 else trace["phase0_end"].astype(L)
        count = int(item["segment_count"])
        v = {key: out[key] for key in ("N", "M", "Q")}
        v.update({key: item[key] for key in ("end", "mean", "mean_mu", "mean_kh", "heat")})
        v.update(
            fraction=out["phase_fractions"][phase],
            segment_dt=item["segment_dt"][:count],
            segment_probe=(item["energy_path"][:count] + item["energy_path"][1 : count + 1]) / 2,
            segment_event_threshold=item["segment_event_threshold"][:count],
        )
        cfg = dict(s, dt_tracer=s["dt_tracer"] / 2)
        source_rate = host["source_schedule"][phase]
        data = dict(lagged_shear=host["preceding_shear"], eke_rate=source_rate)
        expected, comparisons, relative, event_gap = reference_mapping(v, current_mp, data, cfg, host["bg"], dt_mom / 2)
        report["MP_event_references"] += 1
        report["MP_event_exponentials"] += count
        references.append(
            dict(
                phase=phase,
                moments=comparisons,
                relative_mapping_error=max(relative),
                event_gap=event_gap,
                reference=snapshot(label + f"-phase{phase}-MP", expected),
            )
        )
        save()
        check(
            all(x["passed"] for x in comparisons) and max(relative) <= 1e-13 and event_gap <= 1e-13,
            "unchanged independent phase moments, mapping and events",
        )
        current_mp = [mp.mpf(str(v)) for v in expected["end"]]
        duration = L(dt_mom) / 2
        phase_flow = duration * (out["Q"].astype(L) @ item["mean"].astype(L))
        source = duration * source_rate.astype(L)
        phase_work = L(dt_tracer) / 2 * item["mean_kh"].astype(L) * out["N"].astype(L)
        phase_heat = duration * item["heat"].astype(L)
        bank = item["end"].astype(L) - native_initial - phase_flow - source + phase_work + phase_heat
        bound = 500 * eps * np.max(native_initial + source + np.maximum(phase_flow, 0))
        support = source_rate[:-1].astype(L) - L(ratio) * L(out["phase_fractions"][phase]) * host["bg"][:-1].astype(
            L
        ) * out["N"][:-1].astype(L)
        check(
            np.max(abs(bank)) <= bound and np.all(support >= 0),
            "unchanged physical energy and background support in each phase",
        )
    entry["phase_references"] = references
    flow = L(dt_mom) * (out["Q"].astype(L) @ out["mean"].astype(L))
    source = L(dt_mom) * host["friction_rate"].astype(L)
    work = L(dt_tracer) * kh.astype(L) * out["N"].astype(L)
    heat = L(dt_mom) * out["heat"].astype(L)
    bank = out["end"].astype(L) - E0 - flow - source - debit + work + heat
    bank_scale = np.max(E0 + source + debit + np.maximum(flow, 0))
    transport_error = abs(np.sum(flow * bank_weights))
    transport_bound = 500 * eps * np.sum(abs(flow * bank_weights))
    support = out["source0"][:-1].astype(L) - L(ratio) * L(out["fraction"]) * host["bg"][:-1].astype(L) * out["N"][
        :-1
    ].astype(L)
    entry.update(
        local_bank_error=float(np.max(abs(bank))),
        local_bank_bound=float(500 * eps * bank_scale),
        transport_error_J=float(transport_error),
        transport_bound_J=float(transport_bound),
        minimum_zeroenergy_support=float(np.min(support)),
    )
    save()
    check(
        np.max(abs(bank)) <= 500 * eps * bank_scale and transport_error <= transport_bound and np.all(support >= 0),
        "originalbank/transport/backgroundgates " + label,
    )
    expected = [cn(oldmp[i], kh, h, d, dt_tracer) for i in range(2)]
    report["MP_CN_solves"] += 2
    carried = [[binary_mpf(a) + binary_mpf(b) for a, b in zip(out["cn_high"][i], out["cn_low"][i])] for i in range(2)]
    entry["CN_reference"] = snapshot(
        "beta-" + label + "-80digit-CN", dict(zip(("T", "S"), [np.array([str(x) for x in row]) for row in expected]))
    )
    cn_checks = []
    for i, key in enumerate(("T", "S")):
        errors = [abs(a - b) for a, b in zip(carried[i], expected[i])]
        bounds = [mp.mpf("1e-11") + mp.mpf("1e-12") * abs(x) for x in expected[i]]
        change = sum((binary_mpf(h[j]) * (carried[i][j] - binary_mpf(oldmp[i, j])) for j in range(n)))
        inventory_scale = max(mp.mpf(1), abs(sum((binary_mpf(h[j]) * binary_mpf(oldmp[i, j]) for j in range(n)))))
        cn_checks.append(
            dict(
                field=key,
                maximum_absolute_error=float(max(errors)),
                passed=all((x <= y for x, y in zip(errors, bounds))),
                inventory_relative_error=float(abs(change) / inventory_scale),
            )
        )
        entry["CN_checks"] = cn_checks
        save()
        check(
            cn_checks[-1]["passed"] and abs(change) <= mp.mpf("1e-12") * inventory_scale,
            "originalCN/inventory " + label + " " + key,
        )
    actual_energy = finite_energy(oldmp[0], oldmp[1], carried[0], carried[1], p, h, rho, area, G)
    reference_energy = finite_energy(oldmp[0], oldmp[1], expected[0], expected[1], p, h, rho, area, G)
    report["pressure_integrals"] += 2 * n
    AT, AS = conjugates(old[0], old[1], out["cn_delta"][0], out["cn_delta"][1], p, F, 8)
    fluxT = kh[:-1].astype(L) * np.diff(old[0] + out["cn_delta"][0].astype(L) / 2) / d[:-1].astype(L)
    fluxS = kh[:-1].astype(L) * np.diff(old[1] + out["cn_delta"][1].astype(L) / 2) / d[:-1].astype(L)
    pe_flux = rho * area * L(dt_tracer) * np.sum((AT[:-1] - AT[1:]) * fluxT + (AS[:-1] - AS[1:]) * fluxS)
    mixing = np.sum(work * bank_weights)
    conversion = pe_flux - mixing
    ke_change = -L(host["resolved_face_loss_J"])
    credit = np.sum(source * bank_weights)
    source_bound = L(host["resolved_face_roundoff_J"])
    entry.update(source_error_J=float(ke_change + credit), source_bound_J=float(source_bound))
    check(abs(ke_change + credit) <= source_bound, "staggered resolved KE/source once " + label)
    workref = mp.mpf(0)
    for j in range(n - 1):
        P = binary_mpf(p[j])
        oldn = (
            -binary_mpf(s["grav"])
            / binary_mpf(rho)
            * (
                G["gsw_rho"](binary_mpf(oldmp[1, j + 1]), binary_mpf(oldmp[0, j + 1]), P)
                - G["gsw_rho"](binary_mpf(oldmp[1, j]), binary_mpf(oldmp[0, j]), P)
            )
            / binary_mpf(d[j])
        )
        newn = (
            -binary_mpf(s["grav"])
            / binary_mpf(rho)
            * (G["gsw_rho"](carried[1][j + 1], carried[0][j + 1], P) - G["gsw_rho"](carried[1][j], carried[0][j], P))
            / binary_mpf(d[j])
        )
        report["MP_work_density_evaluations"] += 4
        workref += (
            binary_mpf(rho) * binary_mpf(area) * dt_tracer * binary_mpf(kh[j]) * (oldn + newn) / 2 * binary_mpf(d[j])
        )
    finite_error = binary_mpf(pe_flux) - actual_energy
    carry_error = actual_energy - reference_energy
    global_error = (
        binary_mpf(ke_change + np.sum((out["end"].astype(L) - E0 - debit + heat) * bank_weights) - conversion)
        + actual_energy
    )
    point_error = binary_mpf(mixing) - workref
    observer_error = binary_mpf(out["work"]) - workref
    entry.update(
        mixing_work_J=float(out["work"]),
        CN_mixing_work_J=float(mixing),
        dissipation_J=float(np.sum(heat * bank_weights)),
        friction_credit_J=float(credit),
        finite_enthalpy_change_J=float(actual_energy),
        nonlinear_pressure_conversion_J=float(conversion),
        physical_TKE_final_J=float(np.sum(out["end"].astype(L) * bank_weights)),
        finite_energy_error_J=float(finite_error),
        carry_energy_error_J=float(carry_error),
        total_energy_error_J=float(global_error),
        independent_work_error_J=float(point_error),
        independent_observer_work_error_J=float(observer_error),
    )
    save()
    check(
        max(abs(finite_error), abs(carry_error), abs(global_error)) <= mp.mpf(str(SPEC["PE_recovery_bound_J"])),
        "originalfinitePE/conversion/globalenergy " + label,
    )
    check(
        max(abs(point_error), abs(observer_error)) <= mp.mpf(".01"),
        "originalindependentphysical/observerworkprecision " + label,
    )
    carry = dict(zip(("T", "S"), out["cn_high"].astype(L) + out["cn_low"].astype(L)))
    carry.update(
        high=out["cn_high"],
        low=out["cn_low"],
        energy=out["end"],
        EKE=EKE1,
        previous_source=host["friction_rate"],
        preceding_shear=host["outgoing_shear"],
        elapsed_source=np.asarray(float(before["elapsed_source"]) + dt_mom),
        elapsed_tracer=np.asarray(float(before["elapsed_tracer"]) + dt_tracer),
    )
    entry["endpoint"] = snapshot("beta-" + label + "-carry", carry)
    reloaded = arrays(entry["endpoint"])
    check(
        all((np.array_equal(reloaded[k], value) for k, value in carry.items())),
        "completephysicalcarry/history/clocks " + label,
    )
    return carry
