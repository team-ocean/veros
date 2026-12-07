"""Reproduce the wet TKE column and isolate one redistributed source."""

from decimal import Decimal as D, localcontext
import json
from pathlib import Path

from published_directional_ordinary_v1 import read
from published_directional_v1 import ROOT, sha256
from published_inverse_ordinary_v1 import fixed_inputs
from published_inverse_tke_source_v1 import ENERGY, PREFIX, fixed_evidence
from published_inverse_vertical_column_saved_v1 import exact, solve_dense


def reconstruct(row, settings, *, remove_local_source=None):
    dt = D(settings["dt_mom"])
    tracer_dt = D(settings["dt_tracer"])
    eps, c_eps, alpha = (D.from_float(settings[name]) for name in ("AB_eps", "c_eps", "alpha_tke"))
    start = row["kbot"] - 1
    old = exact(row["input_tke"])
    n = len(old)
    assert 0 <= start < n
    dzt, zt, momentum, sqrt_tke, mix_length = (
        exact(row[name]) for name in ("dzt", "zt", "kappaM", "sqrttke", "mxl")
    )
    nominal = list(exact(row["dzw"]))
    nominal[-1] /= 2
    depth = D.from_float(row["ht"])
    wet = row["maskW"]
    width = [a - max(D(0), -depth - center) if is_wet else a
             for a, center, is_wet in zip(nominal, zt, wet, strict=True)]
    assert all(w > 0 for w in width[start:])
    damping = [c_eps * root / length for root, length in zip(sqrt_tke, mix_length, strict=True)]
    terms = {name: exact(row[name]) for name in ENERGY}
    signs = dict(K_diss_v=1, P_diss_v=-1, P_diss_adv=-1,
                 P_diss_nonlin=0 if settings["enable_store_cabbeling_heat"] else -1,
                 eke_diss_tke=1, eke_diss_iw=1, K_diss_bot=1)
    forcing = [sum(signs[name] * values[k] for name, values in terms.items()) for k in range(n)]
    if remove_local_source is not None:
        forcing[remove_local_source] += terms["P_diss_adv"][remove_local_source]
    matrix = [[D(0)] * (n - start) for _ in range(n - start)]
    rhs = [width[k] * old[k] + dt * nominal[k] * forcing[k] for k in range(start, n)]
    surface_flux = D.from_float(row["forc_tke_surface"])
    rhs[-1] += dt * surface_flux
    for k in range(start, n):
        i = k - start
        matrix[i][i] += width[k] * (1 + dt * damping[k])
        if k < n - 1:
            conductance = dt * alpha * (momentum[k] + momentum[k + 1]) / (2 * dzt[k + 1])
            assert conductance >= 0
            matrix[i][i] += conductance
            matrix[i + 1][i + 1] += conductance
            matrix[i + 1][i] = matrix[i][i + 1] = -conductance
    solved = solve_dense(matrix, rhs)
    assert max(abs(sum(a * x for a, x in zip(row, solved, strict=True)) - b)
               for row, b in zip(matrix, rhs, strict=True)) < D("1e-50")
    mass_terms = sum(width[k] * ((1 + dt * damping[k]) * solved[k - start] - old[k]) - dt * nominal[k] * forcing[k]
                     for k in range(start, n))
    assert abs(mass_terms - dt * surface_flux) < D("1e-50")
    surface_correction = max(D(0), -solved[-1]) * width[-1] / dt
    dissipation = [damping[k] * solved[k - start] * width[k] / nominal[k] for k in range(start, n)]
    solved[-1] = max(D(0), solved[-1])
    adv_current, adv_previous = (exact(row[name]) for name in ("advection_current", "advection_previous"))
    final = [solved[k - start] + tracer_dt * ((D("1.5") + eps) * adv_current[k] - (D("0.5") + eps) * adv_previous[k])
             for k in range(start, n)]
    return start, final, dissipation, surface_correction, forcing


def main(output):
    names = (f"{PREFIX}-specification.json", f"{PREFIX}/result.json", f"{PREFIX}-guard.json")
    spec, raw, guard = [read(name) for name in names]
    regular, _, _, _, _, closure, captured = fixed_evidence(spec)
    source, _, _ = fixed_inputs(regular)
    assert "returncode" not in guard and raw["status"] == "verified_native_tke_capture"
    assert sha256(ROOT / "published_inverse_tke_source_v1.py") == raw["producer_sha256"] == spec["producer_sha256"]
    assert raw["runtime"] == source["runtime"] and guard["public_head"] == source["published_research_head"]
    assert guard["gpu_extension_sha256"] == source["gpu_extension_sha256"]
    assert raw["new_ocean_steps"] == spec["budget"]["native_steps"] and raw["new_ocean_products"] == 0
    assert raw["target"] == captured["target"]
    assert all(row["day"] == spec["horizon"] and row["replay_day"] == 10 and list(map(int,row["captures"])) == spec["capture_days"]
               for row in raw["paths"].values())
    with localcontext() as context:
        context.prec = 65
        tolerance = D(str(spec["match_atol_j_per_kg"]))
        ends = {}
        max_final, max_diss, max_surface = D(0), D(0), D(0)
        level = raw["level"]
        for label, item in raw["paths"].items():
            ends[label] = {}
            for day, row in item["captures"].items():
                start, result, dissipation, surface_correction, _ = reconstruct(row, raw["settings"])
                max_final = max(max_final, max(abs(a - b) for a, b in zip(result, exact(row["final_tke"])[start:], strict=True)))
                max_diss = max(max_diss, max(abs(a - b) for a, b in zip(dissipation, exact(row["tke_diss"])[start:], strict=True)))
                max_surface = max(max_surface, abs(surface_correction - D.from_float(row["tke_surf_corr"])))
                assert max_final <= tolerance and max_diss <= D("1e-16") and max_surface <= D("1e-15")
                rate = D.from_float(row["redistributed_rate"])
                nominal_volume = D.from_float(row["recipient_volume_m3"])
                received = D.from_float(row["allocated_power_m5_s3"])
                assert abs(nominal_volume * rate - received) <= abs(received) * D("1e-14")
                current = D.from_float(row["input_tke"][level])
                redistributed = D.from_float(row["P_diss_adv"][level])
                assert redistributed == (rate if current > 0 else 0)
                ends[label][day] = dict(input_tke=float(current), final_tke=float(result[level - start]),
                                        recipient=bool(current > 0), redistributed_sink=float(redistributed))
        large_positive = raw["paths"]["1e-05"]["captures"]["17"]
        baseline = raw["paths"]["base"]["captures"]["17"]
        start, isolated, _, _, _ = reconstruct(large_positive, raw["settings"], remove_local_source=level)
        final_positive = D.from_float(large_positive["final_tke"][level])
        final_baseline = D.from_float(baseline["final_tke"][level])
        excess = final_positive - final_baseline
        assert excess > 0
        attributable = final_positive - isolated[level - start]
        fraction = attributable / excess
        threshold = D.from_float(closure["day18_tke_threshold_at_fixed_other_inputs"])
        supported = (fraction >= D(str(spec["minimum_excess_fraction"]))
                     and isolated[level - start] < threshold < final_positive)
        report = dict(
            status="verified_local_sign_gated_source" if supported else "unresolved_local_source",
            level=level, target=raw["target"], path_checks=ends, native_steps=raw["new_ocean_steps"], native_products=0,
            max_final_tke_error_j_per_kg=float(max_final), max_dissipation_error_m2_s3=float(max_diss),
            max_surface_correction_error_m3_s3=float(max_surface),
            day17_native_larger_positive_tke=float(final_positive), day17_native_baseline_tke=float(final_baseline),
            day17_tke_without_local_source=float(isolated[level - start]), day18_activation_tke=float(threshold),
            local_source_excess_fraction=float(fraction), local_source_tke_contribution_j_per_kg=float(attributable),
            guarded_seconds=guard["resource_budget"]["seconds"],
            sources={name: sha256(ROOT / name) for name in (*names, spec["closure"], spec["column"])},
            verifier_sha256=sha256(Path(__file__)),
        )
    with output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print({name: report[name] for name in (
        "status", "max_final_tke_error_j_per_kg", "day17_native_larger_positive_tke",
        "day17_tke_without_local_source", "day18_activation_tke", "local_source_excess_fraction")})


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
