"""Reconstruct the native TKE comparison from the saved wet-domain arrays."""

import json
from pathlib import Path

import numpy as np

from published_inverse_coupled_tke_v3 import PREFIX, ROOT, inputs, read, sha256


def summarize(spec, raw, native, column, data, frozen):
    settings = raw["settings"]
    x, y = (raw["target"][name] for name in ("owned_x", "owned_y"))
    focal = (x, y, raw["level"])
    wet_t, wet_w = data["maskT"], data["maskW"]
    interior = wet_t[..., :-1] & wet_t[..., 1:] & wet_w[..., :-1]
    elsewhere = interior.copy()
    elsewhere[x, y] = False
    tracer_elsewhere = wet_t.copy()
    tracer_elsewhere[x, y] = False
    assert interior[focal]
    pi = np.longdouble(settings["pi"])
    background = np.maximum(settings["kappaH_min"], (0.8 + 1.05 / pi * np.arctan(
        (-data["zw"].astype(np.longdouble) - 2500.0) / 222.2)) * 1e-4)
    cutoff = background[:-1] * (1 + spec["material_activation_excess_fraction"])
    nominal = data["dzw"].astype(np.longdouble)
    nominal[-1] *= 0.5
    width = np.maximum(nominal - np.maximum(0, -data["depth"][..., None] - data["zt"]), 0)
    nominal_volume = data["area"][..., None].astype(np.longdouble) * nominal * wet_w
    occupied_volume = data["area"][..., None].astype(np.longdouble) * width * wet_w
    native_days = native["paths"][spec["path"]]["captures"]
    column_days = column["paths"][spec["path"]]["captures"]
    rows = {}
    for day in range(spec["common_day"] + 1, spec["end_day"] + 1):
        standard = {name: data[f"standard_{day}_{name}"] for name in ("kappaH", "tke", "temp", "dtemp_vmix", "P_diss_adv")}
        optional = {name: data[f"optional_{day}_{name}"] for name in standard}
        for field in ("kappaH", "dtemp_vmix"):
            np.testing.assert_array_equal(standard[field][x, y], column_days[str(day)][field])
        np.testing.assert_array_equal(standard["temp"][x, y], column_days[str(day)]["final_temperature"])
        np.testing.assert_array_equal(standard["tke"][x, y], column_days[str(day + 1)]["input_tke"])
        a = standard["kappaH"][..., :-1] > cutoff
        b = optional["kappaH"][..., :-1] > cutoff
        delta = optional["kappaH"][..., :-1] - standard["kappaH"][..., :-1]
        outside = np.where(elsewhere, abs(delta), -1)
        top = np.unravel_index(outside.argmax(), outside.shape)
        work = [nominal_volume * lane["P_diss_adv"] for lane in (standard, optional)]
        power = [np.sum(value) for value in work]
        if str(day) in native_days:
            np.testing.assert_array_equal(standard["P_diss_adv"][x, y], native_days[str(day)]["P_diss_adv"])
            np.testing.assert_allclose(float(power[0]), native_days[str(day)]["allocated_power_m5_s3"], rtol=1e-14)
        row = dict(
            focal=dict(
                background_m2_per_s=float(background[focal[-1]]),
                standard_kappaH_m2_per_s=float(standard["kappaH"][focal]),
                optional_kappaH_m2_per_s=float(optional["kappaH"][focal]),
                standard_final_tke_j_per_kg=float(standard["tke"][focal]),
                optional_final_tke_j_per_kg=float(optional["tke"][focal]),
                standard_vertical_temperature_increment_k=float(standard["dtemp_vmix"][focal] * settings["dt_tracer"]),
                optional_vertical_temperature_increment_k=float(optional["dtemp_vmix"][focal] * settings["dt_tracer"]),
                optional_minus_standard_temperature_k=float(optional["temp"][focal] - standard["temp"][focal]),
            ),
            nonfocal=dict(
                compared_interfaces=int(np.count_nonzero(elsewhere)),
                activation_gains=int(np.count_nonzero(elsewhere & ~a & b)),
                activation_losses=int(np.count_nonzero(elsewhere & a & ~b)),
                max_absolute_kappaH_change_m2_per_s=float(outside[top]),
                max_change_owned_xyz=[int(index) for index in top],
                max_absolute_temperature_change_k=float(np.max(abs(optional["temp"] - standard["temp"])[tracer_elsewhere])),
            ),
            power_m5_s3=dict(standard=float(power[0]), optional=float(power[1])),
            surface_power_share={name: float(np.sum(value[..., -1]) / total) if total else None
                                 for name, value, total in zip(("standard", "optional"), work, power)},
            negative_tke_volume_share={name: float(np.sum(occupied_volume * (lane["tke"] < 0)) / np.sum(occupied_volume))
                                       for name, lane in (("standard", standard), ("optional", optional))},
        )
        if day == spec["common_day"] + 1:
            np.testing.assert_array_equal(frozen["legacy"], standard["P_diss_adv"])
            row["allocation_vs_frozen_max_absolute_rate"] = float(np.max(abs(frozen["bounded"] - optional["P_diss_adv"])))
            row["redistributed_work_l1_fraction"] = float(np.sum(abs(work[1] - work[0])) / abs(power[0]))
            row["tracer_and_diffusivity_exactly_match"] = all(np.array_equal(standard[name], optional[name])
                                                               for name in ("kappaH", "temp", "dtemp_vmix"))
        rows[str(day)] = row
    return rows


def main(output):
    names = (f"{PREFIX}-specification.json", f"{PREFIX}/result.json", f"{PREFIX}-guard.json")
    spec, raw, guard = [read(name) for name in names]
    _, (_, source, _, _), native, column = inputs(spec)
    assert raw["status"] == "completed_coupled_tke_comparison" and raw["anchor_bitwise_fields"] == 137
    assert raw["last_call"]["failure_code"] == 0 and raw["new_ocean_steps"] == spec["budget"]["native_steps"]
    assert not guard.get("returncode") and not guard.get("stop_reason")
    budget = guard["resource_budget"]
    assert budget["seconds"] <= spec["budget"]["timeout_seconds"]
    assert budget["sampled_peak_process_tree_mib"] <= spec["budget"]["process_memory_mib"]
    assert guard["public_head"] == source["published_research_head"] and raw["runtime"] == source["runtime"]
    assert guard["gpu_extension_sha256"] == source["gpu_extension_sha256"]
    assert raw["producer_sha256"] == spec["producer_sha256"] == sha256(ROOT / "published_inverse_coupled_tke_v3.py")
    assert raw["specification_sha256"] == sha256(ROOT / names[0])
    for name, digest in spec["prior_attempt"].items():
        assert sha256(ROOT / name) == digest
    first_guard = read("published-inverse-coupled-tke-v1-guard.json")
    first_raw = read("published-inverse-coupled-tke-v1/result.json")
    assert first_guard["status"] == "error" and first_raw["new_ocean_steps"] == 8
    second_guard = read("published-inverse-coupled-tke-v2-guard.json")
    second_raw = read("published-inverse-coupled-tke-v2/result.json")
    assert second_guard["status"] == "error" and second_raw["new_ocean_steps"] == 0
    path = ROOT / PREFIX / "comparison.npz"
    assert sha256(path) == raw["payload"]
    prior = read(spec["prior"], spec["prior_sha256"])
    allocation_name = "published-inverse-bounded-allocation-v1/result.json"
    allocation = read(allocation_name, prior["sources"][allocation_name])
    frozen_payload = allocation["paths"][spec["path"]]["array"]
    assert sha256(ROOT / frozen_payload["path"]) == frozen_payload["sha256"]
    with np.load(path, allow_pickle=False) as data, np.load(ROOT / frozen_payload["path"], allow_pickle=False) as frozen:
        rows = summarize(spec, raw, native, column, data, frozen)
    focal = rows[str(spec["end_day"])]["focal"]
    closure = read(spec["closure"], spec["closure_sha256"])
    assert focal["standard_kappaH_m2_per_s"] == closure["day18_larger_positive_kappaH"]
    np.testing.assert_allclose(focal["background_m2_per_s"], closure["day18_diffusivity_floor"], rtol=2e-14)
    focal_suppressed = bool(np.isclose(focal["optional_kappaH_m2_per_s"], focal["background_m2_per_s"], rtol=2e-14, atol=0))
    result = dict(
        status="verified_coupled_tke_comparison", target=raw["target"], level=raw["level"], daily=rows,
        focal_suppressed=focal_suppressed, new_ocean_steps=raw["new_ocean_steps"], new_ocean_products=0,
        guarded_seconds=budget["seconds"], sampled_peak_process_tree_mib=budget["sampled_peak_process_tree_mib"],
        cumulative_guarded_seconds=sum(guard["resource_budget"]["seconds"] for guard in (first_guard, second_guard, guard)),
        cumulative_ocean_steps=raw["new_ocean_steps"] + first_raw["new_ocean_steps"],
        payload=dict(path=str(path.relative_to(ROOT)), sha256=raw["payload"], bytes=path.stat().st_size),
        scope="Two steps from a single shared day-16 carry on the existing positive path. Interior interfaces require a wet tracer cell on each side. The one-percent excess above background is a descriptive cutoff for comparing activations.",
        sources={name: sha256(ROOT / name) for name in (*names, spec["prior"], spec["closure"], spec["anchor"], allocation_name)},
        verifier_sha256=sha256(Path(__file__)),
    )
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
