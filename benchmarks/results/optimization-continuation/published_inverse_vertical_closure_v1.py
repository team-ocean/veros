"""Reproduce the captured TKE diffusivity and test the localized input."""

from decimal import Decimal as D, localcontext
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from published_directional_ordinary_v1 import read
from published_directional_v1 import ROOT, sha256
from published_inverse_vertical_column_saved_v1 import inputs, solve


PREFIX = "published-inverse-vertical-closure-v1"


def diffusivity(row, settings, *, replace_level=None, replacement_tke=None):
    dz = np.asarray(row["dzt"])
    tke = np.asarray(row["input_tke"]).copy()
    if replace_level is not None:
        tke[replace_level] = replacement_tke
    stratification = np.asarray(row["input_nsqr"])
    sqrt_tke = np.sqrt(np.maximum(0, tke))
    mxl = np.sqrt(2) * sqrt_tke / np.sqrt(np.maximum(1e-12, stratification)) * row["maskW"]
    unconstrained_mxl = mxl.copy()
    assert settings["tke_mxl_choice"] == 2 and not settings["enable_idemix"]
    for level in range(len(dz) - 2, -1, -1):
        mxl[level] = min(mxl[level], mxl[level + 1] + dz[level + 1])
    mxl[-1] = min(mxl[-1], settings["mxl_min"] + dz[-1])
    for level in range(1, len(dz)):
        mxl[level] = min(mxl[level], mxl[level - 1] + dz[level])
    mxl = np.maximum(mxl, settings["mxl_min"])
    momentum = np.minimum(settings["kappaM_max"], settings["c_k"] * mxl * sqrt_tke)
    dissipation = np.asarray(row["input_momentum_dissipation"])
    richardson = stratification / np.maximum(dissipation / np.maximum(1e-12, momentum), 1e-12)
    assert settings["enable_Prandtl_tke"] and settings["enable_kappaH_profile"]
    prandtl = np.clip(6.6 * richardson, 1, 10)
    zw = np.asarray(row["zw"])
    floor = np.maximum(settings["kappaH_min"],
                       (0.8 + 1.05 / settings["pi"] * np.arctan((-zw - 2500) / 222.2)) * 1e-4)
    turbulent = momentum / prandtl
    return dict(sqrttke=sqrt_tke, mxl=mxl, kappaM=np.maximum(settings["kappaM_min"], momentum),
                Prandtlnumber=prandtl, kappaH=np.maximum(floor, turbulent),
                floor=floor, turbulent=turbulent, unconstrained_mxl=unconstrained_mxl)


def main(output):
    spec_name = f"{PREFIX}-specification.json"
    spec = read(spec_name)
    parent = read(spec["column_decision"], spec["column_decision_sha256"])
    assert parent["status"] == "verified_independent_column_attribution" and parent["dominant_block"] == "diffusivity"
    capture_name = "published-inverse-vertical-column-v1/result.json"
    raw = read(capture_name, parent["sources"][capture_name])
    guard_name = "published-inverse-vertical-column-v1-guard.json"
    guard = read(guard_name, parent["sources"][guard_name])
    source = subprocess.check_output(["git", "show", f"{guard['public_head']}:veros/core/tke.py"], cwd=ROOT.parent.parent.parent)
    assert hashlib.sha256(source).hexdigest() == spec["tke_source_sha256"]
    settings = raw["settings"]
    focus = raw["level"]
    active_days = parent["attribution_days"]
    rows = {label: item["captures"] for label, item in raw["paths"].items()}
    errors = {name: 0.0 for name in ("sqrttke", "mxl", "kappaM", "Prandtlnumber", "kappaH")}
    closure = {}
    for label, days in rows.items():
        closure[label] = {}
        for day, frame in days.items():
            result = diffusivity(frame, settings)
            for name in errors:
                np.testing.assert_allclose(result[name], frame[name], rtol=2e-12, atol=1e-14)
                errors[name] = max(errors[name], float(np.max(np.abs(result[name] - frame[name]))))
            closure[label][day] = dict(tke=frame["input_tke"][focus], nsqr=frame["input_nsqr"][focus],
                                       prandtl=float(result["Prandtlnumber"][focus]), kappaH=float(result["kappaH"][focus]),
                                       background_floor=float(result["floor"][focus]),
                                       above_floor=bool(result["turbulent"][focus] > result["floor"][focus]))

    positive = rows["1e-05"]["18"]
    baseline_tke = rows["base"]["18"]["input_tke"][focus]
    changed = diffusivity(positive, settings, replace_level=focus, replacement_tke=baseline_tke)
    original = diffusivity(positive, settings)
    floor = float(original["floor"][focus])
    assert original["Prandtlnumber"][focus] == 10 and original["mxl"][focus] == original["unconstrained_mxl"][focus]
    threshold = floor * 10 * np.sqrt(positive["input_nsqr"][focus]) / (np.sqrt(2) * settings["c_k"])
    sides = [diffusivity(positive, settings, replace_level=focus, replacement_tke=threshold * factor)["kappaH"][focus]
             for factor in (0.999, 1.001)]
    assert sides[0] == floor and sides[1] > floor
    assert positive["input_tke"][focus] > threshold > baseline_tke
    with localcontext() as context:
        context.prec = 65
        dt, eps = D(raw["dt"]), D.from_float(settings["AB_eps"])
        held = {}
        for label, days in rows.items():
            held[label] = {}
            for day in active_days:
                bottom, blocks, _, _ = inputs(days[str(day)], dt, eps, D("2e-12"))
                focal_index = focus - bottom
                kappa = list(blocks["diffusivity"])
                kappa[focal_index] = D.from_float(rows["base"][str(day)]["kappaH"][focus])
                held[label][day] = solve(dict(blocks, diffusivity=tuple(kappa)), dt)[focal_index]
        radii = [1e-5, 3e-6]

        def held_gap(day):
            centered = []
            for radius in radii:
                plus, minus = [format(sign * radius, ".0e") for sign in (1, -1)]
                centered.append((held[plus][day] - held[minus][day]) / (2 * D.from_float(radius)))
            return centered[0] - centered[1]

        daily = {day: float(held_gap(day)) for day in active_days}
    leftover = sum(daily.values())
    native = parent["cumulative_gap_k_per_unit_control"]["native"]
    removal = (native - leftover) / native
    supports = (abs(leftover) <= abs(native) * (1 - spec["minimum_gap_removal_fraction"])
                and changed["kappaH"][focus] == floor)
    result = dict(status="verified_local_tke_diffusivity_mechanism" if supports else "unresolved_local_mechanism",
                  interface_level=focus, daily_closure=closure, maximum_native_closure_errors=errors,
                  day18_larger_positive_kappaH=float(original["kappaH"][focus]),
                  day18_kappaH_with_only_baseline_tke=float(changed["kappaH"][focus]),
                  day18_tke_threshold_at_fixed_other_inputs=float(threshold),
                  day18_diffusivity_floor=floor, native_three_day_gap_k=native, fixed_interface_gap_by_day_k=daily,
                  fixed_interface_three_day_gap_k=leftover, signed_gap_removal_fraction=removal,
                  new_ocean_steps=0, new_ocean_products=0, producer_sha256=sha256(Path(__file__)),
                  sources={name: sha256(ROOT / name) for name in (spec_name, spec["column_decision"], capture_name, guard_name)})
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print({name: result[name] for name in (
        "status", "maximum_native_closure_errors", "day18_larger_positive_kappaH",
        "day18_kappaH_with_only_baseline_tke", "day18_tke_threshold_at_fixed_other_inputs", "signed_gap_removal_fraction")})


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
