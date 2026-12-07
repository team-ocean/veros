"""Check whether the seasonal surface deficit can be removed at fixed total work."""

import json
import time
from pathlib import Path

import numpy as np
from passage_prescribed_density_runtime_v1 import checked, ref
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-surface-work-capacity-v1"


def load(item):
    return json.loads(checked(item).read_text())


def all_cell_work(power, stock, volume, dt):
    capacity = float(np.sum(volume * stock, dtype=np.longdouble) / dt)
    assert 0 < power < capacity
    # At this rate, even the largest stock has paid the required fraction of capacity.
    upper = float(stock.max() / dt * power / (capacity - power))

    def allocate(rate):
        denominator = stock + dt * rate
        return rate * np.divide(stock, denominator, out=np.zeros_like(stock), where=denominator > 0)

    def relative_error(rate):
        return float((np.sum(volume * allocate(rate), dtype=np.longdouble) - power) / power)

    root = brentq(relative_error, 0, np.nextafter(upper, np.inf), xtol=1e-25)
    assert abs(relative_error(root)) < 64 * np.finfo(float).eps
    work = allocate(root)
    assert np.all(dt * work <= stock)
    return work, capacity, float(root), relative_error(root)


def compare(data, settings, margin):
    assert settings["enable_eke"] and not settings["enable_idemix"] and not settings["enable_store_cabbeling_heat"]
    wet = data["water"]
    dt, rho = settings["dt_mom"], settings["rho_0"]
    width, nominal = data["occupied_width"], data["nominal_width"]
    occupied = data["volume"]
    work_volume = occupied * nominal / width
    conversion = dt * nominal / width
    original_work = data["P_diss_adv"]
    power = float(data["global_power"])
    residual = float(np.sum(original_work * work_volume, dtype=np.longdouble) - power)
    assert abs(residual) < 64 * np.finfo(float).eps * power
    vertical_work = data["P_diss_v"].copy()
    vertical_work[..., -1] = 0
    before_advection = data["input_tke"] + conversion * (
        data["K_diss_v"]
        - vertical_work
        - data["P_diss_nonlin"]
        + data["K_diss_bot"]
        + data["eke_diss_iw"]
        + data["eke_diss_tke"]
    )
    before_advection[..., -1] += dt * data["forc_tke_surface"] / width[..., -1]
    np.testing.assert_allclose(
        (before_advection - conversion * original_work)[wet], data["rhs"][wet], rtol=2e-13, atol=1e-15
    )
    assert np.all(before_advection[wet] > 0)
    matrix = np.zeros((*wet.shape, wet.shape[-1]))
    k = np.arange(wet.shape[-1])
    matrix[..., k, k] = np.where(wet, np.where(data["edge"], data["b_edge"], data["b"]), 1)
    shared = wet[..., 1:] & wet[..., :-1]
    matrix[..., k[1:], k[:-1]] = np.where(shared, data["a"][..., 1:], 0)
    matrix[..., k[:-1], k[1:]] = np.where(shared, data["c"][..., :-1], 0)
    baseline = data["sol"]
    negative = wet & (baseline < -margin)
    capped = {}
    outcomes = {}
    for key, available in (("incoming_stock", data["input_tke"]), ("nonadvection_rhs", before_advection)):
        effective_stock = np.where(wet, available * width / nominal, 0)
        work, capacity, rate, defect = all_cell_work(power, effective_stock, work_volume, dt)
        rhs = np.where(wet, before_advection - conversion * work, 0)
        solved = np.linalg.solve(matrix, rhs[..., None])[..., 0]
        capped[key] = work, solved
        outcomes[key] = dict(
            capacity_over_requested_power=capacity / power,
            rate_m2_s3=rate,
            signed_power_defect_w=defect * power * rho,
            surface_fraction=float(np.sum((work_volume * work)[..., -1]) / power),
            minimum_rhs_m2_s2=float(rhs[wet].min()),
            minimum_raw_tke_m2_s2=float(solved[wet].min()),
            negative_raw_levels=int(np.count_nonzero(wet & (solved < -margin))),
        )
    comparison = np.linalg.solve(matrix, np.where(wet, data["rhs"], 0)[..., None])[..., 0]
    np.testing.assert_allclose(comparison[wet], baseline[wet], rtol=2e-13, atol=1e-15)
    witnesses = []
    for cell in np.argwhere(negative):
        i = tuple(int(k) for k in cell)
        assert i[-1] == wet.shape[-1] - 1
        witnesses.append(
            dict(
                owned_index=list(i),
                incoming_tke_m2_s2=float(data["input_tke"][i]),
                source_rhs_without_numerical_advection_work_m2_s2=float(before_advection[i]),
                original_advection_charge_m2_s2=float((conversion * original_work)[i]),
                original_raw_tke_m2_s2=float(baseline[i]),
                incoming_stock_capped_charge_m2_s2=float((conversion * capped["incoming_stock"][0])[i]),
                incoming_stock_capped_raw_tke_m2_s2=float(capped["incoming_stock"][1][i]),
            )
        )
    return dict(
        total_requested_power_w=rho * power,
        original_surface_fraction=float(np.sum((work_volume * original_work)[..., -1]) / power),
        original_surface_clamp_j=float(rho * np.sum(occupied[..., -1] * np.maximum(-baseline[..., -1], 0))),
        original_negative_raw_levels=int(negative.sum()),
        outcomes=outcomes,
        witnesses=witnesses,
    )


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    result = load(spec["annual_observed"])
    options = load(result["specification"])
    row = result["steps"][-1]
    assert result["status"] == "observed_seasonal_transfer_failure" and row["failure_gate"] == "implicit_tke_source"
    with np.load(checked(row["arrays"]), allow_pickle=False) as arrays:
        conclusion = compare(arrays, load(options["preparation"])["model_settings"], options["sign_margin_m2_s2"])
    assert row["raw_negative_levels"] == conclusion["original_negative_raw_levels"]
    report = dict(
        status="verified_frozen_surface_work_capacity",
        step=row["step"],
        **conclusion,
        host_seconds=time.monotonic() - started,
        ordinary_steps=0,
        AD_calls=0,
        scope="The same saturating stock weight is applied to surface and interior cells for the positive work demand. All other source fields and the native inverse are held fixed. This is a feasibility comparison, without a native seasonal replay or a changed acceptance gate.",
        specification=specification,
        producer=ref(__file__),
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
