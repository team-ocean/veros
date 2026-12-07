"""Reconstruct the TKE source failure and test the archived work allocation."""

import hashlib
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from passage_prescribed_density_runtime_v1 import checked, ref
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-advection-work-v1"


def load(item):
    return json.loads(checked(item).read_text())


def verify_archived_law(bundle, provenance):
    source = "veros/core/tke_energy.py"
    with ZipFile(checked(bundle)) as archive:
        assert hashlib.sha256(archive.read(source)).hexdigest() == provenance["source_sha256"][source]
        code = archive.read(source).decode()
    assert "def redistribute(power, energy, volume, dt)" in code
    assert "denominator = positive + dt * npx.abs(rate)" in code


def work_allocation(power, available, volume, dt):
    surface_volume = float(volume[..., -1].sum())
    interior_stock = available[..., :-1]

    def weight(rate):
        denominator = interior_stock + dt * rate
        return np.divide(interior_stock, denominator, out=np.zeros_like(interior_stock), where=denominator > 0)

    def residual(rate):
        return (rate * (surface_volume + np.sum(volume[..., :-1] * weight(rate))) - power) / power

    assert power > 0 and surface_volume > 0
    rate = brentq(residual, 0, power / surface_volume, xtol=1e-25)
    bounded = np.full_like(volume, rate)
    bounded[..., :-1] *= weight(rate)
    return bounded, rate


def source_balance(data, settings, margin):
    wet = data["water"]
    dt = settings["dt_mom"]
    width = data["occupied_width"]
    nominal = data["nominal_width"]
    occupied = data["volume"]
    work_volume = occupied * nominal / width
    correction_scale = dt * nominal / width
    legacy_work = data["P_diss_adv"]
    interior_work = data["P_diss_v"].copy()
    interior_work[..., -1] = 0
    input_stock = data["input_tke"]
    rhs_without_advection = input_stock + correction_scale * (
        data["K_diss_v"]
        - interior_work
        - data["P_diss_nonlin"]
        + data["K_diss_bot"]
        + data["eke_diss_iw"]
        + data["eke_diss_tke"]
    )
    rhs_without_advection[..., -1] += dt * data["forc_tke_surface"] / width[..., -1]
    rhs = rhs_without_advection - correction_scale * legacy_work
    np.testing.assert_allclose(rhs[wet], data["rhs"][wet], rtol=2e-13, atol=1e-15)
    legacy_power = np.sum(work_volume * legacy_work, dtype=np.longdouble)
    bounded, rate = work_allocation(float(legacy_power), input_stock * width / nominal, work_volume, dt)
    bounded_power = np.sum(work_volume * bounded, dtype=np.longdouble)
    relative_defect = float(abs(bounded_power - legacy_power) / legacy_power)
    assert relative_defect < 64 * np.finfo(float).eps
    interior_payment = dt * bounded[..., :-1] * nominal[..., :-1] / width[..., :-1]
    assert np.all(interior_payment[wet[..., :-1]] <= input_stock[..., :-1][wet[..., :-1]])
    matrix = np.zeros((*wet.shape, wet.shape[-1]))
    k = np.arange(wet.shape[-1])
    matrix[..., k, k] = np.where(wet, np.where(data["edge"], data["b_edge"], data["b"]), 1)
    faces = wet[..., 1:] & wet[..., :-1]
    matrix[..., k[1:], k[:-1]] = np.where(faces, data["a"][..., 1:], 0)
    matrix[..., k[:-1], k[1:]] = np.where(faces, data["c"][..., :-1], 0)
    assert np.all(matrix[..., k[1:], k[:-1]] <= 0) and np.all(matrix[..., k[:-1], k[1:]] <= 0)
    outcomes = {}
    for key, work in (
        ("archived", legacy_work),
        ("debit_removed", np.zeros_like(legacy_work)),
        ("bounded_allocation", bounded),
    ):
        lane_rhs = np.where(wet, rhs_without_advection - correction_scale * work, 0)
        solved = np.linalg.solve(matrix, lane_rhs[..., None])[..., 0]
        if key == "archived":
            np.testing.assert_allclose(solved[wet], data["sol"][wet], rtol=2e-13, atol=1e-15)
        negative = wet & (solved < -margin)
        columns = np.any(negative, axis=-1)
        rhs_integrals = np.sum(width * lane_rhs, axis=-1)
        outcomes[key] = dict(
            negative_levels=int(negative.sum()),
            negative_columns=int(columns.sum()),
            negative_columns_with_zero_incoming_tke=int(
                np.count_nonzero(columns & ~np.any(wet & (input_stock > 0), axis=-1))
            ),
            minimum_rhs_m2_s2=float(lane_rhs[wet].min()),
            minimum_raw_tke_m2_s2=float(solved[wet].min()),
            minimum_surface_raw_tke_m2_s2=float(solved[..., -1][wet[..., -1]].min()),
            minimum_rhs_integral_on_wet_columns_m3_s2=float(rhs_integrals[wet[..., -1]].min()),
        )
    return dict(
        allocation_outcomes=outcomes,
        signed_work_power_w=float(settings["rho_0"] * legacy_power),
        relative_work_defect=relative_defect,
        bounded_surface_rate_m2_s3=rate,
        archived_surface_fraction=float(np.sum(work_volume[..., -1] * legacy_work[..., -1]) / legacy_power),
        bounded_surface_fraction=float(np.sum(work_volume[..., -1] * bounded[..., -1]) / bounded_power),
    )


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    result = load(spec["admitted_rollout"])
    experiment = load(result["specification"])
    prep = load(experiment["preparation"])
    verify_archived_law(experiment["archived_source"], prep["provenance"])
    settings = prep["model_settings"]
    assert settings["enable_eke"] and not settings["enable_idemix"] and not settings["enable_store_cabbeling_heat"]
    lane = result["lanes"][1]
    assert lane["failure_gate"] == "implicit_tke_source" and len(lane["steps"]) == 1
    step = lane["steps"][0]
    with np.load(checked(step["arrays"]), allow_pickle=False) as arrays:
        balance = source_balance(arrays, settings, experiment["sign_margin_m2_s2"])
    assert balance["allocation_outcomes"]["archived"]["negative_levels"] == step["raw_negative_levels"]
    report = dict(
        status="verified_frozen_advection_work_attribution",
        **balance,
        host_seconds=time.monotonic() - started,
        ordinary_steps=0,
        AD_calls=0,
        scope="The captured tracer fields, global numerical advection work, vertical coefficients and other source terms are held fixed. This is a conservative redistribution comparison, without a new native integration or a change to the original gates.",
        specification=specification,
        producer=ref(__file__),
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
