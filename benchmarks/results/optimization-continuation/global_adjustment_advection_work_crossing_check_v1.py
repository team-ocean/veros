"""Verify the repeated prefix and the signed work budget through the crossing."""

import json
import time
from pathlib import Path

import numpy as np
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-advection-work-crossing-check-v1"


def load(item):
    return json.loads(checked(item).read_text())


def step_ledger(data, momentum, rho, c_eps):
    wet = data["water"]
    width = data["occupied_width"]
    wvolume = data["volume"] * data["nominal_width"] / width
    actual = data["P_diss_adv"] * wvolume
    requested = float(data["global_power"])
    discrepancy = np.sum(actual, dtype=np.longdouble) - requested
    assert abs(discrepancy) <= 64 * np.finfo(float).eps * abs(requested)
    raw = data["sol"]
    damping = momentum * c_eps * data["sqrttke"] / data["mwave"]
    column_defect = np.sum(np.where(wet, width * ((1 + damping) * raw - data["rhs"]), 0), axis=-1)
    assert np.max(np.abs(column_defect)) < 1e-10
    return dict(
        total_requested_j=requested * momentum * rho,
        total_allocated_j=float(np.sum(actual, dtype=np.longdouble) * momentum * rho),
        surface_allocated_j=float(np.sum(actual[..., -1], dtype=np.longdouble) * momentum * rho),
        surface_clamp_j=float(np.sum(data["volume"][..., -1] * np.maximum(-raw[..., -1], 0)) * rho),
        maximum_implicit_column_defect_m3_s2=float(np.max(np.abs(column_defect))),
    )


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    short = load(spec["short_rollout"])
    extended = load(spec["extended_rollout"])
    assert short["status"] == "completed_advection_work_rollout"
    assert extended["status"] in {"completed_advection_work_rollout", "observed_advection_work_failure"}
    prefix = short["lanes"][0]["steps"]
    steps = extended["lanes"][0]["steps"]
    assert len(steps) == extended["ordinary_steps"] and len(steps) >= len(prefix)
    configuration = load(extended["specification"])
    assert configuration["short_rollout"] == spec["short_rollout"]
    values = load(configuration["preparation"])["model_settings"]
    ledgers = []
    arrays_compared = 0
    for step in steps:
        with np.load(checked(step["arrays"]), allow_pickle=False) as data:
            index = step["step"] - 1
            if index < len(prefix):
                with np.load(checked(prefix[index]["arrays"]), allow_pickle=False) as baseline:
                    assert set(data.files) == set(baseline.files)
                    for field in data.files:
                        np.testing.assert_array_equal(data[field], baseline[field], err_msg=field)
                    arrays_compared += len(data.files)
            ledger = step_ledger(data, values["dt_mom"], values["rho_0"], values["c_eps"])
        ledgers.append(dict(step=step["step"], **ledger))
    direct = next((point["step"] for point in ledgers if point["total_requested_j"] < 0), None)
    debit = sum(max(point["total_requested_j"], 0) for point in ledgers)
    credit = sum(min(point["total_requested_j"], 0) for point in ledgers)
    report = dict(
        status="verified_work_crossing_ledger",
        rollout_status=extended["status"],
        first_credit_step=direct,
        repeated_steps_bitwise=len(prefix),
        repeated_arrays_bitwise=arrays_compared,
        integrated_debit_j=debit,
        integrated_credit_j=credit,
        maximum_step_paid_minus_requested_j=max(abs(p["total_allocated_j"] - p["total_requested_j"]) for p in ledgers),
        ledgers=ledgers,
        host_seconds=time.monotonic() - started,
        ordinary_steps=0,
        AD_calls=0,
        specification=specification,
        producer=ref(__file__),
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
