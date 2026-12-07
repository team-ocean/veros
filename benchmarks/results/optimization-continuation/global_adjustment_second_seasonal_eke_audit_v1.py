"""Reconcile EKE growth at the wet cell that sets the annual residual."""

import json
import time
from pathlib import Path

import numpy as np
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-second-seasonal-eke-audit-v1"
SOURCES = ("gm", "horizontal_friction", "skew", "horizontal_tracer_mixing", "isoneutral")
TRANSPORT = ("implicit_vertical_diffusion", "horizontal_diffusion", "advection")


def load(item):
    return json.loads(checked(item).read_text())


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    run = load(spec["witness_run"])
    options = load(run["specification"])
    baseline = load(options["second_cycle_baseline"])
    original_audit = load(options["second_cycle_audit"])
    witness = original_audit["residual_spatial_support"]["eke"]
    position = tuple(options["eke_witness_owned_index"])
    assert tuple(witness["maximum_owned_index"]) == position and witness["history_slot"] == 0
    assert run["status"] == baseline["status"] == "completed_seasonal_transfer"
    assert run["ordinary_steps"] == baseline["ordinary_steps"] == 360
    assert options["seasonal_state"] == load(baseline["specification"])["seasonal_state"]
    with (
        np.load(checked(run["annual_endpoint"]), allow_pickle=False) as latest,
        np.load(checked(baseline["annual_endpoint"]), allow_pickle=False) as prior,
    ):
        np.testing.assert_array_equal(prior["inputs"], latest["inputs"])
        state_difference = float(np.max(np.abs(latest["state"] - prior["state"])))
        assert state_difference <= spec["cross_program_packed_tolerance"]
    fields = ("raw_minimum_m2_s2", "final_minimum_m2_s2", "eke_minimum_m2_s2")
    maximum_energy_minimum_difference = 0.0
    for old, new in zip(baseline["steps"], run["steps"], strict=True):
        assert old["step"] == new["step"] and old.get("failure_gate") == new.get("failure_gate")
        maximum_energy_minimum_difference = max(
            maximum_energy_minimum_difference, *(abs(new[key] - old[key]) for key in fields)
        )
    assert maximum_energy_minimum_difference <= spec["cross_program_energy_tolerance_m2_s2"]
    records = [row["eke_source_budget"] for row in run["steps"]]
    data = {
        field.removeprefix("focal_"): np.array([row[field] for row in records], dtype=np.float64)
        for field in records[0]
        if field.startswith("focal_")
    }
    np.testing.assert_array_equal(data["incoming"][1:], data["final"][:-1])
    np.testing.assert_array_equal(data["K_iso"], data["K_gm"])
    np.testing.assert_allclose(
        [data["incoming"][0], data["final"][-1]],
        witness["values_by_year"][1:],
        rtol=0,
        atol=spec["cross_program_energy_tolerance_m2_s2"],
    )
    tolerance = spec["stage_budget_tolerance_m2_s2"]
    source_delta = sum(data[key] for key in SOURCES)
    residuals = dict(
        rhs=data["rhs"] - data["incoming"] - source_delta,
        implicit=data["raw"] - data["rhs"] - data["implicit_vertical_diffusion"] - data["implicit_damping"],
        horizontal=data["after_horizontal"] - data["raw"] - data["horizontal_diffusion"],
        final=data["final"] - data["after_horizontal"] - data["advection"],
    )
    defects = {key: float(np.max(np.abs(value))) for key, value in residuals.items()}
    assert max(defects.values()) <= tolerance
    increments = {
        name: float(np.sum(data[name], dtype=np.longdouble)) for name in (*SOURCES, "implicit_damping", *TRANSPORT)
    }
    source_after_damping = sum(increments[name] for name in (*SOURCES, "implicit_damping"))
    net_import = sum(increments[name] for name in TRANSPORT)
    change = float(data["final"][-1] - data["incoming"][0])
    defect = change - net_import - source_after_damping
    assert abs(defect) < tolerance * len(records)
    quarters = []
    for begin in range(0, 360, 90):
        end = begin + 90
        quarters.append(
            dict(
                end_day=end,
                change_m2_s2=float(data["final"][end - 1] - data["incoming"][begin]),
                signed_increments_m2_s2={
                    name: float(np.sum(data[name][begin:end], dtype=np.longdouble)) for name in increments
                },
            )
        )
    report = dict(
        status="verified_annual_eke_witness_budget",
        owned_index=list(position),
        annual_change_m2_s2=change,
        signed_increments_m2_s2=increments,
        local_sources_after_damping_m2_s2=source_after_damping,
        net_import_m2_s2=net_import,
        annual_closure_defect_m2_s2=defect,
        maximum_stage_defects_m2_s2=defects,
        maximum_annual_packed_difference=state_difference,
        maximum_energy_minimum_difference_m2_s2=maximum_energy_minimum_difference,
        coupled_diffusivity_range_m2_s=[float(data["K_iso"].min()), float(data["K_iso"].max())],
        quarter_budgets=quarters,
        scope="This closes the native EKE equation at one wet fixed cell over the second revised year. The signed isoneutral and skew entries are native rates and are not an independent campaign-wide energetic or closure attribution.",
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
