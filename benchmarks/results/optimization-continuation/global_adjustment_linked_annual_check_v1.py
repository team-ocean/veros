"""Verify the annual endpoint, matched observables and sampled source budgets."""

import json
import time
from pathlib import Path

import numpy as np
from global_adjustment_seasonal_eke_balance_v2 import balance
from global_adjustment_seasonal_iso_balance_v1 import recover
from global_adjustment_tke_projection_v1 import project
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-linked-annual-check-v1"


def load(item):
    return json.loads(checked(item).read_text())


def annual_residual(run, options, preparation):
    layout_item = next(
        item for item in preparation["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json"
    )
    layout = load(layout_item)["fields"]
    with (
        np.load(checked(options["seasonal_state"]), allow_pickle=False) as start,
        np.load(checked(run["annual_endpoint"]), allow_pickle=False) as end,
    ):
        np.testing.assert_array_equal(end["inputs"], start["inputs"])
        origin = project(preparation, start["state"], {})
        difference = end["state"] - origin
    fields = []
    offset = 0
    for row in layout:
        end = offset + row["coordinates"]
        maximum = float(np.max(np.abs(difference[offset:end])))
        fields.append(
            dict(field=row["field"], maximum_scaled=maximum, maximum_physical=maximum * row["physical_scale"])
        )
        offset = end
    assert offset == difference.size
    worst = max(fields, key=lambda row: row["maximum_scaled"])
    assert worst["maximum_scaled"] == run["annual_residual"]
    return dict(maximum=worst["maximum_scaled"], worst_field=worst["field"], fields=fields)


def observation_comparison(run, archive, fixed):
    reference = next(row for row in archive["years"] if row["year"] == run["archived_year"] + 1)
    earlier = {row["step"]: row["observables"] for row in fixed["steps"] if "observables" in row}
    series = []
    for row in run["steps"]:
        if "observables" not in row:
            continue
        end_day = row["step"]
        assert end_day % 30 == 0
        old = reference["monthly_observations"][end_day // 30 - 1]
        native = row["observables"]
        series.append(
            dict(
                end_day=end_day,
                revised=native,
                difference_from_legacy={
                    key: value - old[archive["observable_indices"][key]] for key, value in native.items()
                },
                difference_from_projected_fixed_diffusivity={
                    key: value - earlier[end_day][key] for key, value in native.items()
                }
                if end_day in earlier
                else None,
            )
        )
    return series


def source_checks(run, preparation, options, criteria):
    settings = preparation["model_settings"]
    target = tuple(options["witness_owned_index"])
    sample = []
    for row in run["steps"]:
        if "source_stages" not in row:
            continue
        source = row["source_stages"]
        with (
            np.load(checked(row["arrays"]), allow_pickle=False) as tracers,
            np.load(checked(source["eke_split"]), allow_pickle=False) as stages,
        ):
            eco = balance(stages, tracers, settings, options["sign_margin_m2_s2"])
            result = dict(
                step=row["step"],
                forcing_day=row["forcing_day"],
                stage_negative_levels=eco["stage_negative_levels"],
                maximum_implicit_column_defect_m3_s2=eco["maximum_implicit_column_defect_m3_s2"],
                minimum_wet_rhs_column_integral_m3_s2=eco["minimum_wet_rhs_column_integral_m3_s2"],
                witnessed_eke_deficits=eco["witnesses"],
            )
            if "iso_temp" in source:
                with (
                    np.load(checked(source["iso_temp"]), allow_pickle=False) as t,
                    np.load(checked(source["iso_salt"]), allow_pickle=False) as s,
                ):
                    finite = recover(t, s, tracers, preparation, options, criteria, target, tracers["water"])
                result.update(
                    finite_enthalpy_change_j=finite["total_finite_enthalpy_change_j"],
                    finite_enthalpy_closure_defect_j=finite["remaining_global_enthalpy_defect_j"],
                    native_eke_isoneutral_charge_j=row["eke_source_budget"]["signed_isoneutral_charge_j"],
                    prior_witness_finite_charge_m2_s2=finite["witness"]["finite_charge_m2_s2"],
                )
        sample.append(result)
    return sample


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    run = load(spec["annual_run"])
    options = load(run["specification"])
    preparation = load(options["preparation"])
    archive = load(options["seasonal_archive"])
    finite = load(spec["prior_finite_balance"])
    criteria = load(finite["specification"])
    fixed = load(spec["projected_fixed_replay"])
    assert run["status"] in {"completed_seasonal_transfer", "observed_seasonal_transfer_failure"}
    assert run["model_setting_changes"] == {"enable_eke_isopycnal_diffusion": True}
    residual = None
    if "annual_endpoint" in run:
        assert run["ordinary_steps"] == 360
        residual = annual_residual(run, options, preparation)
    series = observation_comparison(run, archive, fixed)
    samples = source_checks(run, preparation, options, criteria)
    report = dict(
        status="verified_linked_seasonal_run",
        ordinary_steps_in_verifier=0,
        AD_calls=0,
        rollout_status=run["status"],
        verified_native_steps=run["ordinary_steps"],
        annual_residual=residual,
        original_root_residual_threshold=options["original_root_residual_threshold"],
        monthly_observables=series,
        sampled_source_budgets=samples,
        scope="The matched fixed-diffusivity comparison shares the projected initial state and other research changes. The longer legacy series uses its original initialization and closure, so its differences reflect the combined intervention. Neither comparison is an independent climate or sensitivity reference.",
        specification=specification,
        producer=ref(__file__),
        host_seconds=time.monotonic() - started,
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
