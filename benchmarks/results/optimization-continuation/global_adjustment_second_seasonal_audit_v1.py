"""Verify same-phase residuals and close the original tracer witnesses' budgets."""

import json
import time
from pathlib import Path

import numpy as np
from global_adjustment_linked_annual_check_v1 import annual_residual, load, source_checks
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-second-seasonal-audit-v1"


def summarize_residuals(before, start, end, layout, wet, tracer_volume, eke_volume, depths, rho):
    start_index = 0
    summaries = {}
    for row in layout:
        end_index = start_index + row["coordinates"]
        name = row["field"]
        if name in ("temp", "salt", "eke"):
            units = row["physical_scale"]
            previous, initial, final = (
                value[start_index:end_index].reshape(*wet.shape, 3) * units for value in (before, start, end)
            )
            change_first, change_second = initial - previous, final - initial
            site = np.unravel_index(np.argmax(np.abs(change_second)), change_second.shape)
            assert wet[site[:3]]
            field = change_second[..., 0]
            volume = eke_volume if name == "eke" else tracer_volume
            first_size = np.abs(change_first[..., 0])
            second_size = np.abs(field)
            largest_first = wet & (first_size > np.percentile(first_size[wet], 99))
            largest_second = wet & (second_size > np.percentile(second_size[wet], 99))
            summaries[name] = dict(
                maximum_owned_index=[int(i) for i in site[:3]],
                history_slot=int(site[3]),
                depth_m=float(depths[site[2]]),
                values_by_year=[float(a[site]) for a in (previous, initial, final)],
                change_first_at_second_maximum=float(change_first[site]),
                change_second_at_maximum=float(change_second[site]),
                second_wet_current_p95=float(np.percentile(second_size[wet], 95)),
                second_wet_current_volume_weighted_rms=float(np.sqrt(np.sum(volume * field**2) / np.sum(volume))),
                cells_in_both_upper_percentiles=int((largest_first & largest_second).sum()),
                cells_in_second_upper_percentile=int(largest_second.sum()),
            )
            if name == "eke":
                summaries[name]["global_current_inventory_j_by_year"] = [
                    float(rho * np.sum(volume * value[..., 0], dtype=np.longdouble))
                    for value in (previous, initial, final)
                ]
        start_index = end_index
    assert start_index == before.size == start.size == end.size
    return summaries


def tracer_witnesses(steps, options, start, end, layout, shape):
    results = {}
    offset = 0
    coordinates = options["diagnostic_owned_indices"]
    for row in layout:
        last = offset + row["coordinates"]
        name = row["field"]
        if name in coordinates:
            index = (*coordinates[name], 0)
            lhs = float(start[offset:last].reshape(*shape, 3)[index] * row["physical_scale"])
            rhs = float(end[offset:last].reshape(*shape, 3)[index] * row["physical_scale"])
            budget = [item["focal_tracer_budget"][name] for item in steps]
            np.testing.assert_array_equal(
                [row["ending"] for row in budget[:-1]], [row["incoming"] for row in budget[1:]]
            )
            np.testing.assert_allclose([budget[0]["incoming"], budget[-1]["ending"]], [lhs, rhs], rtol=0, atol=1e-12)
            terms = {
                key: float(np.sum([row[key] for row in budget], dtype=np.longdouble))
                for key in ("advection", "isoneutral_and_skew", "vertical_mixing")
            }
            defect = (rhs - lhs) - sum(terms.values())
            assert abs(defect) < 1e-11
            results[name] = dict(
                owned_index=coordinates[name],
                initial=lhs,
                second_annual_end=rhs,
                change=rhs - lhs,
                process_increments=terms,
                independently_recovered_defect=defect,
                maximum_step_budget_defect=max(abs(row["tracer_budget_defect"]) for row in budget),
            )
        offset = last
    return results


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    second = load(spec["second_run"])
    options = load(second["specification"])
    first = load(options["first_revised_cycle"])
    earlier = load(first["specification"])
    preparation = load(options["preparation"])
    assert options["seasonal_state"] == first["annual_endpoint"]
    assert (
        second["status"] == "completed_seasonal_transfer" and second["ordinary_steps"] == first["ordinary_steps"] == 360
    )
    assert second["input_projection"]["correction_linf"] == 0
    assert second["model_setting_changes"] == first["model_setting_changes"]
    assert options["original_root_residual_threshold"] == earlier["original_root_residual_threshold"]
    for row in second["steps"]:
        assert (
            min(
                row["raw_minimum_m2_s2"],
                row["eke_source_budget"]["raw_minimum"],
                row["final_minimum_m2_s2"],
                row["eke_minimum_m2_s2"],
            )
            > 0
        )
        assert row["maximum_surface_tke_correction_m3_s3"] == 0 and row["transport_inventory"]["passes"]
    initial_residual = annual_residual(first, earlier, preparation)
    residual = annual_residual(second, options, preparation)
    criteria = load(load(spec["prior_finite_balance"])["specification"])
    samples = source_checks(second, preparation, options, criteria)
    layout_item = next(
        item for item in preparation["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json"
    )
    layout = load(layout_item)["fields"]
    with (
        np.load(checked(earlier["seasonal_state"]), allow_pickle=False) as year_zero,
        np.load(checked(options["seasonal_state"]), allow_pickle=False) as year_one,
        np.load(checked(second["annual_endpoint"]), allow_pickle=False) as year_two,
        np.load(checked(second["steps"][0]["arrays"]), allow_pickle=False) as geometry,
        np.load(checked(second["steps"][0]["source_stages"]["iso_temp"]), allow_pickle=False) as tracers,
    ):
        np.testing.assert_array_equal(year_zero["inputs"], year_two["inputs"])
        wet = geometry["water"]
        tracer_volume = tracers["area"][..., None] * tracers["hfacT"] * tracers["dzt"]
        np.testing.assert_array_equal(wet, tracer_volume > 0)
        a, b, c = (archive["state"] for archive in (year_zero, year_one, year_two))
        support = summarize_residuals(
            a,
            b,
            c,
            layout,
            wet,
            tracer_volume,
            geometry["volume"],
            tracers["zt"],
            preparation["model_settings"]["rho_0"],
        )
        focal = tracer_witnesses(second["steps"], options, b, c, layout, wet.shape)
    observations = []
    first_months = {row["step"]: row["observables"] for row in first["steps"] if "observables" in row}
    for row in second["steps"]:
        if "observables" in row:
            first_month = first_months[row["step"]]
            observations.append(
                dict(
                    end_day=row["step"],
                    difference_by_quantity={k: v - first_month[k] for k, v in row["observables"].items()},
                )
            )
    assert len(observations) == 12
    result = dict(
        status="verified_second_seasonal_cycle",
        first_cycle_residual=initial_residual,
        second_cycle_residual=residual,
        original_root_residual_threshold=options["original_root_residual_threshold"],
        residual_spatial_support=support,
        original_tracer_witness_budgets=focal,
        month_matched_second_minus_first=observations,
        sampled_source_budgets=samples,
        ordinary_steps=0,
        AD_calls=0,
        scope="Two same-phase maps of the same revised model. The first cycle includes initial TKE projection and the second uses the resulting endpoint. The budget at the tracer witnesses is local and does not attribute the global annual residual.",
        host_seconds=time.monotonic() - started,
        specification=specification,
        producer=ref(__file__),
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
