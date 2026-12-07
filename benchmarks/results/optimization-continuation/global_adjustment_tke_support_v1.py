"""Measure the support and magnitude of the saved global TKE feasibility defect."""

import json
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-tke-support-v1"
INNER = np.s_[2:-2, 2:-2]


def summary(deficit, nominal_weight, nominal_wet_total):
    wet = deficit > 0
    return dict(negative_count=int(wet.sum()), maximum_scaled_deficit=float(deficit.max()),
        l1_scaled_deficit=float(deficit.sum()), l2_scaled_deficit=float(np.linalg.norm(deficit)),
        nominal_weighted_mean_scaled_deficit=float(np.sum(deficit * nominal_weight) / nominal_wet_total))


def cohort(mask, first, final, weights):
    total = np.sum(final * weights)
    return dict(interfaces=int(mask.sum()), initial_scaled_deficit=float(first[mask].sum()),
        final_scaled_deficit=float(final[mask].sum()), final_unweighted_deficit_fraction=float(final[mask].sum() / final.sum()),
        final_nominal_mass_fraction=float(np.sum(final[mask] * weights[mask]) / total))


def main():
    began = time.monotonic()
    spec_ref = ref(ROOT / (PREFIX + "-specification.json"))
    spec = json.loads(checked(spec_ref).read_text())
    checked(spec["producer"])
    inputs = {key: json.loads(checked(spec[key]).read_text()) for key in ("preparation", "phase", "prior", "span")}
    prep, phase, prior, span = (inputs[name] for name in ("preparation", "phase", "prior", "span"))
    assert not prep["state_gate_passed"] and not prior["original_physical_gate_passed"]
    assert prep["initial_map_bitwise_repeatable"]
    layout = next(item for item in prep["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json")
    fields = json.loads(checked(layout).read_text())["fields"]
    assert [row["field"] for row in fields] == list(phase["fields"])
    widths = [item["coordinates"] for item in fields]
    limits = np.r_[0, np.cumsum(widths)]
    field_index = [item["field"] for item in fields].index("tke")
    tke_slice = slice(limits[field_index], limits[field_index + 1])
    scale = fields[field_index]["physical_scale"]
    prior_norm = span["combined_direction_norm"]
    assert scale == .001 and prior_norm > 0
    payload = ROOT / "global-adjustment-phase-zero-v2/phase-zero.npz"
    assert spec["phase_arrays"]["sha256"] == phase["sources"][str(payload.relative_to(ROOT))]
    with np.load(checked(spec["phase_arrays"]), allow_pickle=False) as arrays:
        wet = arrays["mask_tke"][INNER]
        np.testing.assert_array_equal(wet, arrays["maskW"][INNER])
        levels = arrays["zt"]
        layer_weights = arrays["dzw"].copy()
        layer_weights[-1] *= .5
        weights = arrays["area_t"][INNER][..., None] * layer_weights
        canonical = arrays["constructed_tke"][INNER]
        final_map = arrays["packed_replay"]
    assert 3 * wet.size == widths[field_index]
    assert 3 * wet.sum() == phase["fields"]["tke"]["active_coordinates"]
    assert np.isfinite(weights).all() and (weights > 0).all()
    assert np.all(np.diff(levels) > 0)
    nominal_total = np.sum(weights[wet])

    samples = prep["samples"]
    assert len(samples) == spec["checkpoint_count"]
    assert sum(Path(row["packed_state"]["path"]).stat().st_size for row in samples) <= spec["maximum_checkpoint_disk_bytes"]
    assert [row["iteration"] for row in samples] == [row["iteration"] for row in prior["records"]]
    records, deficits, expected_inputs = [], [], None
    for sample, prior_row in zip(samples, prior["records"], strict=True):
        with np.load(checked(sample["packed_state"]), allow_pickle=False) as saved:
            state, mapped, controls = [saved[name] for name in ("state", "value", "inputs")]
        if expected_inputs is None:
            expected_inputs = controls.copy()
        np.testing.assert_array_equal(controls, expected_inputs)
        assert state.shape == mapped.shape == (limits[-1],)
        max_residual = np.abs(mapped - state)
        assert max_residual.max() == sample["residual"] == prior_row["root_residual"]
        residual = {}
        for j, field in enumerate(fields):
            name = field["field"]
            local = max_residual[limits[j]:limits[j + 1]]
            evidence = sample["fields"][j]
            assert name == evidence["field"] and local.max() == evidence["maximum_scaled_residual"]
            residual[name] = dict(linf=float(local.max()), l2_squared=float(local @ local))
        tke = state[tke_slice].reshape(*wet.shape, 3)
        difference = max_residual[tke_slice].reshape(*wet.shape, 3)
        assert not tke[~wet].any() and not difference[~wet].any()
        deficit = np.maximum(0, -tke)
        deficits.append(deficit[..., 0])
        current = summary(deficit[..., 0], np.where(wet, weights, 0), nominal_total)
        assert current["negative_count"] == prior_row["prepared"]["negative"]
        assert current["maximum_scaled_deficit"] == prior_row["prepared"]["scaled_distance_to_nonnegative"]
        records.append(dict(iteration=sample["iteration"], root_residual_linf=sample["residual"], fields=residual,
            current_tke=current, minimum_L2_correction_all_three_tke_slots=float(np.linalg.norm(deficit.ravel())),
            current_interfaces_outside_prior_direction_linf=int(np.count_nonzero(deficit[..., 0] > prior_norm)),
            tke_history_coordinates_outside_prior_direction_linf=int(np.count_nonzero(deficit > prior_norm)),
            maximum_current_tke_map_residual_on_negative=float(difference[..., 0][deficit[..., 0] > 0].max()),
            maximum_current_tke_map_residual_on_other_wet=float(difference[..., 0][wet & (deficit[..., 0] == 0)].max())))
    np.testing.assert_array_equal(mapped, final_map)
    np.testing.assert_array_equal(tke * scale, canonical)
    first, final = deficits[0], deficits[-1]
    always = np.logical_and.reduce([row > 0 for row in deficits])
    says = prior["wet_interfaces_negative_at_every_sample"]
    assert always.sum() == says
    bands = dict(always_negative=always, intermittently_negative_both_endpoints=(first > 0) & (final > 0) & ~always,
        newly_negative_at_final=(first == 0) & (final > 0), no_longer_negative=(first > 0) & (final == 0))
    cohorts = {name: cohort(mask, first, final, weights) for name, mask in bands.items()}
    for key, array in (("initial", first), ("final", final)):
        assert sum(row[key + "_scaled_deficit"] for row in cohorts.values()) == np.sum(array) or np.isclose(
            sum(row[key + "_scaled_deficit"] for row in cohorts.values()), np.sum(array), rtol=1e-14)
    per_level = [
        dict(level=int(k), tracer_coordinate_m=float(level), persistent_interfaces=int(always[..., k].sum()),
            initial_negative=int(np.count_nonzero(first[..., k])), final_negative=int(np.count_nonzero(final[..., k])),
            final_deficit_fraction=float(final[..., k].sum() / final.sum()),
            final_nominal_mass_fraction=float(np.sum(final[..., k] * weights[..., k]) / np.sum(final * weights)))
        for k, level in enumerate(levels)
    ]
    total_deficit_growth = final.sum() - first.sum()
    result = dict(status="verified_saved_preparation_tke_support", specification=spec_ref, producer=ref(__file__),
        records=records, cohorts=cohorts, final_depth_distribution=per_level, prior_maximum_direction_norm=prior_norm,
        final_persistent_deficit_increase_fraction=float((final[always] - first[always]).sum() / total_deficit_growth),
        final_to_initial_unweighted_l1_ratio=float(final.sum() / first.sum()),
        final_to_initial_nominal_weighted_ratio=float(np.sum(final * weights) / np.sum(first * weights)),
        original_root_accepted=False, original_physical_gate_passed=False,
        ordinary_steps=0, AD_calls=0, optimization_calls=0, host_seconds=time.monotonic()-began)
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
