"""Bound the archived column budgets after rerouting only surface tracer work."""

import json
from pathlib import Path
import time

import numpy as np

from global_adjustment_funding_coverage_v2 import proof_sources
from passage_prescribed_density_runtime_v1 import checked, ref


ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-boundary-rerouting-bound-v1"
LD = np.longdouble


def load(source):
    return json.loads(checked(source).read_text())


def reconstruct_bound(parent, observed, settings, rho, margin):
    layout = next(
        item for item in parent["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json"
    )
    extents = {}
    start = 0
    for field in load(layout)["fields"]:
        end = start + field["coordinates"]
        extents[field["field"]] = (slice(start, end), LD(str(field["physical_scale"])))
        start = end

    spec = load(SPECIFICATION)
    with np.load(checked(spec["phase_arrays"]), allow_pickle=False) as phase:
        wet = phase["maskW"][2:-2, 2:-2]
        area = phase["area_t"][2:-2, 2:-2].astype(LD)
        width = phase["dzw"].astype(LD)
        width[-1] /= 2
        np.testing.assert_array_equal(wet, phase["maskT"][2:-2, 2:-2])
    assert np.all(np.diff(wet.astype(int), axis=2) >= 0)
    full = wet & (np.cumsum(wet, axis=2) > 1)

    def history(value, name, slot):
        extent, scale = extents[name]
        return value[extent].reshape(*wet.shape, 3)[..., slot].astype(LD) * scale

    with (
        np.load(checked(parent["samples"][-1]["packed_state"]), allow_pickle=False) as old,
        np.load(checked(observed["projected_map"]), allow_pickle=False) as mapped,
    ):
        initial = np.maximum(0, history(old["state"], "tke", 0))
        old_tendency = history(old["state"], "dtke", 1)
        tendency = history(mapped["value"], "dtke", 1)
        final = history(mapped["value"], "tke", 0)
    ab = LD(str(settings["AB_eps"]))
    clamped = final - settings["dt_tracer"] * ((LD("1.5") + ab) * tendency - (LD("0.5") + ab) * old_tendency)
    damping_limit = settings["dt_mom"] * settings["c_eps"] * np.sqrt(initial) / settings["mxl_min"]

    def upper_bound(buffer):
        upper = clamped + buffer
        positive = wet * width * np.maximum(upper, 0) * (1 + damping_limit)
        negative = full * width * np.minimum(upper, 0)
        return np.sum(positive + negative, axis=2) * area * rho

    return area, upper_bound(margin), upper_bound(10 * margin)


def main():
    started = time.monotonic()
    spec = load(SPECIFICATION)
    checked(spec["producer"])
    previous_spec = load(spec["original_bound_specification"])
    previous = load(spec["original_bound"])
    parent = load(previous_spec["preparation"])
    observed = load(load(previous_spec["projected_replay"])["report"])
    worked = load(spec["surface_coverage"])
    rho = LD(str(load(previous_spec["phase_native"])["settings"]["rho_0"]))
    settings = proof_sources(parent, previous_spec)
    margin = LD(str(previous_spec["reconstruction_error_bound_m2_per_s2"]))
    area, upper, wider = reconstruct_bound(parent, observed, settings, rho, margin)
    positions = np.asarray(previous["certified_owned_horizontal_indices"])
    np.testing.assert_array_equal(np.argwhere(upper < 0), positions)
    x, y = positions.T
    baseline = upper[x, y]
    np.testing.assert_allclose(-baseline.sum(), previous["guaranteed_deficit_energy_equivalent_J"], rtol=2e-15)
    columns = worked["certified_columns"]
    assert [row["owned_index"] for row in columns] == positions.tolist()
    wind = np.array([row["wind_w_m2"] for row in columns], dtype=LD)
    gap_lo, gap_hi = np.array([row["padded_sign_interval_w_m2"] for row in columns], dtype=LD).T
    # Add an upper envelope for the removed debit, independently of the sign of that debit.
    dt = settings["dt_mom"]
    transfer_upper = (gap_hi + wind) * dt * area[x, y]
    transfer_wider = transfer_upper + (gap_hi - gap_lo) * 10 * dt * area[x, y]
    revised = baseline + transfer_upper
    sensitivity_check = wider[x, y] + transfer_wider
    assert np.all(sensitivity_check >= revised)

    for label, saved_column in load(previous_spec["two_column_screen"])["columns"].items():
        index = tuple(observed["columns"][int(label == "comparison")])
        assert upper[index] >= saved_column["net_rhs_equivalent_J"]
    remaining = revised < 0
    result = dict(
        status="verified_frozen_boundary_rerouting_bound",
        original_certified_columns=len(columns),
        still_certified_columns=int(remaining.sum()),
        still_certified_with_wider_margins=int((sensitivity_check < 0).sum()),
        guaranteed_residual_energy_j=float(-np.sum(revised[remaining])),
        still_certified=[
            dict(
                owned_index=row["owned_index"],
                revised_rhs_upper_bound_j=float(value),
                zero_incoming_tke=row["zero_incoming_tke"],
            )
            for row, value in zip(columns, revised, strict=True)
            if value < 0
        ],
        scope="The original certified columns at fixed phase-zero state and coefficients. Rerouting transfers only the archived signed surface tracer work out of TKE. A negative upper bound certifies remaining shortage. A nonnegative upper bound leaves feasibility unresolved.",
        ordinary_steps=0,
        AD_calls=0,
        specification=SPECIFICATION,
        producer=ref(__file__),
        host_seconds=time.monotonic() - started,
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    SPECIFICATION = ref(ROOT / (PREFIX + "-specification.json"))
    main()
