"""Check saved EKE histories and trace the first withheld endpoint failure."""

import json
import time
from pathlib import Path

import numpy as np
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-eke-admission-v1"


def load(item):
    return json.loads(checked(item).read_text())


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    failure = load(spec["withheld_result"])
    experiment = load(failure["specification"])
    preparation = load(experiment["preparation"])
    margin = experiment["sign_margin_m2_s2"]
    layout_item = next(
        item for item in preparation["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json"
    )
    offset = 0
    fields = {}
    for row in load(layout_item)["fields"]:
        end = offset + row["coordinates"]
        fields[row["field"]] = (slice(offset, end), row["physical_scale"])
        offset = end
    with np.load(checked(experiment["phase_arrays"]), allow_pickle=False) as archive:
        wet = archive["maskW"][2:-2, 2:-2]
    records = []
    before = None
    failed_lane = failure["lanes"][1]
    assert failed_lane["failure_gate"] == "eke_positivity" and len(failed_lane["steps"]) == 1
    for sample in preparation["samples"]:
        with np.load(checked(sample["packed_state"]), allow_pickle=False) as archive:
            packed = archive["state"]
        assert packed.size == offset
        e_slice, e_scale = fields["eke"]
        t_slice, t_scale = fields["tke"]
        eke = packed[e_slice].reshape(*wet.shape, 3) * e_scale
        tke = packed[t_slice].reshape(*wet.shape, 3) * t_scale
        assert np.isfinite(eke[wet]).all()
        counts = np.count_nonzero(eke[wet] < -margin, axis=0)
        zero_columns = wet[..., -1] & ~np.any(wet & (tke[..., 0] > 0), axis=2)
        records.append(
            dict(
                iteration=sample["iteration"],
                negative_eke_levels_by_slot=counts.tolist(),
                minimum_eke_by_slot_m2_s2=eke[wet].min(axis=0).tolist(),
                zero_tke_columns_after_projection=int(zero_columns.sum()),
            )
        )
        if sample["iteration"] == failed_lane["iteration"]:
            before = eke[..., 0]
    assert before is not None
    with np.load(checked(failed_lane["steps"][0]["arrays"]), allow_pickle=False) as archive:
        after = archive["eke"]
        np.testing.assert_array_equal(wet, archive["water"])
        volume = archive["volume"]
    old_negative = wet & (before < -margin)
    final_negative = wet & (after < -margin)
    persistent = old_negative & final_negative
    new = final_negative & ~old_negative
    assert final_negative.sum() == failed_lane["steps"][0]["eke_negative_levels"]
    eligible = [row for row in records if min(row["minimum_eke_by_slot_m2_s2"]) >= 0]
    assert eligible
    rho = preparation["model_settings"]["rho_0"]
    report = dict(
        status="verified_inherited_eke_signs_and_screen",
        records=records,
        earliest_nonnegative_eke_iteration=eligible[0]["iteration"],
        original_withheld_endpoint=dict(
            incoming_negative_levels=int(old_negative.sum()),
            final_negative_levels=int(final_negative.sum()),
            inherited_negative_locations=int(persistent.sum()),
            newly_negative_locations=int(new.sum()),
            incoming_negative_eke_inventory_j=float(rho * np.sum(volume[old_negative] * before[old_negative])),
            final_negative_eke_inventory_j=float(rho * np.sum(volume[final_negative] * after[final_negative])),
        ),
        ordinary_steps=0,
        AD_calls=0,
        host_seconds=time.monotonic() - started,
        specification=specification,
        producer=ref(__file__),
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
