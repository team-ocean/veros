"""Locate the tracer contribution to the unchanged annual root gate."""

import json
import time
from pathlib import Path

import numpy as np
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-surface-work-residual-support-v1"


def load(item):
    return json.loads(checked(item).read_text())


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    audit = load(spec["annual_check"])
    run = load(load(audit["specification"])["seasonal_run"])
    options = load(run["specification"])
    settings = load(options["preparation"])
    assert audit["annual_residual"]["maximum"] == run["annual_residual"]
    layout_item = next(
        item for item in settings["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json"
    )
    with (
        np.load(checked(options["seasonal_state"]), allow_pickle=False) as start,
        np.load(checked(run["annual_endpoint"]), allow_pickle=False) as finish,
        np.load(checked(run["steps"][0]["source_stages"]["iso_temp"]), allow_pickle=False) as phase,
    ):
        wet = phase["wet"][2:-2, 2:-2]
        volume = phase["area"][..., None] * phase["dzt"] * phase["hfacT"]
        np.testing.assert_array_equal(volume > 0, wet)
        zt = phase["zt"]
        origin, ending = start["state"], finish["state"]
    offset = 0
    rows = {}
    for row in load(layout_item)["fields"]:
        end = offset + row["coordinates"]
        field = row["field"]
        if field in {"temp", "salt"}:
            before = origin[offset:end].reshape(*wet.shape, 3) * row["physical_scale"]
            after = ending[offset:end].reshape(*wet.shape, 3) * row["physical_scale"]
            difference = after - before
            position = np.unravel_index(np.argmax(np.abs(difference)), difference.shape)
            change = difference[..., 0]
            np.testing.assert_allclose(
                abs(difference[position]) / row["physical_scale"],
                next(
                    entry["maximum_scaled"] for entry in audit["annual_residual"]["fields"] if entry["field"] == field
                ),
                rtol=2e-13,
                atol=1e-14,
            )
            assert wet[position[:3]]
            rows[field] = dict(
                owned_index=[int(i) for i in position[:3]],
                history_slot=int(position[-1]),
                depth_m=float(zt[position[2]]),
                initial=float(before[position]),
                annual_end=float(after[position]),
                change=float(difference[position]),
                physical_unit="g/kg" if field == "salt" else "degC",
                wet_current_absolute_percentiles=dict(
                    zip(
                        ("p50", "p90", "p95", "p99"),
                        np.percentile(np.abs(change[wet]), [50, 90, 95, 99]).tolist(),
                        strict=True,
                    )
                ),
                wet_current_volume_weighted_mean=float(np.sum(volume * change) / np.sum(volume)),
                wet_current_volume_weighted_rms=float(np.sqrt(np.sum(volume * change**2) / np.sum(volume))),
            )
        offset = end
    assert offset == origin.size == ending.size
    result = dict(
        status="verified_annual_tracer_residual_support",
        tracer_residuals=rows,
        host_seconds=time.monotonic() - started,
        ordinary_steps=0,
        AD_calls=0,
        specification=specification,
        producer=ref(__file__),
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
