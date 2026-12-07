"""Test a section-uniform shift conditioned on the archived reservoir storage."""

import json
from pathlib import Path
import time

import numpy as np

from passage_transport_attribution_v1 import LD, ROOT, arrays, close, digest, load
from passage_transport_history_v1 import report_errors, section_series


PREFIX = "passage-transport-storage-v1"


def main():
    started = time.monotonic()
    spec_path = ROOT / f"{PREFIX}-specification.json"
    spec = json.loads(spec_path.read_text())
    assert spec["producer_sha256"] == digest(Path(__file__))
    history, check = (load(spec[name]) for name in ("history", "verification"))
    assert check["status"] == "independently_verified_passage_transport_history"
    assert check["sources"][Path(spec["history"]["path"]).name] == spec["history"]["sha256"]
    history_spec = load(dict(path="passage-transport-history-v1-specification.json", sha256=history["specification_sha256"]))
    endpoint = load(history_spec["endpoint"])
    old_spec = load(dict(path="passage-transport-attribution-v1-specification.json", sha256=endpoint["specification_sha256"]))
    decision, validation = (load(old_spec[name]) for name in ("momentum_decision", "density_verification"))
    native = load(load(decision["full_window_budget"])["parent"])
    assert native["status"] == "measured" and not validation["spatial_screen_passed"]
    rows = native["runs"]
    count, dt = history_spec["steps"], LD(history_spec["dt_seconds"])
    assert len(rows) == 2 and [r["horizontal_refinement"] for r in rows] == [2, 4]
    face = 6 * rows[0]["horizontal_refinement"] + 1
    with arrays(rows[0]["initial"]) as data:
        area = data["dyt"][2:-2, None].astype(LD) * data["dzt"].astype(LD) * data["hfacU"][face, 2:-2]
    with arrays(rows[0]["work_velocity_archive"]) as saved:
        coarse = np.stack([saved[f"u-{i:03d}"][face, 2:-2].astype(LD) for i in range(count)])
    wet = area > 0
    weighted_area = area.sum(axis=-1, keepdims=True)
    sum_area = area.sum()

    def shear(data, key):
        dv = np.cumsum(dt * data[key].sum(axis=1), axis=0)
        mean = (dv * area).sum(axis=-1, keepdims=True) / np.where(weighted_area > 0, weighted_area, 1)
        return (dv - mean) * wet

    with arrays(decision["fields"][1]) as operator, arrays(decision["fields"][2]) as footprint:
        np.testing.assert_array_equal(operator["area"], area)
        np.testing.assert_array_equal(footprint["area"], area)
        same = shear(operator, "AB-same-field-operator")
        normal = shear(footprint, "AB-normal-footprint")
    baseline = section_series(coarse, area)
    target = np.asarray(history["fine_transport_sv"], dtype=LD)
    close(baseline, history["transport_sv"]["coarse"])
    close(section_series(coarse + same, area), history["transport_sv"]["same_field_shear"])
    close(section_series(coarse + normal, area), history["transport_sv"]["normal_footprint_shear"])
    storage = np.array([[sample["flow_sv"][4] for sample in row["samples"]] for row in rows], dtype=LD)
    net = np.stack((baseline[:, 0] - baseline[:, 1], target[:, 0] - target[:, 1]))
    np.testing.assert_allclose(storage, -net, rtol=2e-10, atol=2e-12)
    # A positive correction increases export from the diagnosed reservoir.
    speed = (storage[0] - storage[1]) * 1e6 / sum_area
    additive = speed[:, None, None] * wet
    series = dict(storage_only=section_series(coarse + additive, area),
                  same_field_shear_and_storage=section_series(coarse + same + additive, area),
                  normal_footprint_shear_and_storage=section_series(coarse + normal + additive, area))
    summaries = {}
    for label, candidate in series.items():
        close(candidate[:, 0] - candidate[:, 1], net[1])
        summary = report_errors(candidate, target, history_spec["comparison_fraction"], history_spec["block_steps"])
        summary["endpoint_relative_errors"] = (abs(candidate[-1] - target[-1]) / target[-1]).astype(float).tolist()
        summaries[label] = summary
    result = dict(status="measured_storage_conditioned_transport", storage_budget_closure_max_sv=float(np.max(abs(storage + net))),
                  uniform_shift_max_m_per_s=float(np.max(abs(speed))),
                  summaries=summaries, transport_sv={label: values.astype(float).tolist() for label, values in series.items()},
                  new_ocean_steps=0, new_ocean_products=0, specification_sha256=digest(spec_path),
                  producer_sha256=spec["producer_sha256"], scope=spec["scope"], seconds=time.monotonic() - started)
    with (ROOT / f"{PREFIX}-decision.json").open("x") as output:
        json.dump(result, output, allow_nan=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
