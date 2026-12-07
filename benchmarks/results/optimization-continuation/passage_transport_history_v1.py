"""Check transport attribution at every saved fixed-density passage state."""

import json
from pathlib import Path
import time

import numpy as np

from passage_transport_attribution_v1 import LD, ROOT, arrays, close, digest, load


PREFIX = "passage-transport-history-v1"


def section_series(velocity, area):
    flux = velocity * area / 1e6
    east = np.maximum(flux, 0).sum(axis=(-2, -1))
    west = np.maximum(-flux, 0).sum(axis=(-2, -1))
    return np.stack((east, west, np.minimum(east, west)), axis=-1)


def report_errors(values, reference, threshold, block_length):
    error = values - reference
    relative = np.divide(abs(error), reference, out=np.full_like(error, np.nan), where=reference > 0)
    valid = (reference > 0).all(axis=1)
    passing = valid & (relative <= threshold).all(axis=1)
    tail_length = len(passing) - np.flatnonzero(~passing)[-1] - 1 if not passing.all() else len(passing)
    blocks = []
    for start in range(0, len(values), block_length):
        stop = start + block_length
        target = reference[start:stop]
        estimate = values[start:stop]
        integrated_relative = abs((estimate - target).sum(axis=0)) / target.sum(axis=0)
        blocks.append(dict(first_step=start + 1, last_step=stop,
                           simultaneous_pass_steps=int(passing[start:stop].sum()),
                           defined_steps=int(valid[start:stop].sum()),
                           integrated_relative_errors=integrated_relative.astype(float).tolist()))
    return dict(relative_RMS_errors=np.sqrt((error**2).sum(axis=0) / (reference**2).sum(axis=0)).astype(float).tolist(),
                full_window_integrated_relative_errors=(abs(error.sum(axis=0)) / reference.sum(axis=0)).astype(float).tolist(),
                defined_steps=int(valid.sum()), simultaneous_pass_steps=int(passing.sum()),
                consecutive_passing_steps_at_end=int(tail_length), early_first_pass_step=int(np.flatnonzero(passing)[0] + 1) if passing.any() else None,
                blocks=blocks)


def main():
    started = time.monotonic()
    spec_path = ROOT / f"{PREFIX}-specification.json"
    spec = json.loads(spec_path.read_text())
    assert spec["producer_sha256"] == digest(Path(__file__))
    endpoint = load(spec["endpoint"])
    endpoint_check = load(spec["endpoint_verification"])
    assert endpoint_check["sources"][Path(spec["endpoint"]["path"]).name] == spec["endpoint"]["sha256"]
    assert endpoint_check["status"] == "independently_verified_transport_attribution"
    old_spec = load(dict(path="passage-transport-attribution-v1-specification.json", sha256=endpoint["specification_sha256"]))
    decision, validation = (load(old_spec[name]) for name in ("momentum_decision", "density_verification"))
    full_report = load(decision["full_window_budget"])
    native = load(full_report["parent"])
    assert native["status"] == "measured" and not native["original_coupled_transport_gate_passes"]
    count, dt = spec["steps"], LD(spec["dt_seconds"])
    assert [row["horizontal_refinement"] for row in native["runs"]] == [2, 4]
    velocities, areas, initials = [], [], []
    with arrays(decision["fields"][0]) as full:
        for row in native["runs"]:
            h = row["horizontal_refinement"]
            assert row["dt_seconds"] == dt and len(row["samples"]) == count
            face = 6 * h + 1
            with arrays(row["initial"]) as data:
                areas.append(data["dyt"][2:-2, None].astype(LD) * data["dzt"].astype(LD) * data["hfacU"][face, 2:-2])
                initials.append(data["u"][face, 2:-2, :, int(data["tau"])].astype(LD))
            with arrays(row["work_velocity_archive"]) as archive:
                velocities.append(np.stack([archive[f"u-{i:03d}"][face, 2:-2].astype(LD) for i in range(count)]))
            np.testing.assert_array_equal(areas[-1], full[f"h{h}-area"])
            close(velocities[-1], initials[-1] + np.cumsum(dt * full[f"h{h}-observed-acceleration"], axis=0))
            close(section_series(velocities[-1], areas[-1]), np.array([s["flow_sv"] for s in row["samples"]])[:, [0, 1, 3]])
    coarse, fine = velocities
    area, fine_area = areas
    weights = fine_area.reshape(area.shape[0], 2, area.shape[1])
    np.testing.assert_array_equal(weights.sum(axis=1), area)
    wet = area > 0

    def restrict(series):
        return (series.reshape((-1,) + weights.shape) * weights).sum(axis=2) / np.where(wet, area, 1)

    def depth_mean(series):
        column_area = area.sum(axis=-1, keepdims=True)
        return (series * area).sum(axis=-1, keepdims=True) / np.where(column_area > 0, column_area, 1) * wet

    def accumulated_shear(data, key):
        cumulative = np.cumsum(dt * data[key].sum(axis=1), axis=0)
        return cumulative * wet - depth_mean(cumulative)

    with arrays(decision["fields"][1]) as operator, arrays(decision["fields"][2]) as footprint:
        np.testing.assert_array_equal(operator["area"], area)
        np.testing.assert_array_equal(footprint["area"], area)
        same = accumulated_shear(operator, "AB-same-field-operator")
        normal = accumulated_shear(footprint, "AB-normal-footprint")
        common = accumulated_shear(footprint, "AB-common-footprint-remainder")
        close(normal + common, same)
    delta = (restrict(fine) - coarse) * wet
    mean = depth_mean(delta)
    reference = section_series(fine, fine_area)
    baseline = section_series(coarse, area)
    series = dict(coarse=baseline, normal_footprint_shear=section_series(coarse + normal, area),
                  same_field_shear=section_series(coarse + same, area), depth_mean=section_series(coarse + mean, area),
                  same_field_shear_and_depth_mean=section_series(coarse + same + mean, area),
                  complete_mapped_difference=section_series(coarse + delta, area))
    close(reference[-1], endpoint["fine_transport_sv"])
    close(baseline[-1], endpoint["coarse_transport_sv"])
    for label, recorded in endpoint["diagnostic_replacements"].items():
        close(series[label][-1], recorded["transport_sv"])
    threshold = validation["spatial_threshold"]
    assert threshold == spec["comparison_fraction"]
    block_length = spec["block_steps"]
    assert count % block_length == 0
    rows = {label: report_errors(values, reference, threshold, block_length) for label, values in series.items()}
    result = dict(status="measured_saved_passage_transport_history", dt_seconds=int(dt), native_velocity_samples=2 * count,
                  times_seconds=[int(dt) * i for i in range(1, count + 1)],
                  summary=rows, fine_transport_sv=reference.astype(float).tolist(),
                  transport_sv={label: values.astype(float).tolist() for label, values in series.items()},
                  verified_endpoint=True, new_ocean_steps=0, new_ocean_products=0,
                  scope=spec["scope"], seconds=time.monotonic() - started,
                  specification_sha256=digest(spec_path), producer_sha256=spec["producer_sha256"])
    with (ROOT / f"{PREFIX}-decision.json").open("x") as output:
        json.dump(result, output, allow_nan=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
