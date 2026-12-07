"""Reconstruct time-resolved passage layer budgets from archived velocities."""

import json
from pathlib import Path
import time
import traceback

import numpy as np

from passage_aligned_section_v2 import LD, ROOT, checked, sha256
from passage_section_history_v2 import saved_file


PREFIX = "passage-layer-history-v1"


def read(name, digest):
    return json.loads(checked(ROOT / name, digest).read_text())


def paired(transport):
    return min(np.maximum(transport, 0).sum(dtype=LD), np.maximum(-transport, 0).sum(dtype=LD))


def analyze_run(run, history, stages, spec):
    tolerance = dict(rtol=stages["oracle_rtol"], atol=stages["oracle_atol_sv"])
    endpoint = saved_file(run["endpoint"])
    initial = saved_file(run["initial"])
    archive = saved_file(run["work_velocity_archive"])
    assert run["dt_seconds"] == stages["dt_seconds"]
    steps = stages["horizon_steps"]
    window = range(steps - spec["window_steps"], steps)
    with np.load(endpoint, allow_pickle=False) as end, np.load(initial, allow_pickle=False) as start:
        for field in ("xu", "yu", "dxt", "dyt", "dzt", "zw", "area_t", "hfacU", "hfacV", "cost", "cosu"):
            np.testing.assert_array_equal(end[field], start[field], strict=True)
        west, center, east = [int(np.flatnonzero(start["xu"] == x).item()) for x in stages["sections_m"]]
        south, north = [int(np.flatnonzero(start["yu"] == y).item()) for y in spec["transverse_bounds_m"]]
        aperture = slice(south + 1, north + 1)
        width, depth = start["dyt"][aperture].astype(LD), start["dzt"].astype(LD)
        lengths = start["dxt"][west + 1 : east + 1].astype(LD)
        area = lengths[:, None] * width
        np.testing.assert_array_equal(area, start["area_t"][west + 1 : east + 1, aperture])
        assert np.all(start["cost"][aperture] == 1) and np.all(start["cosu"][south : north + 1] == 1)
        zonal_area = start["hfacU"][west : east + 1, aperture] * width[:, None] * depth
        lateral_area = start["hfacV"][west + 1 : east + 1, south : north + 1] * lengths[:, None, None] * depth
        assert np.all(lateral_area[:, (0, -1), :] == 0)
        bed_interfaces = start["zw"] <= -spec["aperture_depth_m"]
        tau, prior = int(end["tau"]), int(end["taum1"])
        endpoint_u, endpoint_v = (end[name][..., tau] for name in ("u", "v"))
        vertical_endpoint = end["w"][west + 1 : east + 1, aperture, :, tau].astype(LD) * area[..., None] / 1e6
        pressure = end["psi"][west + 1 : east + 1, aperture].astype(LD)
        storage = (pressure[..., tau] - pressure[..., prior]) * area
        storage /= LD(str(run["settings"]["grav"])) * stages["dt_seconds"] * 1e6
        half_ranges = (slice(0, center - west), slice(center - west, east - west))
        sections = [0, center - west, east - west]
        largest_error, endpoint_error = LD(0), LD(0)
        data = []
        with np.load(archive, allow_pickle=False) as velocities:
            for step in window:
                u, v = (velocities[f"{name}-{step:03d}"] for name in ("u", "v"))
                horizontal = u[west : east + 1, aperture].astype(LD) * zonal_area / 1e6
                transverse = v[west + 1 : east + 1, south : north + 1].astype(LD) * lateral_area / 1e6
                divergence = np.diff(horizontal, axis=0) + np.diff(transverse, axis=1)
                vertical = np.cumsum(-divergence, axis=-1, dtype=LD)
                assert np.all(vertical[..., bed_interfaces] == 0)
                cuts = horizontal[sections]
                eastward = np.maximum(cuts, 0).sum(axis=(1, 2), dtype=LD)
                westward = np.maximum(-cuts, 0).sum(axis=(1, 2), dtype=LD)
                observations = np.stack((eastward, westward, eastward - westward, np.minimum(eastward, westward)), axis=-1)
                np.testing.assert_allclose(observations, history[step], **tolerance)
                np.testing.assert_allclose(-observations[0, 2], run["samples"][step]["flow_sv"][4], **tolerance)
                layer = cuts.sum(axis=1, dtype=LD)
                halves = []
                for side, half in enumerate(half_ranges):
                    slab = vertical[half].sum(axis=(0, 1), dtype=LD)
                    boundary = np.cumsum(layer[side] - layer[side + 1], dtype=LD)
                    np.testing.assert_allclose(slab, boundary, **tolerance)
                    largest_error = max(largest_error, np.max(abs(slab - boundary)))
                    if step == steps - 1:
                        np.testing.assert_array_equal(u, endpoint_u, strict=True)
                        np.testing.assert_array_equal(v, endpoint_v, strict=True)
                        reference = vertical_endpoint[half].sum(axis=(0, 1), dtype=LD)
                        np.testing.assert_allclose(slab, reference, **tolerance)
                        np.testing.assert_allclose(slab[-1], storage[half].sum(dtype=LD), **tolerance)
                        endpoint_error = max(endpoint_error, np.max(abs(slab - reference)))
                    entrance = side * 2
                    contrast = observations[entrance, 3] - observations[1, 3]
                    layer_contrast = paired(layer[entrance]) - paired(layer[1])
                    orient = 1 - 2 * side
                    interior = slab[:-1] * orient
                    peak = interior.max()
                    conditions = dict(
                        positive_contrast=bool(contrast > 0),
                        retains_layer_contrast=bool(contrast > 0 and layer_contrast >= spec["minimum_layer_contrast_retained"] * contrast),
                        expected_interior_turn=bool(peak > -interior.min() and peak >= spec["minimum_internal_fraction"] * contrast),
                        small_surface=bool(abs(slab[-1]) <= spec["maximum_surface_fraction"] * peak),
                    )
                    halves.append(dict(contrast_sv=float(contrast), layer_contrast_sv=float(layer_contrast),
                                       oriented_peak_sv=float(peak), surface_sv=float(slab[-1]),
                                       profile_sv=slab.astype(float).tolist(), conditions=conditions))
                data.append(dict(step=step + 1, halves=halves))
    both = sum(all(all(half["conditions"].values()) for half in row["halves"]) for row in data)
    counts = [
        {name: sum(row["halves"][side]["conditions"][name] for row in data)
         for name in data[0]["halves"][side]["conditions"]}
        for side in range(2)
    ]
    return dict(passing_steps_both_halves=both, conditions_by_half=counts, measures=data,
                layer_residual_sv=float(largest_error), endpoint_residual_sv=float(endpoint_error))


def main(output):
    spec_path = ROOT / f"{PREFIX}-specification.json"
    spec = json.loads(spec_path.read_text())
    started = time.monotonic()
    try:
        stages = read(spec["section_spec"], spec["section_spec_sha256"])
        histories = read(spec["section_history"], spec["section_history_sha256"])
        sharp = read(spec["sharp_endpoint"], spec["sharp_endpoint_sha256"])
        assert histories["status"] == "verified_section_histories" and sharp["sharp_retains_layer_signal"]
        results = {}
        for family, item in stages["parents"].items():
            saved = read(item["report"], item["report_sha256"])
            checked(ROOT / item["verification"], item["verification_sha256"])
            assert saved["status"] == "measured"
            results[family] = {}
            for name, run in zip(("coarse", "fine"), sorted(saved["runs"], key=lambda row: row["horizontal_refinement"]), strict=True):
                assert run["horizontal_refinement"] == {"coarse": 2, "fine": 4}[name]
                history = histories["families"][family][f"{name}_flux_sv"]
                results[family][name] = analyze_run(run, history, stages, spec)
        report = dict(status="verified_saved_layer_histories", results=results)
    except Exception:
        report = dict(status="failed", traceback=traceback.format_exc())
    report.update(model_calls=0, ad_calls=0, gpu_calls=0, seconds=time.monotonic() - started,
                  specification_sha256=sha256(spec_path), producer_sha256=sha256(Path(__file__)))
    with output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    if report["status"] == "failed":
        print(report["traceback"])
        return 1
    print({name: {grid: row["passing_steps_both_halves"] for grid, row in grids.items()}
           for name, grids in report["results"].items()})
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(Path(sys.argv[1])))
