"""Close independent layer transports in the saved passage half-ridges."""

import json
from pathlib import Path
import time
import traceback

import numpy as np

from passage_aligned_section_v2 import LD, ROOT, checked, sha256

PREFIX = "passage-ridge-volume-v1"


def paired(transport):
    return min(np.maximum(transport, 0).sum(dtype=LD), np.maximum(-transport, 0).sum(dtype=LD))


def measure(run, spec):
    endpoint = checked(ROOT / run["file"], run["sha256"])
    tolerance = dict(rtol=spec["rtol"], atol=spec["atol_sv"])
    with np.load(endpoint, allow_pickle=False) as saved:
        tau, previous = int(saved["tau"]), int(saved["taum1"])
        west, middle, east = spec["sections_m"]
        south, north = spec["transverse_bounds_m"]
        (j_south,) = np.flatnonzero(saved["yu"] == south)
        (j_north,) = np.flatnonzero(saved["yu"] == north)
        aperture = slice(j_south + 1, j_north + 1)
        width, dz = saved["dyt"][aperture].astype(LD), saved["dzt"].astype(LD)
        u, v, w = (saved[name][..., tau].astype(LD) for name in ("u", "v", "w"))
        zonal_layers, resolved, original = {}, {}, {}
        faces = {}
        for x in (west, middle, east):
            (face,) = np.flatnonzero(saved["xu"] == x)
            faces[x] = face
            transport = u[face, aperture] * saved["hfacU"][face, aperture] * width[:, None] * dz / 1e6
            zonal_layers[x] = transport.sum(axis=0, dtype=LD)
            resolved[x] = paired(zonal_layers[x])
            original[x] = paired(transport)
            reference = run["sections"][str(x)]["entire"]
            np.testing.assert_allclose(
                [np.maximum(transport, 0).sum(), np.maximum(-transport, 0).sum(), zonal_layers[x].sum(), original[x]],
                [reference[key] for key in ("eastward", "westward", "net", "paired")],
                **tolerance,
            )
        results = {}
        for boundary, left, right in ((west, west, middle), (east, middle, east)):
            columns = slice(faces[left] + 1, faces[right] + 1)
            lengths = saved["dxt"][columns].astype(LD)
            occupied_walls = saved["hfacV"][columns, (j_south, j_north), :]
            np.testing.assert_array_equal(occupied_walls, 0)
            transverse = v[columns, (j_south, j_north), :] * occupied_walls * lengths[:, None, None] * dz
            np.testing.assert_array_equal(transverse, 0)
            pressure = saved["psi"][columns, aperture].astype(LD)
            area = lengths[:, None] * width
            np.testing.assert_array_equal(area, saved["area_t"][columns, aperture])
            vertical = (w[columns, aperture] * area[..., None]).sum(axis=(0, 1), dtype=LD) / 1e6
            assert np.all(vertical[saved["zw"] <= -spec["aperture_depth_m"]] == 0)
            expected = np.cumsum(zonal_layers[left] - zonal_layers[right], dtype=LD)
            np.testing.assert_allclose(vertical, expected, **tolerance)
            storage = (area * (pressure[..., tau] - pressure[..., previous])).sum(dtype=LD)
            storage /= LD(str(spec["gravity_m_s2"])) * spec["dt_seconds"] * 1e6
            np.testing.assert_allclose(storage, vertical[-1], **tolerance)
            change = original[boundary] - original[middle]
            layer_change = resolved[boundary] - resolved[middle]
            index = int(np.argmax(abs(vertical[:-1])))
            results[str(boundary)] = dict(
                bed_and_internal_flux_sv=vertical[:-1].astype(float).tolist(),
                interface_depth_m=saved["zw"][:-1].tolist(),
                maximum_internal_flux_sv=float(vertical[index]),
                maximum_internal_flux_depth_m=float(saved["zw"][index]),
                surface_flux_sv=float(vertical[-1]),
                storage_tendency_sv=float(storage),
                max_layer_continuity_residual_sv=float(np.max(abs(vertical - expected))),
                entrance_minus_midpoint_paired_sv=float(change),
                same_change_with_transverse_aggregation_sv=float(layer_change),
                paired_change_retained=float(layer_change / change),
            )
    return results


def main():
    spec_path = ROOT / f"{PREFIX}-specification.json"
    output = ROOT / f"{PREFIX}.json"
    assert not output.exists()
    started = time.monotonic()
    spec = json.loads(spec_path.read_text())
    try:
        parent = json.loads(checked(ROOT / spec["parent"], spec["parent_sha256"]).read_text())
        assert parent["status"] == "verified_saved_sections"
        results = {
            name: {resolution: measure(family[resolution], spec) for resolution in ("coarse", "fine")}
            for name, family in parent["families"].items()
        }
        sharp = results["sharp"]
        retain = all(
            volume["paired_change_retained"] >= spec["minimum_paired_change_retained"]
            for grid in sharp.values()
            for volume in grid.values()
        )
        report = dict(status="verified_layer_continuity", results=results, sharp_retains_layer_signal=retain)
    except Exception:
        report = dict(status="failed", traceback=traceback.format_exc())
    report.update(
        model_calls=0,
        ad_calls=0,
        gpu_calls=0,
        seconds=time.monotonic() - started,
        specification_sha256=sha256(spec_path),
        producer_sha256=sha256(Path(__file__)),
    )
    with output.open("x") as destination:
        json.dump(report, destination, indent=2)
        destination.write("\n")
    print(
        json.dumps({key: report[key] for key in ("status", "sharp_retains_layer_signal", "traceback") if key in report})
    )
    return int(report["status"] != "verified_layer_continuity")


if __name__ == "__main__":
    raise SystemExit(main())
