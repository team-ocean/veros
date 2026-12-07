"""Separate normal and transverse stencil effects on one saved passage flow."""

from pathlib import Path
import resource
import time

import numpy as np

from passage_stencil_holdout_saved_v1 import DIRECTIONS, extract, flux_metrics, require
from passage_stencil_transfer_saved_v1 import column_shear, relative_norm, restrict
from passage_transport_attribution_v1 import LD, ROOT, arrays, close, digest, load
from passage_transport_history_v1 import report_errors
from passage_transport_timing_saved_v1 import flux_history
from published_directional_ordinary_v1 import read, write


PREFIX = "passage-anisotropic-stencil-saved-v1"


def grid_from_fine(fine, qx, qy):
    occupied = fine["hfacT"][2:-2, 2:-2].astype(LD)
    nx, ny, nz = occupied.shape
    assert nx % qx == ny % qy == 0
    nx, ny = nx // qx, ny // qy
    blocks = occupied.reshape(nx, qx, ny, qy, nz)
    fraction = blocks.mean(axis=(1, 3))
    require("aligned whole-cell blocks", blocks, np.broadcast_to(fraction[:, None, :, None], blocks.shape), rtol=0, atol=0)
    h = np.zeros((nx + 4, ny + 4, nz), dtype=LD)
    h[2:-2, 2:-2] = fraction
    hu, hv = h.copy(), h.copy()
    hu[:-1] = np.minimum(h[:-1], h[1:])
    hv[:, :-1] = np.minimum(h[:, :-1], h[:, 1:])
    mask = h > 0
    mw = mask.copy()
    mw[..., :-1] = mask[..., :-1] & mask[..., 1:]
    dx, dy = LD(fine["dxt"][2]) * qx, LD(fine["dyt"][2]) * qy
    grid = dict(hfacT=h, hfacU=hu, hfacV=hv, maskT=mask, maskU=hu > 0, maskV=hv > 0, maskW=mw)
    grid.update({key: fine[key] for key in ("dzt", "dzw", "zt", "zw")})
    grid.update({key: np.full(nx + 4, dx) for key in ("dxt", "dxu")})
    grid.update({key: np.full(ny + 4, dy) for key in ("dyt", "dyu")})
    grid.update({key: np.full((nx + 4, ny + 4), dx * dy) for key in ("area_t", "area_u", "area_v")})
    grid.update(cost=np.ones(ny + 4), cosu=np.ones(ny + 4))
    return grid


def restricted_uv(grid, fine, u, v, qx, qy):
    nx, ny, nz = grid["hfacT"][2:-2, 2:-2].shape
    ix, iy = qx * np.arange(nx + 1) + 1, qy * np.arange(ny + 1) + 1
    wu = fine["dyt"][None, 2:-2, None].astype(LD) * fine["dzt"].astype(LD) * fine["hfacU"][ix, 2:-2]
    wv = fine["dxt"][2:-2, None, None].astype(LD) * fine["dzt"].astype(LD) * fine["hfacV"][2:-2][:, iy]
    au = grid["dyt"][None, 2:-2, None] * grid["dzt"] * grid["hfacU"][1:nx+2, 2:-2]
    av = grid["dxt"][2:-2, None, None] * grid["dzt"] * grid["hfacV"][2:-2, 1:ny+2]
    require("normal U areas", wu.reshape(nx+1, ny, qy, nz).sum(axis=2), au, rtol=0, atol=0)
    require("normal V areas", wv.reshape(nx, qx, ny+1, nz).sum(axis=1), av, rtol=0, atol=0)
    ru = np.zeros_like(grid["hfacU"])
    rv = np.zeros_like(grid["hfacV"])
    ru[1:nx+2, 2:-2] = (u[ix, 2:-2] * wu).reshape(nx+1, ny, qy, nz).sum(axis=2) / np.where(au > 0, au, 1)
    rv[2:-2, 1:ny+2] = (v[2:-2][:, iy] * wv).reshape(nx, qx, ny+1, nz).sum(axis=1) / np.where(av > 0, av, 1)
    return ru, rv


def check_forms(parent, stencil, advection, dt):
    static_spec = load(stencil["specification"])
    vertical, directional = extract(static_spec["directional_source"], ("reconstruct_w", "directional"))
    fine_row, coarse_row = parent["runs"][1], parent["runs"][0]
    with arrays(fine_row["initial"]) as data, arrays(coarse_row["initial"]) as data5:
        fine = {name: data[name] for name in data.files}
        grids = {(qx, qy): grid_from_fine(fine, qx, qy) for qx, qy in ((2, 2), (1, 2), (2, 1))}
        for name, value in grids[2, 2].items():
            np.testing.assert_array_equal(value, data5[name])
    grids[1, 1] = fine
    with arrays(advection["fields"][0]) as fields, arrays(advection["fields"][1]) as operator:
        area5, area_fine = fields["h2-area"], fields["h4-area"]
        native_dir = fields["h4-AB-directional"]
        same = operator["AB-same-field-operator"]
    areas = {}
    for (qx, qy), geometry in grids.items():
        face = 24 // qx + 1
        area = geometry["dyt"][2:-2, None].astype(LD) * geometry["dzt"].astype(LD) * geometry["hfacU"][face, 2:-2]
        aligned = area if qy == 2 else area.reshape((area5.shape[0], 2, area5.shape[1])).sum(axis=1)
        np.testing.assert_array_equal(aligned, area5)
        areas[qx, qy] = area
    np.testing.assert_array_equal(areas[1, 1], area_fine)
    previous = {key: np.zeros((3, *area.shape), dtype=LD) for key, area in areas.items()}
    models = {key: [] for key in grids}
    dt, ab = LD(dt), LD(str(fine_row["settings"]["AB_eps"]))
    u, v = (fine[name][..., int(fine["tau"])].astype(LD) for name in ("u", "v"))
    with arrays(fine_row["work_velocity_archive"]) as archive:
        for index in range(len(native_dir)):
            w = vertical(fine, u, v)
            for (qx, qy), grid in grids.items():
                key = (qx, qy)
                if key == (1, 1):
                    uv, rw = (u, v), w
                else:
                    uv = restricted_uv(grid, fine, u, v, qx, qy)
                    rw = vertical(grid, *uv)
                    nx, ny, nz = grid["hfacT"][2:-2, 2:-2].shape
                    expected = w[2:-2, 2:-2].reshape(nx, qx, ny, qy, nz).mean(axis=(1, 3))
                    require("occupied continuity commutes", rw[2:-2, 2:-2], expected, atol=1e-18)
                parts = directional(grid, *uv, rw, 24 // qx + 1)
                new = np.stack([parts[name] for name in DIRECTIONS])
                value = (LD("1.5") + ab) * new - (LD(".5") + ab) * previous[key]
                previous[key] = new
                if key == (1, 1):
                    require("2.5 km directional stencil control", value, native_dir[index], atol=1e-21)
                if key == (2, 2):
                    expected = np.stack([restrict(a * area_fine, area5) for a in native_dir[index]]) - same[index]
                    require("5 km directional stencil control", value, expected, atol=1e-21)
                summed = value.sum(axis=0)
                if qy == 1:
                    summed = restrict(summed * areas[key], area5)
                models[key].append(summed)
            if index + 1 < len(native_dir):
                u, v = (archive[f"{name}-{index:03d}"].astype(LD) for name in ("u", "v"))
    delta = {key: column_shear(dt * np.cumsum(np.asarray(vals) - models[2, 2], axis=0), area5)
             for key, vals in models.items()}
    require("full shear trajectory control", delta[1, 1], column_shear(dt * np.cumsum(same.sum(axis=1), axis=0), area5),
            atol=5e-16)
    return delta, area5


def main():
    began = time.monotonic()
    spec_name = f"{PREFIX}-specification.json"
    spec = read(spec_name)
    assert digest(Path(__file__)) == spec["producer_sha256"]
    identity = load(spec["identity"])
    stencil = load(identity["static_order_evidence"])
    native = load(stencil["parent"])
    prior, report, coarse, fine = flux_history(spec)
    delta, area = check_forms(native, stencil, load(identity["decision_parent"]), prior["dt_seconds"])
    assert prior["comparison_fraction"] == spec["comparison_fraction"]
    target = np.asarray(report["fine_transport_sv"], dtype=LD)
    coarse_flux = coarse[1:].reshape((-1, *area.shape))
    net_change = fine[1:].sum(axis=-1) - coarse[1:].sum(axis=-1)
    storage = net_change[:, None, None] * area / area.sum()
    fields = dict(normal_only=delta[1, 2], transverse_only=delta[2, 1], full=delta[1, 1])
    fields["sum_without_interaction"] = fields["normal_only"] + fields["transverse_only"]
    start = int(spec["heldout_start_seconds"] / prior["dt_seconds"])
    outcomes = {}
    baseline = load(spec["storage_verification"])
    storage_name = "passage-transport-storage-v1-decision.json"
    previous = read(storage_name, baseline["sources"][storage_name])["transport_sv"]
    for name, correction in fields.items():
        predicted = flux_metrics(coarse_flux + storage + correction * area / LD(1e6))
        if name == "full":
            close(predicted, previous["same_field_shear_and_storage"])
        errors = report_errors(predicted[start:], target[start:], spec["comparison_fraction"], prior["block_steps"])
        errors["endpoint_relative_errors"] = (abs(predicted[-1] - target[-1]) / target[-1]).astype(float).tolist()
        errors["endpoint_passes"] = max(errors["endpoint_relative_errors"]) <= spec["comparison_fraction"]
        errors["all_holdout_integrals_pass"] = all(max(row["integrated_relative_errors"]) <= spec["comparison_fraction"]
                                                   for row in errors["blocks"])
        errors["endpoint_relative_shear_error"] = relative_norm(correction[-1] - fields["full"][-1], fields["full"][-1], area)
        outcomes[name] = errors
    output = ROOT / f"{PREFIX}-decision.json"
    assert not output.exists()
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    assert memory <= spec["memory_mib"]
    write(output, dict(
        status="verified_saved_passage_anisotropic_stencils", outcomes=outcomes, heldout_steps=len(target) - start,
        verified_stencil_velocity_inputs=4 * prior["steps"], original_coupled_gate_changed=False,
        new_ocean_steps=0, new_ocean_products=0, seconds=time.monotonic()-began, cpu_peak_rss_mib=memory,
        specification_sha256=digest(ROOT / spec_name), producer_sha256=digest(Path(__file__)),
    ))


if __name__ == "__main__":
    main()
