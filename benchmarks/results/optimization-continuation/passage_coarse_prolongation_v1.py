"""Predict a passage stencil difference from coarse staggered transports alone."""

import ast
import json
from pathlib import Path
import time

import numpy as np

from passage_transport_attribution_v1 import LD, ROOT, arrays, digest, load
from published_geometry_support_reconciliation_v1 import verified


PREFIX = "passage-coarse-prolongation-v1"
DIRECTIONS = ("zonal", "meridional", "vertical")
GEOMETRY = ("hfacT", "hfacU", "hfacV", "maskT", "maskU", "maskV", "maskW", "dzt", "dxt", "dyt",
            "cost", "cosu", "area_t", "area_u")


def refine_geometry(coarse):
    owned = coarse["hfacT"][2:-2, 2:-2]
    nx, ny, nz = owned.shape
    finest = np.zeros((2 * nx + 4, 2 * ny + 4, nz), dtype=LD)
    finest[2:-2, 2:-2] = owned.repeat(2, axis=0).repeat(2, axis=1)
    hu, hv = finest.copy(), finest.copy()
    hu[:-1] = np.minimum(finest[:-1], finest[1:])
    hv[:, :-1] = np.minimum(finest[:, :-1], finest[:, 1:])
    mw = finest > 0
    mw[..., :-1] &= mw[..., 1:]
    dx, dy = LD(coarse["dxt"][2]) / 2, LD(coarse["dyt"][2]) / 2
    x, y = finest.shape[:2]
    assert np.all(coarse["dxt"] == 2 * dx) and np.all(coarse["dyt"] == 2 * dy)
    assert np.all(coarse["cost"] == 1) and np.all(coarse["cosu"] == 1)
    return dict(hfacT=finest, hfacU=hu, hfacV=hv, maskT=finest > 0, maskU=hu > 0, maskV=hv > 0,
                maskW=mw, dzt=coarse["dzt"], dxt=np.full(x, dx), dyt=np.full(y, dy),
                cost=np.ones(y, dtype=LD), cosu=np.ones(y, dtype=LD),
                area_t=np.full((x, y), dx * dy), area_u=np.full((x, y), dx * dy))


def split_faces(fraction, fine_fraction, velocity):
    # Work in the orientation with axis zero normal to the face.
    coarse = (fraction * velocity)[1:-2, 2:-2]
    tiled = np.repeat(coarse, 2, axis=1)
    transport = np.zeros_like(fine_fraction, dtype=LD)
    transport[1:-1:2, 2:-2] = tiled
    transport[2:-2:2, 2:-2] = (tiled[:-1] + tiled[1:]) / 2
    assert not np.any(transport[fine_fraction == 0])
    return transport / np.where(fine_fraction > 0, fine_fraction, 1)


def check_prolongation(coarse, fine, u, v, uf, vf, w, wf):
    cu, cv = coarse["hfacU"] * u, coarse["hfacV"] * v
    fu, fv = fine["hfacU"] * uf, fine["hfacV"] * vf
    xu = fu[1:-1:2, 2:-2].reshape(cu.shape[0] - 3, cu.shape[1] - 4, 2, cu.shape[2]).mean(axis=2)
    yv = fv[2:-2, 1:-1:2].reshape(cv.shape[0] - 4, 2, cv.shape[1] - 3, cv.shape[2]).mean(axis=1)
    np.testing.assert_array_equal(xu, cu[1:-2, 2:-2])
    np.testing.assert_array_equal(yv, cv[2:-2, 1:-2])
    expanded = w[2:-2, 2:-2].repeat(2, axis=0).repeat(2, axis=1)
    np.testing.assert_allclose(wf[2:-2, 2:-2], expanded, rtol=2e-10, atol=2e-13)
    return float(np.max(abs(wf[2:-2, 2:-2] - expanded)))


def native_functions(item):
    source = verified(item["path"], item["sha256"])
    names = {"directional", "reconstruct_w", "shear"}
    functions = [node for node in ast.parse(source.read_text()).body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    namespace = dict(np=np, LD=LD)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["directional"], namespace["reconstruct_w"], namespace["shear"]


def predict(spec, spec_hash, output):
    started = time.monotonic()
    native = load(spec["native_case"])
    row = native["runs"][0]
    assert row["horizontal_refinement"] == 2 and row["dt_seconds"] == spec["dt_seconds"]
    directional, reconstruct_w, _ = native_functions(spec["operator_source"])
    face = 6 * row["horizontal_refinement"] + 1
    with arrays(row["initial"]) as data:
        coarse = {name: data[name] for name in GEOMETRY}
        u, v = (data[name][..., int(data["tau"])].astype(LD) for name in ("u", "v"))
    fine = refine_geometry(coarse)
    fine_face = 2 * face - 1
    area = coarse["dyt"][2:-2, None].astype(LD) * coarse["dzt"].astype(LD) * coarse["hfacU"][face, 2:-2]
    weights = (fine["dyt"][2:-2, None] * fine["dzt"] * fine["hfacU"][fine_face, 2:-2]).reshape(area.shape[0], 2, area.shape[1])
    np.testing.assert_array_equal(weights.sum(axis=1), area)
    wet_area = np.where(area > 0, area, 1)
    directions = {label: [] for label in ("coarse", "same_field", "normal_footprint")}
    ab = LD(str(row["settings"]["AB_eps"]))
    maximum_continuity_error = 0.0
    with arrays(row["work_velocity_archive"]) as data:
        for i in range(spec["steps"]):
            w = reconstruct_w(coarse, u, v)
            uf = split_faces(coarse["hfacU"], fine["hfacU"], u)
            vf = split_faces(coarse["hfacV"].swapaxes(0, 1), fine["hfacV"].swapaxes(0, 1), v.swapaxes(0, 1)).swapaxes(0, 1)
            wf = reconstruct_w(fine, uf, vf)
            maximum_continuity_error = max(maximum_continuity_error, check_prolongation(coarse, fine, u, v, uf, vf, w, wf))
            parent = directional(coarse, u, v, w, face)
            local = [directional(fine, uf, vf, wf, f) for f in (fine_face - 1, fine_face, fine_face + 1)]
            center = np.stack([local[1][name] for name in DIRECTIONS])
            wide = np.stack([(local[0][name] + 2 * local[1][name] + local[2][name]) / 4 for name in DIRECTIONS])
            center = (center.reshape((3,) + weights.shape) * weights).sum(axis=2) / wet_area
            wide = (wide.reshape((3,) + weights.shape) * weights).sum(axis=2) / wet_area
            parent = np.stack([parent[name] for name in DIRECTIONS])
            for label, estimate in (("coarse", parent), ("same_field", center - parent), ("normal_footprint", center - wide)):
                directions[label].append(estimate)
            if i + 1 < spec["steps"]:
                u, v = (data[f"{name}-{i:03d}"].astype(LD) for name in ("u", "v"))
    corrections = {}
    for label, stages in directions.items():
        earlier = np.concatenate((np.zeros_like(stages[0][None]), stages[:-1]))
        corrections[label] = (LD("1.5") + ab) * np.asarray(stages) - (LD("0.5") + ab) * earlier
    output.mkdir(exist_ok=True)
    payload = output / "prediction.npz"
    with payload.open("xb") as stream:
        np.savez_compressed(stream, **corrections, area=area)
    report = dict(status="frozen_coarse_only_predictor", coarse_steps=spec["steps"], fine_velocity_reads=0,
                  maximum_continuity_error_m_per_s=maximum_continuity_error, specification_sha256=spec_hash,
                  output_sha256=digest(payload), seconds=time.monotonic() - started)
    save(output / "prediction.json", report)


def save(path, result):
    with path.open("x") as output:
        json.dump(result, output, allow_nan=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    path = ROOT / f"{PREFIX}-specification.json"
    specification = json.loads(path.read_text())
    assert digest(Path(__file__)) == specification["predictor_sha256"]
    predict(specification, digest(path), ROOT / PREFIX)
