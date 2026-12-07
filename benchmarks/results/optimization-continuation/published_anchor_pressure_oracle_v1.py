"""Independent wet-cell pressure responses to the old momentum tendencies."""

import hashlib
from pathlib import Path
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from published_directional_ordinary_v1 import read, write
from published_geometry_anchor_v1 import PAYLOAD, ROOT, evidence, sha256


PREFIX = "published-anchor-pressure-v1"


def anchored(spec):
    anchor = read(spec["anchor"], spec["anchor_sha256"])
    anchor_spec = read("published-geometry-anchor-v1-specification.json", anchor["sources"]["published-geometry-anchor-v1-specification.json"])
    capture = read("published-geometry-anchor-v1-capture/result.json", anchor["sources"]["published-geometry-anchor-v1-capture/result.json"])
    assert anchor["status"] == "verified_fresh_process_geometry_anchor" and anchor["payload"] == capture["payload"]
    assert anchor_spec["anchor_day"] == spec["anchor_day"]
    assert PAYLOAD.stat().st_size == anchor["payload"]["bytes"] and sha256(PAYLOAD) == anchor["payload"]["sha256"]
    return capture, evidence(anchor_spec)


def pressure_system(geometry, mass):
    wet = geometry["maskT"][2:-2, 2:-2, -1]
    nx, ny = wet.shape
    index = np.full(wet.shape, -1, dtype=int)
    index[wet] = np.arange(wet.sum())
    cell_areas = geometry["dxt"][2:-2, None] * (geometry["dyt"] * geometry["cost"])[None, 2:-2]
    diagonal = mass * cell_areas[wet]
    rows, columns, entries = [], [], []
    for i, j in np.argwhere(wet):
        x, y = i + 2, j + 2
        east = (i + 1) % nx
        east_face = geometry["dyt"][y] / (geometry["dxu"][x] * geometry["cost"][y])
        north_face = geometry["dxt"][x] * geometry["cosu"][y] / geometry["dyu"][y]
        for neighbor, coefficient in (((east, j), geometry["hu"][x, y] * east_face),
                                      ((i, j + 1), geometry["hv"][x, y] * north_face)):
            if neighbor[1] >= ny or not wet[neighbor] or coefficient == 0:
                continue
            a, b = index[i, j], index[neighbor]
            assert coefficient > 0
            diagonal[a] += coefficient
            diagonal[b] += coefficient
            rows.extend((a, b))
            columns.extend((b, a))
            entries.extend((-coefficient, -coefficient))
    ids = np.arange(len(diagonal))
    rows.extend(ids)
    columns.extend(ids)
    entries.extend(diagonal)
    return coo_matrix((entries, (rows, columns))).tocsc(), index


def main(spec, output):
    started = time.monotonic()
    capture, (_, _, _, path) = anchored(spec)
    frame = next(frame for frame in path["boundaries"] if frame["day"] == spec["anchor_day"])
    indices = {name: index for index, name in enumerate(capture["variable_names"])}
    names = ("maskT", "maskU", "maskV", "hfacU", "hfacV", "dzt", "dxt", "dyt", "dxu", "dyu", "cost", "cosu", "hu", "hv", "itt")
    with np.load(PAYLOAD, allow_pickle=False) as archive:
        fields = {name: archive[f"leaf_{indices[name]}"] for name in names}
    assert int(fields["itt"]) == spec["anchor_day"]
    for name in names:
        assert hashlib.sha256(np.ascontiguousarray(fields[name])).hexdigest() == frame["field_digests"][name]
    assert np.array_equal(fields["maskT"][1, 2:-2, -1], fields["maskT"][-3, 2:-2, -1])
    assert np.array_equal(fields["maskT"][-2, 2:-2, -1], fields["maskT"][2, 2:-2, -1])
    assert not fields["maskT"][2:-2, [1, -2], -1].any()
    for grid, height in (("U", "hu"), ("V", "hv")):
        np.testing.assert_array_equal(fields["hfac" + grid] > 0, fields["mask" + grid])
        np.testing.assert_allclose((fields["hfac" + grid] * fields["dzt"]).sum(-1), fields[height], rtol=4e-15, atol=1e-12)
    mass = 1.0 / (spec["gravity"] * spec["dt_mom"] * spec["dt_tracer"])
    matrix, index = pressure_system(fields, mass)
    seed = np.zeros(matrix.shape[0])
    for x, y, weight in spec["pressure_weights"]:
        at = index[x - 2, y - 2]
        assert at >= 0
        seed[at] = weight
    assert matrix.shape[0] == np.count_nonzero(index >= 0)
    assert (matrix - matrix.T).nnz == 0
    factor = splu(matrix)
    dual = factor.solve(seed)
    dual_error = np.linalg.norm(matrix @ dual - seed) / np.linalg.norm(seed)
    assert dual_error < spec["oracle_relative_residual_limit"]
    rows = {}
    profiles = {}
    for ray in spec["rays"]:
        label = ray["field"]
        x, y = ray["face"]
        grid = {"du": "U", "dv": "V"}[label]
        width = fields["hfac" + grid][x, y] * fields["dzt"]
        assert np.any(width > 0)
        a = index[x - 2, y - 2]
        b, face_length = ((index[x - 1, y - 2], fields["dyt"][y]) if grid == "U" else
                          (index[x - 2, y - 1], fields["dxt"][x] * fields["cosu"][y]))
        assert a >= 0 and b >= 0
        ab = -(0.5 + spec["adams_bashforth_epsilon"])
        gradient = -(dual[a] - dual[b]) * face_length * width * ab
        rhs = np.zeros_like(seed)
        rhs[a] = -ab * face_length * width.sum() * ray["amplitude"]
        rhs[b] = -rhs[a]
        pressure = factor.solve(rhs)
        residual = np.linalg.norm(matrix @ pressure - rhs) / np.linalg.norm(rhs)
        assert residual < spec["oracle_relative_residual_limit"]
        contraction = float(seed @ pressure)
        np.testing.assert_allclose(contraction, ray["amplitude"] * gradient.sum(), rtol=2e-12, atol=1e-13)
        rows[label] = dict(contraction=contraction, wet_levels=int(np.count_nonzero(width)), relative_residual=float(residual))
        shape = index.shape
        full = np.zeros(shape)
        full[index >= 0] = pressure
        profiles[f"{label}_gradient"] = gradient
        profiles[f"{label}_pressure"] = full
    output.mkdir(exist_ok=True)
    payload = output / "oracle.npz"
    with payload.open("xb") as stream:
        np.savez_compressed(stream, **profiles, wet_surface=index >= 0)
    write(output / "oracle.json", dict(status="verified_sparse_surface_pressure_oracle", wet_pressure_rows=int(matrix.shape[0]),
                                       dual_relative_residual=float(dual_error), rows=rows,
                                       payload_sha256=sha256(payload), specification_sha256=sha256(ROOT / f"{PREFIX}-specification.json"),
                                       producer_sha256=sha256(Path(__file__)), seconds=time.monotonic()-started))


if __name__ == "__main__":
    specification = read(f"{PREFIX}-specification.json")
    assert sha256(Path(__file__)) == specification["oracle_sha256"]
    main(specification, ROOT / PREFIX)
