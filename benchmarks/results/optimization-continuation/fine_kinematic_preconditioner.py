"""Sparse fixed-basin momentum/continuity preconditioner pilot."""

import numpy as np
from scipy.sparse import bmat, coo_matrix, eye
from scipy.sparse.linalg import splu
from fine_companion_preconditioner import build as local_build


def build(report, arrays, shift):
    """Approximate the original map with native staggered pressure coupling.

    Fixed uniform Cartesian geometry, local tracer restoring, Coriolis,
    Rayleigh drag, and all history shifts are retained. Spatial friction,
    implicit vertical viscosity, advection, and tracer/velocity coupling are
    omitted. This model is used only to precondition the unchanged operator.
    """
    settings = report["settings"]
    assert not settings["coord_degree"] and not settings["enable_cyclic_x"]
    assert not settings["enable_partial_cells"]
    fields = {row["name"]: row for row in report["fields"]}
    local_inverse, local_model, metrics = local_build(report, arrays, shift)
    nx, ny, nz = settings["nx"], settings["ny"], settings["nz"]
    dx, dy, dz = 160000 / nx, 200000 / ny, 2000 / nz
    alpha, beta = 1.5 + settings["AB_eps"], .5 + settings["AB_eps"]
    dt, gdt = settings["dt_mom"], settings["grav"] * settings["dt_tracer"]
    rate = 1 - dt * settings["r_ray"]
    f = report["local_rayleigh_coriolis_AB_model"]["coriolis"]
    for name, expected in (("u", .1), ("v", .1), ("psi", 4.), ("du", .1 / dt), ("dv", .1 / dt)):
        assert abs(fields[name]["scale"] - expected) < 1e-14
    velocity_scale, pressure_scale = fields["u"]["scale"], fields["psi"]["scale"]
    coordinates = {}
    for name in ("u", "v", "w", "psi"):
        indices = arrays["indices_" + name].reshape(-1, 3)[:, 0] // 3
        coordinates[name] = list(zip(*np.unravel_index(indices, fields[name]["shape"][:-1])))
    u_index = {cell: index for index, cell in enumerate(coordinates["u"])}
    nu = len(u_index)
    v_index = {cell: nu + index for index, cell in enumerate(coordinates["v"])}
    nq = nu + len(v_index)
    p_index = {cell: index for index, cell in enumerate(coordinates["psi"])}
    npres = len(p_index)
    assert npres == nx * ny and nu == (nx - 1) * ny * nz
    assert len(v_index) == nx * (ny - 1) * nz
    w_index = {cell: index for index, cell in enumerate(coordinates["w"])}
    wr, wc, wv = [], [], []
    nr, nc, nv, gr, gc, gv, dr, dc, dv = ([] for _ in range(9))
    for name, index, other in (("u", u_index, v_index), ("v", v_index, u_index)):
        for (i, j, k), row in index.items():
            if name == "u":
                neighbors = ((i, j, k), (i, j-1, k), (i+1, j, k), (i+1, j-1, k))
                right, spacing, sign = (i+1, j), dx, 1
            else:
                neighbors = ((i, j, k), (i-1, j, k), (i, j+1, k), (i-1, j+1, k))
                right, spacing, sign = (i, j+1), dy, -1
            for neighbor in neighbors:
                if neighbor in other:
                    nr.append(row); nc.append(other[neighbor]); nv.append(sign * .25 * f)
            for cell, coefficient in (((i, j), -1 / spacing), (right, 1 / spacing)):
                gr.append(row); gc.append(p_index[cell]); gv.append(coefficient)
                dr.append(p_index[cell]); dc.append(row); dv.append(-coefficient * dz)
                for level in range(k, nz):
                    wr.append(w_index[(cell[0], cell[1], level)])
                    wc.append(row)
                    wv.append(coefficient * dz)
    coriolis = coo_matrix((nv, (nr, nc)), shape=(nq, nq)).tocsc()
    gradient = coo_matrix((gv, (gr, gc)), shape=(nq, npres)).tocsc()
    divergence = coo_matrix((dv, (dr, dc)), shape=(npres, nq)).tocsc()
    vertical = coo_matrix((wv, (wr, wc)), shape=(len(w_index), nq)).tocsc()
    w_scale = velocity_scale / fields["w"]["scale"]
    assert np.max(abs((coriolis + coriolis.T).data), initial=0) < 1e-15
    momentum = (shift - rate) * eye(nq) - dt * (alpha - beta / shift) * coriolis
    coupled = bmat([
        [momentum, dt * shift * pressure_scale / velocity_scale * gradient],
        [gdt * shift * velocity_scale / pressure_scale * divergence, (shift - 1) * eye(npres)],
    ], format="csc")
    factor = splu(coupled)
    pressure = splu((eye(npres) - gdt * dt * divergence @ gradient).tocsc().astype(complex))

    def pieces(vector):
        return {name: np.asarray(vector[row["offset"]:row["offset"] + row["size"]]).reshape(-1, 3)
                for name, row in fields.items()}

    def finish(vector, changed):
        result = np.asarray(vector, dtype=complex).copy()
        for name, values in changed.items():
            row = fields[name]
            result[row["offset"]:row["offset"] + row["size"]] = values.reshape(-1)
        return result

    def inverse(vector):
        rhs = pieces(vector)
        bq = np.concatenate((rhs["u"][:, 0], rhs["v"][:, 0]))
        bh = np.concatenate((rhs["du"][:, 1], rhs["dv"][:, 1]))
        bp = rhs["psi"][:, 0] - np.mean(rhs["psi"][:, 0])
        force_q = bq - beta / shift * bh + dt * pressure_scale / velocity_scale * (gradient @ bp)
        force_p = gdt * velocity_scale / pressure_scale * (divergence @ bq) + bp
        solution = factor.solve(np.concatenate((force_q, force_p)))
        q, p = solution[:nq], solution[nq:]
        p -= np.mean(p)
        memory = (bh + dt * (coriolis @ q)) / shift
        changed = {}
        for name, derivative, section in (("u", "du", slice(None, nu)), ("v", "dv", slice(nu, None))):
            velocity, tendency = np.empty_like(rhs[name]), np.empty_like(rhs[derivative])
            velocity[:, 0] = q[section]
            velocity[:, 1] = (rhs[name][:, 1] + velocity[:, 0]) / shift
            velocity[:, 2] = (rhs[name][:, 2] + velocity[:, 1]) / shift
            tendency[:, 1] = memory[section]
            tendency[:, 2] = (rhs[derivative][:, 2] + tendency[:, 1]) / shift
            tendency[:, 0] = (rhs[derivative][:, 0] + tendency[:, 2]) / shift
            changed[name], changed[derivative] = velocity, tendency
        p0 = p + np.mean(rhs["psi"][:, 0]) / shift
        p1 = (rhs["psi"][:, 1] + p) / shift
        p2 = (rhs["psi"][:, 2] + p1 - np.mean(p1)) / shift
        changed["psi"] = np.column_stack((p0, p1, p2))
        w0 = w_scale * (vertical @ q) + (rhs["w"][:, 0] - w_scale * (vertical @ bq)) / shift
        w1 = (rhs["w"][:, 1] + w0) / shift
        w2 = (rhs["w"][:, 2] + w1) / shift
        changed["w"] = np.column_stack((w0, w1, w2))
        return finish(local_inverse(vector), changed)

    def model(vector):
        old = pieces(vector)
        q = np.concatenate((old["u"][:, 0], old["v"][:, 0]))
        memory = np.concatenate((old["du"][:, 1], old["dv"][:, 1]))
        derivative = dt * (coriolis @ q)
        predicted = rate * q + alpha * derivative - beta * memory
        pold = old["psi"][:, 0] - np.mean(old["psi"][:, 0])
        p = pressure.solve(pold - gdt * velocity_scale / pressure_scale * (divergence @ predicted))
        p -= np.mean(p)
        updated = predicted - dt * pressure_scale / velocity_scale * (gradient @ p)
        changed = {}
        for name, tendency, section in (("u", "du", slice(None, nu)), ("v", "dv", slice(nu, None))):
            changed[name] = np.column_stack((updated[section], old[name][:, 0], old[name][:, 1]))
            changed[tendency] = np.column_stack((old[tendency][:, 2], derivative[section], old[tendency][:, 1]))
        changed["psi"] = np.column_stack((p, pold, old["psi"][:, 1] - np.mean(old["psi"][:, 1])))
        changed["w"] = np.column_stack((w_scale * (vertical @ updated), old["w"][:, 0], old["w"][:, 1]))
        return finish(local_model(vector), changed)

    metrics.update(sparse_unknowns=coupled.shape[0], sparse_nonzeros=coupled.nnz,
                   factor_nonzeros=factor.L.nnz + factor.U.nnz,
                   model="staggered Coriolis, Rayleigh, free surface, diagnosed vertical velocity, tracer restoring and histories")
    def kinematic_error(vector):
        parts = pieces(vector)
        q = np.concatenate((parts["u"][:, 0], parts["v"][:, 0]))
        return parts["w"][:, 0] - w_scale * (vertical @ q)

    metrics["kinematic_error"] = kinematic_error
    return inverse, model, metrics


if __name__ == "__main__":
    from pathlib import Path
    import hashlib
    import json
    import time

    root = Path(__file__).parent
    parent = root / "fine-mode-layout/products.json"
    prior = json.loads(parent.read_text())
    snapshot = Path(prior["layout_snapshot"]["path"])
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == prior["layout_snapshot"]["sha256"]
    output = root / "fine-kinematic-algebra.json"
    assert not output.exists()
    started = time.perf_counter()
    with np.load(snapshot) as data:
        arrays = {name: data[name] for name in data.files}
    shift = complex(prior["candidate"]["real"], prior["candidate"]["imag"])
    inverse, model, metrics = build(prior, arrays, shift)
    kinematic_error = metrics.pop("kinematic_error")
    kinematic_residual = float(np.linalg.norm(kinematic_error(arrays["mapped_vector"])))
    assert kinematic_residual < 1e-12
    rng = np.random.default_rng(513)
    rhs = rng.normal(size=arrays["state"].size) + 1j * rng.normal(size=arrays["state"].size)
    solution = inverse(rhs)
    error = float(np.linalg.norm(shift * solution - model(solution) - rhs) / np.linalg.norm(rhs))
    assert error < 1e-9, error
    report = dict(status="passed", seconds=time.perf_counter()-started,
                  producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
                  parent=dict(path=str(parent.resolve()), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
                  model_equation_relative_residual=error, native_saved_image_kinematic_residual=kinematic_residual, metrics=metrics, new_ocean_operator_calls=0,
                  scope="Algebra check of a sparse pressure-coupled preconditioner. The original native shifted equation and eigenpair remain unassessed by this check.")
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
