"""Coordinates for the fixed-mixing basin's physical nonzero spectrum."""

import numpy as np
from scipy.sparse import coo_matrix


def build(report, arrays):
    fields = {row["name"]: row for row in report["fields"]}
    core = []
    for name, row in fields.items():
        slots = arrays["indices_" + name] % 3
        kept = (0,) if name in ("temp", "salt", "u", "v") else (
            (1,) if name in ("du", "dv", "dtemp", "dsalt") else ((0,) if name == "psi" else ())
        )
        core.extend((row["offset"] + np.flatnonzero(np.isin(slots, kept))).tolist())
    core = np.asarray(core)
    size = sum(row["size"] for row in fields.values())
    settings = report["settings"]
    assert not settings["coord_degree"] and not settings["enable_cyclic_x"]
    assert not settings["enable_partial_cells"] and not settings["enable_tke"]
    nx, ny, nz = settings["nx"], settings["ny"], settings["nz"]
    dx, dy, dz = 160000 / nx, 200000 / ny, 2000 / nz

    def cells(name):
        shape = fields[name]["shape"][:-1]
        return list(zip(*np.unravel_index(arrays["indices_" + name].reshape(-1, 3)[:, 0] // 3, shape)))

    wcells = {cell: index for index, cell in enumerate(cells("w"))}
    rows, columns, values = [], [], []
    nu = fields["u"]["size"] // 3
    nq = nu + fields["v"]["size"] // 3
    for name, start, spacing in (("u", 0, dx), ("v", nu, dy)):
        for column, (i, j, k) in enumerate(cells(name), start=start):
            neighbor = (i+1, j) if name == "u" else (i, j+1)
            for level in range(k, nz):
                for cell, sign in (((i, j), -1), (neighbor, 1)):
                    rows.append(wcells[(cell[0], cell[1], level)])
                    columns.append(column)
                    values.append(sign * dz / spacing * fields[name]["scale"] / fields["w"]["scale"])
    vertical = coo_matrix((values, (rows, columns)), shape=(len(wcells), nq)).tocsr()

    def part(vector, name):
        row = fields[name]
        return vector[row["offset"]:row["offset"]+row["size"]].reshape(-1, 3)

    def kinematic_error(vector):
        velocities = np.concatenate((part(vector, "u")[:, 0], part(vector, "v")[:, 0]))
        return part(vector, "w")[:, 0] - vertical @ velocities

    def embed(vector):
        result = np.zeros(size, dtype=np.asarray(vector).dtype)
        result[core] = vector
        part(result, "w")[:, 0] = -kinematic_error(result)
        return result

    def lift(vector, eigenvalue, native):
        result = embed(vector)
        for name in ("temp", "salt", "u", "v", "w"):
            data = part(result, name)
            data[:, 1], data[:, 2] = data[:, 0] / eigenvalue, data[:, 0] / eigenvalue**2
        for name in ("du", "dv", "dtemp", "dsalt"):
            data = part(result, name)
            data[:, 2], data[:, 0] = data[:, 1] / eigenvalue, data[:, 1] / eigenvalue**2
        part(result, "psi")[:, 1] = part(result, "psi")[:, 0] / eigenvalue
        part(result, "psi")[:, 2] = part(result, "psi")[:, 1] / eigenvalue
        image = native(result)
        enthalpy = part(result, "dHd")
        enthalpy[:, 1] = part(image, "dHd")[:, 1] / eigenvalue
        enthalpy[:, 2], enthalpy[:, 0] = enthalpy[:, 1] / eigenvalue, enthalpy[:, 1] / eigenvalue**2
        return result

    reverse = np.full(size, -1, dtype=int)
    reverse[core] = np.arange(core.size)
    q_indices = np.concatenate((fields["u"]["offset"] + np.arange(nu)*3,
                                fields["v"]["offset"] + np.arange(nq-nu)*3))
    coordinates = vertical.tocoo()
    embedding = coo_matrix((np.concatenate((np.ones(core.size), coordinates.data)),
                            (np.concatenate((core, fields["w"]["offset"] + coordinates.row*3)),
                             np.concatenate((np.arange(core.size), reverse[q_indices[coordinates.col]])))),
                           shape=(size, core.size)).tocsc()
    return core, embed, lift, kinematic_error, embedding


def pressure_embedding(report, arrays, core):
    fields = {row["name"]: row for row in report["fields"]}
    settings = report["settings"]
    total = sum(row["size"] for row in fields.values())
    reverse = np.full(total, -1, dtype=int)
    reverse[core] = np.arange(core.size)
    p = fields["psi"]
    p_indices = arrays["indices_psi"].reshape(-1,3)[:,0]//3
    p_cells = list(zip(*np.unravel_index(p_indices, p["shape"][:-1])))
    p_index = {cell: index for index,cell in enumerate(p_cells)}
    rows, columns, values = [], [], []
    for index, cell in enumerate(p_cells):
        rows.append(reverse[p["offset"]+3*index]); columns.append(index); values.append(1/p["scale"])
    for name, spacing in (("u",160000/settings["nx"]),("v",200000/settings["ny"])):
        row = fields[name]
        indices = arrays["indices_"+name].reshape(-1,3)[:,0]//3
        cells = list(zip(*np.unravel_index(indices,row["shape"][:-1])))
        coefficient = settings["dt_mom"]/(row["scale"]*spacing)
        for index,(i,j,k) in enumerate(cells):
            neighbor=(i+1,j) if name=="u" else (i,j+1)
            for cell,sign in (((i,j),1),(neighbor,-1)):
                rows.append(reverse[row["offset"]+3*index]); columns.append(p_index[cell]); values.append(sign*coefficient)
    return coo_matrix((values,(rows,columns)),shape=(core.size,len(p_cells))).tocsc()
