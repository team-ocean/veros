"""Local fixed-mixing basin model for a bounded spectral correction pilot."""

import numpy as np


def build(report, arrays, shift):
    """Return an approximate map and an exact solve of its shifted equation.

    The model retains history shifts, tracer restoring, Rayleigh drag, and local
    Coriolis coupling. It omits staggering, pressure, viscosity, and advection.
    It is a solver preconditioner only; it does not replace a physical map.
    """
    settings = report["settings"]
    fields = {row["name"]: row for row in report["fields"]}
    assert set(fields) == {"temp", "salt", "u", "v", "w", "du", "dv", "dtemp", "dsalt", "dHd", "psi"}
    assert not settings["enable_tke"] and not settings["enable_streamfunction"]
    size = sum(row["size"] for row in fields.values())
    dt = settings["dt_mom"]
    f = report["local_rayleigh_coriolis_AB_model"]["coriolis"]
    alpha, beta = 1.5 + settings["AB_eps"], .5 + settings["AB_eps"]
    rate = 1 - dt * settings["r_ray"]
    tendency = {"dHd", "dtemp", "dsalt", "du", "dv"}
    cells = {}
    for name, row in fields.items():
        indices = arrays["indices_" + name].reshape(-1, 3)
        np.testing.assert_array_equal(indices % 3, np.broadcast_to(np.arange(3), indices.shape))
        cells[name] = indices[:, 0] // 3
    np.testing.assert_array_equal(cells["u"], cells["du"])
    np.testing.assert_array_equal(cells["v"], cells["dv"])
    _, upos, vpos = np.intersect1d(cells["u"], cells["v"], return_indices=True)
    only_u = np.setdiff1d(np.arange(cells["u"].size), upos)
    only_v = np.setdiff1d(np.arange(cells["v"].size), vpos)

    def history(updated):
        matrix = np.zeros((3, 3))
        if updated == 0:
            matrix[1, 0], matrix[2, 1] = 1, 1
        else:
            matrix[0, 2], matrix[2, 1] = 1, 1
        return matrix

    single = np.zeros((6, 6))
    single[:3, :3], single[3:, 3:] = history(0), history(1)
    single[0, 0], single[0, 4] = rate, -beta
    coupled = np.zeros((12, 12))
    for start, updated in ((0, 0), (3, 0), (6, 1), (9, 1)):
        coupled[start:start+3, start:start+3] = history(updated)
    coupled[0, 0], coupled[3, 3] = rate, rate
    coupled[0, 3], coupled[3, 0] = alpha * dt * f, -alpha * dt * f
    coupled[0, 7], coupled[3, 10] = -beta, -beta
    coupled[7, 3], coupled[10, 0] = dt * f, -dt * f
    matrices = {}
    for name in fields:
        model = history(1 if name in tendency else 0)
        if name in ("temp", "salt"):
            model[0, 0] = 1 - settings["dt_tracer"] / (10 * 86400)
        matrices[name] = model
    inverses = {name: np.linalg.inv(shift * np.eye(3) - matrix) for name, matrix in matrices.items()}
    inverse_single = np.linalg.inv(shift * np.eye(6) - single)
    inverse_coupled = np.linalg.inv(shift * np.eye(12) - coupled)

    def action(vector, inverse):
        pieces, result = {}, {}
        for name, row in fields.items():
            pieces[name] = np.asarray(vector[row["offset"]:row["offset"] + row["size"]]).reshape(-1, 3)
            matrix = inverses[name] if inverse else matrices[name]
            result[name] = pieces[name] @ matrix.T
        joined = np.concatenate((pieces["u"][upos], pieces["v"][vpos],
                                 pieces["du"][upos], pieces["dv"][vpos]), axis=1)
        values = joined @ (inverse_coupled if inverse else coupled).T
        for column, name, positions in ((0, "u", upos), (3, "v", vpos), (6, "du", upos), (9, "dv", vpos)):
            result[name][positions] = values[:, column:column+3]
        for name, derivative, positions in (("u", "du", only_u), ("v", "dv", only_v)):
            joined = np.concatenate((pieces[name][positions], pieces[derivative][positions]), axis=1)
            values = joined @ (inverse_single if inverse else single).T
            result[name][positions], result[derivative][positions] = values[:, :3], values[:, 3:]
        output = np.empty(size, dtype=np.result_type(vector, shift))
        for name, row in fields.items():
            output[row["offset"]:row["offset"] + row["size"]] = result[name].reshape(-1)
        return output

    return (lambda vector: action(vector, True)), (lambda vector: action(vector, False)), dict(
        interior_block_condition=float(np.linalg.cond(shift * np.eye(12) - coupled)),
        unmatched_block_condition=float(np.linalg.cond(shift * np.eye(6) - single)),
        coupled_velocity_cells=upos.size, unmatched_u_cells=only_u.size, unmatched_v_cells=only_v.size,
    )


if __name__ == "__main__":
    from pathlib import Path
    import hashlib
    import json
    import time

    root = Path(__file__).parent
    parent = root / "fine-mode-layout/products.json"
    prior = json.loads(parent.read_text())
    reference = prior["layout_snapshot"]
    snapshot = Path(reference["path"])
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == reference["sha256"]
    output = root / "fine-companion-algebra.json"
    assert not output.exists()
    started = time.perf_counter()
    with np.load(snapshot) as loaded:
        arrays = {name: loaded[name] for name in loaded.files}
    shift = complex(prior["candidate"]["real"], prior["candidate"]["imag"])
    inverse, model, metrics = build(prior, arrays, shift)
    rng = np.random.default_rng(412)
    rhs = rng.normal(size=arrays["state"].size) + 1j * rng.normal(size=arrays["state"].size)
    solution = inverse(rhs)
    error = float(np.linalg.norm(shift * solution - model(solution) - rhs) / np.linalg.norm(rhs))
    assert error < 1e-10
    original_residual = arrays["mapped_vector"] - shift * arrays["vector"]
    direction = inverse(original_residual)
    direction -= arrays["vector"] * np.vdot(arrays["vector"], direction)
    target = root / "fine-companion-direction.npz"
    assert not target.exists()
    np.savez_compressed(target, direction=direction, residual=original_residual)
    report = dict(
        status="passed", seconds=time.perf_counter() - started,
        producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        parent=dict(path=str(parent.resolve()), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
        model_equation_relative_residual=error, metrics=metrics,
        direction=dict(path=str(target.resolve()), sha256=hashlib.sha256(target.read_bytes()).hexdigest()),
        direction_norm=float(np.linalg.norm(direction)), new_ocean_operator_calls=0, new_inverse_solves=0,
        scope="Exact complex inverse of an approximate local history/Coriolis/drag/restoring model. This verifies its algebra only. Native shifted-equation reduction and spectrum coverage remain unassessed.",
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
