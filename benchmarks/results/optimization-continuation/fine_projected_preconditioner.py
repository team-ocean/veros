"""Constrained inverse of the approximate shifted correction equation."""

import numpy as np
from fine_kinematic_preconditioner import build as kinematic_build


def build(report, arrays, shift):
    inverse, model, metrics = kinematic_build(report, arrays, shift)
    vector = arrays["vector"]
    np.testing.assert_allclose(np.vdot(vector, vector), 1, atol=1e-12)
    inverse_vector = inverse(vector)
    denominator = np.vdot(vector, inverse_vector)
    assert abs(denominator) > 1e-12 * np.linalg.norm(inverse_vector)

    def project(value):
        return value - vector * np.vdot(vector, value)

    def constrained_inverse(rhs):
        result = inverse(project(rhs))
        result -= inverse_vector * (np.vdot(vector, result) / denominator)
        return project(result) + vector * np.vdot(vector, rhs)

    metrics.update(projected_inverse_denominator_real=float(denominator.real),
                   projected_inverse_denominator_imag=float(denominator.imag))
    return constrained_inverse, model, metrics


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
    output = root / "fine-projected-preconditioner-algebra.json"
    assert not output.exists()
    started = time.perf_counter()
    with np.load(snapshot) as data:
        arrays = {name: data[name] for name in data.files}
    shift = complex(prior["candidate"]["real"], prior["candidate"]["imag"])
    inverse, model, metrics = build(prior, arrays, shift)
    metrics.pop("kinematic_error")
    naive_inverse, _, _ = kinematic_build(prior, arrays, shift)
    vector = arrays["vector"]

    def project(value):
        return value - vector * np.vdot(vector, value)

    def equation(value):
        part = project(value)
        return project(shift * part - model(part)) + vector * np.vdot(vector, value)

    rng = np.random.default_rng(714)
    rhs = rng.normal(size=vector.size) + 1j * rng.normal(size=vector.size)
    solution = inverse(rhs)
    error = float(np.linalg.norm(equation(solution) - rhs) / np.linalg.norm(rhs))
    assert error < 1e-9, error
    naive = project(naive_inverse(project(rhs))) + vector * np.vdot(vector, rhs)
    naive_error = float(np.linalg.norm(equation(naive) - rhs) / np.linalg.norm(rhs))
    record = dict(status="passed", seconds=time.perf_counter()-started,
                  producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
                  parent=dict(path=str(parent.resolve()), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
                  constrained_model_equation_residual=error, orthogonally_sandwiched_inverse_residual=naive_error,
                  metrics=metrics, new_ocean_operator_calls=0,
                  scope="Solve the projected approximate shifted equation by its constrained inverse. K r is corrected by K v (v* K r)/(v* K v); orthogonally sandwiching K alone is not the inverse of the projected model. Native-equation convergence remains a separate gate.")
    output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))
