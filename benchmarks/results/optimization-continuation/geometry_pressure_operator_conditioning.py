"""Estimate pressure conditioning from the saved failing geometry configuration."""

from pathlib import Path
from types import SimpleNamespace
import ast
import hashlib
import json
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, onenormest, splu

root = Path(__file__).resolve().parent
parent_path = root / "geometry-inverse-transpose-localization-gpu/result.json"
parent = json.loads(parent_path.read_text())
output = root / "geometry-pressure-operator-conditioning.json"
assert not output.exists() and parent["status"] == "measured"
started = time.perf_counter()
source_path = Path("veros/core/external/poisson_matrix.py")
solver_path = Path("veros/core/external/solvers/scipy_jax.py")
setup_path = Path("veros/setups/global_4deg/global_4deg.py")
for path in (source_path, solver_path, setup_path, Path("veros/settings.py")):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == parent["provenance"]["source_sha256"][str(path)]
setup = ast.parse(setup_path.read_text())
for name, expected in (("dt_mom", 1800.0), ("dt_tracer", 86400.0)):
    assignments = [node.value for node in ast.walk(setup) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Attribute) and target.attr == name for target in node.targets)]
    assert len(assignments) == 1 and ast.literal_eval(assignments[0]) == expected
settings_tree = ast.parse(Path("veros/settings.py").read_text())
gravity = [value.args[0] for node in ast.walk(settings_tree) if isinstance(node, ast.Dict)
           for key, value in zip(node.keys, node.values) if isinstance(key, ast.Constant) and key.value == "grav"]
assert len(gravity) == 1 and ast.literal_eval(gravity[0]) == 9.81
frame = next(row["arrays"] for row in parent["tangents"] if row["boundary"] == 0)
with Path(frame["path"]).open("rb") as stream:
    assert hashlib.file_digest(stream, "sha256").hexdigest() == frame["sha256"]
names = ("hfacT", "hu", "hv", "dxu", "dxt", "dyu", "dyt", "cosu", "cost")
with np.load(frame["path"]) as arrays:
    values = {name: arrays["value_" + name] for name in names}
shape = values["hu"].shape
values["maskT"] = values["hfacT"] > 0
state = SimpleNamespace(variables=SimpleNamespace(**values), dimensions=shape,
                        settings=SimpleNamespace(grav=9.81, dt_mom=1800.0, dt_tracer=86400.0))


def update(array, index, value):
    array = array.copy()
    array[index] = value
    return array


class Index:
    def __getitem__(self, index):
        return index


tree = ast.parse(source_path.read_text())
function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "assemble_pressure_matrix")
namespace = dict(npx=np, update=update, at=Index(), allocate=lambda dimensions, axes, fill=0: np.full(shape, fill, dtype=float))
exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(source_path), "exec"), namespace)
diags, offsets, mask = namespace["assemble_pressure_matrix"](state)
preconditioner = np.ones(shape)
main = diags[0][2:-2, 2:-2]
preconditioner[2:-2, 2:-2] = np.where(abs(main) > 1e-20, 1 / (main + 1e-20), 1)
diags = [preconditioner * diagonal for diagonal in diags]
nx, ny = shape
west, east = np.zeros(shape), np.zeros(shape)
west[2, 2:-2] = diags[2][2, 2:-2] * mask[2, 2:-2]
east[-3, 2:-2] = diags[1][-3, 2:-2] * mask[-3, 2:-2]
diags[2][2, 2:-2] = 0
diags[1][-3, 2:-2] = 0
diags.extend((west, east))
offsets.extend(((nx - 5, 0), (5 - nx, 0)))
rows, columns, entries = [], [], []
i, j = np.indices(shape)
for diagonal, (di, dj) in zip(diags, offsets):
    valid = (i + di >= 0) & (i + di < nx) & (j + dj >= 0) & (j + dj < ny)
    rows.extend((i * ny + j)[valid])
    columns.extend(((i + di) * ny + j + dj)[valid])
    entries.extend(diagonal[valid])
matrix = coo_matrix((entries, (rows, columns)), shape=(nx * ny, nx * ny)).tocsc()
matrix.eliminate_zeros()
factor = splu(matrix)
inverse = LinearOperator(matrix.shape, matvec=factor.solve, rmatvec=lambda value: factor.solve(value, trans="T"))
np.random.seed(0)
norm = float(abs(matrix).sum(axis=0).max())
inverse_norm = float(onenormest(inverse))
rng = np.random.default_rng(0)
rhs, seed = rng.normal(size=matrix.shape[0]), rng.normal(size=matrix.shape[0])
solution, adjoint = factor.solve(rhs), factor.solve(seed, trans="T")
forward, reverse = float(seed @ solution), float(adjoint @ rhs)
report = dict(
    status="measured", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()), frame=frame,
    shape=list(shape), coordinates=matrix.shape[0], nonzeros=matrix.nnz,
    matrix_one_norm=norm, estimated_inverse_one_norm=inverse_norm,
    estimated_one_norm_condition_lower_bound=norm * inverse_norm,
    direct_primal_relative_residual=float(np.linalg.norm(matrix @ solution - rhs) / np.linalg.norm(rhs)),
    direct_transpose_relative_residual=float(np.linalg.norm(matrix.T @ adjoint - seed) / np.linalg.norm(seed)),
    direct_transpose_contraction_difference=reverse-forward,
    new_ocean_steps=0, new_ad_products=0, completed_case=False,
    scope="NumPy execution of the source-bound pressure assembly, with wet masks reconstructed from saved positive "
          "partial-cell fractions and explicit native Jacobi/cyclic transformations. Estimate the full pressure "
          "operator's inverse one-norm with sparse LU. Random-RHS LU transpose checks do not verify the native "
          "iterative solver, geometry-coefficient derivatives or any timestep transpose. The estimated condition "
          "number is a lower bound, not a rigorous upper error bound or a causal attribution.",
    seconds=time.perf_counter()-started,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: report[key] for key in ("status", "coordinates", "estimated_one_norm_condition_lower_bound", "seconds")}))
