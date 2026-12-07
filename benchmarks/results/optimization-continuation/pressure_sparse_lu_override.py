"""Install an independent pressure-solve oracle for a process-local diagnostic."""

from pathlib import Path
import ast
import copy
import hashlib
import importlib
import threading

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def install(directory, record):
    module = importlib.import_module("veros.core.external.solvers.scipy_jax")
    source = Path(module.__file__)
    cls = next(node for node in ast.parse(source.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == "JAXSciPySolver")
    original = next(node for node in cls.body
                    if isinstance(node, ast.FunctionDef) and node.name == "_set_coefficients")
    method = copy.deepcopy(original)
    solve = next(node for node in ast.walk(method)
                 if isinstance(node, ast.FunctionDef) and node.name == "solve")
    solve.args.args.append(ast.arg(arg="transposed"))
    solve.body = ast.parse(
        "solution = jax.pure_callback(_pressure_sparse_lu, "
        "jax.ShapeDtypeStruct(value.shape, value.dtype), value, matrix_diags, "
        "npx.asarray(offsets, dtype='int32'), npx.asarray(transposed, dtype='int32'))\n"
        "jax.debug.callback(_record_pressure_lu, npx.asarray(transposed, dtype='int32'), "
        "value, solution, operator(solution)-value, matrix_diags, "
        "npx.asarray(offsets, dtype='int32'), ordered=True)\n"
        "return solution"
    ).body
    calls = [node for node in ast.walk(method) if isinstance(node, ast.Call)
             and ast.unparse(node.func) == "jax.lax.custom_linear_solve"]
    assert len(calls) == 1
    for keyword in calls[0].keywords:
        if keyword.arg in ("solve", "transpose_solve"):
            tag = int(keyword.arg == "transpose_solve")
            keyword.value = ast.parse(f"lambda operator, value: solve(operator, value, {tag})", mode="eval").body
    restored = copy.deepcopy(method)
    old_solve = next(node for node in ast.walk(original)
                     if isinstance(node, ast.FunctionDef) and node.name == "solve")
    restored_solve = next(node for node in ast.walk(restored)
                          if isinstance(node, ast.FunctionDef) and node.name == "solve")
    restored_solve.args, restored_solve.body = copy.deepcopy(old_solve.args), copy.deepcopy(old_solve.body)
    restored_call = next(node for node in ast.walk(restored) if isinstance(node, ast.Call)
                         and ast.unparse(node.func) == "jax.lax.custom_linear_solve")
    for keyword in restored_call.keywords:
        if keyword.arg in ("solve", "transpose_solve"):
            keyword.value = ast.Name(id="solve", ctx=ast.Load())
    assert ast.dump(restored) == ast.dump(original)
    method = ast.fix_missing_locations(method)
    generated = Path(directory) / "pressure_sparse_lu_method.py"
    assert not generated.exists()
    generated.write_text(ast.unparse(method) + "\n")
    cache = {}
    lock = threading.Lock()

    def host_solve(rhs, diagonals, offsets, transposed):
        rhs = np.asarray(rhs)
        offsets = np.asarray(offsets)
        key = (rhs.shape, offsets.tobytes(), tuple(np.asarray(diag).tobytes() for diag in diagonals))
        with lock:
            if cache.get("key") != key:
                i, j = np.indices(rhs.shape)
                rows, columns, entries = [], [], []
                for diagonal, (di, dj) in zip(diagonals, offsets):
                    valid = (i+di >= 0) & (i+di < rhs.shape[0]) & (j+dj >= 0) & (j+dj < rhs.shape[1])
                    rows.extend((i*rhs.shape[1]+j)[valid])
                    columns.extend(((i+di)*rhs.shape[1]+j+dj)[valid])
                    entries.extend(np.asarray(diagonal)[valid])
                matrix = coo_matrix((entries, (rows, columns)), shape=(rhs.size, rhs.size)).tocsc()
                matrix.eliminate_zeros()
                cache.update(key=key, factor=splu(matrix))
            solution = cache["factor"].solve(rhs.ravel(), trans="T" if int(transposed) else "N")
        return np.asarray(solution.reshape(rhs.shape), dtype=rhs.dtype)

    namespace = dict(vars(module), _pressure_sparse_lu=host_solve, _record_pressure_lu=record)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(generated), "exec"), namespace)
    module.JAXSciPySolver._set_coefficients = namespace["_set_coefficients"]
    return dict(
        original_source=dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        original_method_ast_sha256=hashlib.sha256(ast.dump(original).encode()).hexdigest(),
        experimental_source=dict(path=str(generated), sha256=hashlib.sha256(generated.read_bytes()).hexdigest()),
        helper=dict(path=__file__, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        physical_gate_unchanged=True, operator_and_implicit_rule_unchanged=True, adopted=False,
        scope="Replace primal/tangent/transpose iterative solve callbacks by independent host sparse LU. "
              "Retain the native operator, coefficient derivatives and outer physical gate. "
              "Record executed solves through an ordered diagnostic callback.",
    )
