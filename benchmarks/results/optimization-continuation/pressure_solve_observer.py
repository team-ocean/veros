"""Install a process-local observation of unchanged native pressure solves."""

from pathlib import Path
import ast
import copy
import hashlib
import importlib


def install(directory, callback):
    module = importlib.import_module("veros.core.external.solvers.scipy_jax")
    path = Path(module.__file__)
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "JAXSciPySolver")
    method = copy.deepcopy(next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_set_coefficients"))
    original_ast = ast.dump(method)
    solve = next(node for node in ast.walk(method) if isinstance(node, ast.FunctionDef) and node.name == "solve")
    solve.args.args.append(ast.arg(arg="observation_tag"))
    returned = solve.body[-1]
    assert isinstance(returned, ast.Return)
    solve.body[-1:] = [ast.Assign(targets=[ast.Name(id="observed_solution", ctx=ast.Store())], value=returned.value)] + ast.parse(
        "jax.debug.callback(_record_native_pressure_solve, npx.asarray(observation_tag, dtype='int32'), "
        "value, observed_solution, operator(observed_solution)-value, converged, scale, "
        "npx.linalg.norm(residual), relative_tolerance, physical_tolerance, matrix_diags, "
        "boundary_mask, rhs_scale, npx.asarray(offsets, dtype='int32'), ordered=True)\n"
        "return observed_solution"
    ).body
    calls = [node for node in ast.walk(method) if isinstance(node, ast.Call)
             and ast.unparse(node.func) == "jax.lax.custom_linear_solve"]
    assert len(calls) == 1
    for keyword in calls[0].keywords:
        if keyword.arg in ("solve", "transpose_solve"):
            tag = int(keyword.arg == "transpose_solve")
            keyword.value = ast.parse(f"lambda operator, value: solve(operator, value, {tag})", mode="eval").body
    method = ast.fix_missing_locations(method)
    override_path = Path(directory) / "observed_pressure_method.py"
    assert not override_path.exists()
    override_path.write_text(ast.unparse(method) + "\n")
    namespace = dict(vars(module), _record_native_pressure_solve=callback)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(override_path), "exec"), namespace)
    module.JAXSciPySolver._set_coefficients = namespace["_set_coefficients"]
    return dict(
        original_source=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
        original_method_ast_sha256=hashlib.sha256(original_ast.encode()).hexdigest(),
        observed_source=dict(path=str(override_path), sha256=hashlib.sha256(override_path.read_bytes()).hexdigest()),
        helper=dict(path=__file__, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        scope="Same numerical return expression, tolerances and solver branches; add solve direction tags and an ordered diagnostic callback.",
    )
