"""Build the unchanged native dynamics prefix ending after momentum."""

from pathlib import Path
import ast
import copy
import functools
import hashlib
import importlib


def build(prepared, directory):
    module = importlib.import_module("veros.veros")
    source = Path(module.__file__)
    original = next(node for node in ast.walk(ast.parse(source.read_text()))
                    if isinstance(node, ast.FunctionDef) and node.name == "_step_dynamics")
    method = copy.deepcopy(original)

    def timer(node, name):
        return isinstance(node, ast.With) and any(
            isinstance(item.context_expr, ast.Subscript)
            and ast.unparse(item.context_expr.value) == "state.timers"
            and isinstance(item.context_expr.slice, ast.Constant)
            and item.context_expr.slice.value == name for item in node.items
        )

    main_index = next(index for index, node in enumerate(method.body) if timer(node, "main"))
    main = method.body[main_index]
    start = next(index for index, node in enumerate(main.body) if timer(node, "thermodynamics"))
    removed_main = copy.deepcopy(main.body[start:])
    removed_outer = copy.deepcopy(method.body[main_index+1:])
    main.body = main.body[:start]
    method.body = method.body[:main_index+1]
    restored = copy.deepcopy(method)
    restored.body[main_index].body.extend(removed_main)
    restored.body.extend(removed_outer)
    assert ast.dump(restored) == ast.dump(original)
    method = ast.fix_missing_locations(method)
    path = Path(directory) / "momentum_prefix.py"
    assert not path.exists()
    path.write_text(ast.unparse(method) + "\n")
    namespace = dict(vars(module))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    bound = functools.partial(namespace["_step_dynamics"].__call__, prepared._step_dynamics.args[0])

    def prefix(carry, parameters):
        from veros.routines import tracing_context

        state = prepared._make_state(carry.variables, parameters)
        with tracing_context(), state.variables.unlock():
            bound(state)
            return dict(state.variables.items()), state._solver_residual_ok

    return prefix, dict(
        original_source=dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        original_method_ast_sha256=hashlib.sha256(ast.dump(original).encode()).hexdigest(),
        prefix_source=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
        helper=dict(path=__file__, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        last_stage="momentum", retained_prefix_unchanged=True, adopted=False,
    )
