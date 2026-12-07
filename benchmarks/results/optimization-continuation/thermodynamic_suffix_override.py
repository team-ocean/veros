"""Extract the unchanged native dynamics suffix after momentum."""

from pathlib import Path
import ast
import copy
import functools
import hashlib
import importlib


def install(prepared, directory):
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

    main = next(node for node in method.body if timer(node, "main"))
    start = next(index for index, node in enumerate(main.body) if timer(node, "thermodynamics"))
    removed = copy.deepcopy(main.body[:start])
    main.body = main.body[start:]
    restored = copy.deepcopy(method)
    next(node for node in restored.body if timer(node, "main")).body[:0] = removed
    assert ast.dump(restored) == ast.dump(original)
    method = ast.fix_missing_locations(method)
    path = Path(directory) / "thermodynamic_suffix.py"
    assert not path.exists()
    path.write_text(ast.unparse(method) + "\n")
    namespace = dict(vars(module))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    original_bound = prepared._step_dynamics
    prepared._step_dynamics = functools.partial(namespace["_step_dynamics"].__call__, original_bound.args[0])
    return dict(
        original_source=dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        original_method_ast_sha256=hashlib.sha256(ast.dump(original).encode()).hexdigest(),
        suffix_source=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
        helper=dict(path=__file__, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        removed_prefix_ast_sha256=hashlib.sha256(ast.dump(ast.Module(body=removed, type_ignores=[])).encode()).hexdigest(),
        first_stage="thermodynamics", retained_suffix_unchanged=True, adopted=False,
    )
