"""Freeze a process-local tighter iterative-solve admission experiment."""

from pathlib import Path
import ast
import copy
import hashlib
import importlib


def install(directory):
    module = importlib.import_module("veros.core.external.solvers.scipy_jax")
    path = Path(module.__file__)
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "JAXSciPySolver")
    original = copy.deepcopy(next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_set_coefficients"))
    method = copy.deepcopy(original)
    targets = [node for node in ast.walk(method) if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "relative_tolerance" for target in node.targets)]
    assert len(targets) == 1
    old_value = targets[0].value
    expected = ast.parse("npx.maximum(1e-8, 100 * npx.finfo(value.dtype).eps) * normalized_norm", mode="eval").body
    assert ast.dump(old_value) == ast.dump(expected)
    targets[0].value = ast.parse("100 * npx.finfo(value.dtype).eps * normalized_norm", mode="eval").body
    restored = copy.deepcopy(method)
    target = next(node for node in ast.walk(restored) if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "relative_tolerance" for target in node.targets))
    target.value = old_value
    assert ast.dump(restored) == ast.dump(original)
    method = ast.fix_missing_locations(method)
    override_path = Path(directory) / "pressure_accuracy_method.py"
    assert not override_path.exists()
    override_path.write_text(ast.unparse(method) + "\n")
    namespace = dict(vars(module))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(override_path), "exec"), namespace)
    module.JAXSciPySolver._set_coefficients = namespace["_set_coefficients"]
    return dict(
        original_source=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
        original_method_ast_sha256=hashlib.sha256(ast.dump(original).encode()).hexdigest(),
        experimental_source=dict(path=str(override_path), sha256=hashlib.sha256(override_path.read_bytes()).hexdigest()),
        helper=dict(path=__file__, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        changed_expression="BiCGSTAB relative residual admission: max(1e-8, 100*eps) to 100*eps",
        physical_gate_unchanged=True, solver_requests_unchanged=True, adopted=False,
    )
