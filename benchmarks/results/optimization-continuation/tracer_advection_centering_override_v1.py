"""Process-local translation-preserving T/S advection arithmetic candidate."""

import ast
import copy
import hashlib
import importlib
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def transformed_function(tracer):
    path = REPOSITORY / "veros/core/thermodynamics.py"
    original = next(node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef)
                    and node.name == "advect_" + ("temperature" if tracer == "temp" else "salinity"))
    assert tracer in ("temp", "salt")
    origin = 10.0 if tracer == "temp" else 35.0
    candidate = copy.deepcopy(original)
    indices = [i for i, node in enumerate(candidate.body) if isinstance(node, ast.Assign)
               and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "dtr"]
    assert len(indices) == 1
    index = indices[0]
    expected = f"advect_tracer(state, vs.{tracer}[..., vs.tau])"
    assert ast.unparse(candidate.body[index].value) == expected
    candidate.body[index].value = ast.parse(
        f"advect_tracer(state, vs.{tracer}[..., vs.tau] - {origin}) + {origin} * "
        f"advect_tracer(state, npx.ones_like(vs.{tracer}[..., vs.tau]))", mode="eval"
    ).body
    restored = copy.deepcopy(candidate)
    restored.body[index] = copy.deepcopy(original.body[index])
    assert ast.dump(restored) == ast.dump(original)
    return path, original, ast.fix_missing_locations(candidate), dict(
        original=ref(path), function=original.name, fixed_global_origin=origin,
        restored_AST_identical=True, changed_statement=index,
        retained="c times the complete native unit-tracer tendency, including its continuity residual; all wet/dry/halo values shift by the same scalar.",
        unchanged="Original advect_tracer, Superbee gradients/limiter/CFL, face masks, geometry, boundary conventions, tendency assignment and direct enthalpy advection.")


def install(directory):
    """Install before model setup; preserve the direct enthalpy-advection path."""
    module = importlib.import_module("veros.core.thermodynamics")
    unchanged = {name: getattr(module, name) for name in ("advect_tracer", "advect_temp_salt_enthalpy")}
    audits = []
    for tracer in ("temp", "salt"):
        path, original, candidate, audit = transformed_function(tracer)
        assert Path(module.__file__).resolve() == path
        output = Path(directory) / ("centered_advect_" + tracer + ".py")
        tree = ast.fix_missing_locations(ast.Module(body=[candidate], type_ignores=[]))
        output.write_text(ast.unparse(tree) + "\n")
        namespace = dict(vars(module))
        exec(compile(tree, str(output), "exec"), namespace)
        setattr(module, original.name, namespace[original.name])
        audits.append(dict(audit, variant=ref(output)))
    assert all(getattr(module, name) is value for name, value in unchanged.items())
    return dict(installer=ref(__file__), candidates=audits, production_source_changed=False,
                direct_enthalpy_advection_operator_identical=True,
                scope="Arithmetic reformulation of the same translation-equivariant conservative advection method. No bitwise identity, native derivative admission, free-surface change or production adoption is established.")
