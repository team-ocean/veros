"""Source-audited process-local tracer increment solves for research probes."""

import ast
import copy
import hashlib
import importlib
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[3]


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def increment_rhs(old, delta, thickness, water_mask):
    """Conservative backward-Euler increment RHS on the actual wet faces.

    Delta contains dt*kappa/distance at each upper interface. The last entry
    is the native zero boundary conductance. Surface tracer sources are added
    by the unchanged caller after constructing this RHS.
    """
    from veros.core.operators import numpy as npx

    paired = water_mask[..., :-1] & water_mask[..., 1:]
    flux = npx.where(paired, delta[..., :-1] * (old[..., 1:] - old[..., :-1]), 0.0)
    upper = npx.pad(flux, ((0, 0), (0, 0), (0, 1)))
    lower = npx.pad(flux, ((0, 0), (0, 0), (1, 0)))
    return npx.where(water_mask, (upper - lower) / thickness, 0.0)


def transformed_function(kind):
    """Build a candidate AST and prove the remaining numerical source intact."""
    if kind == "redi":
        path = REPOSITORY / "veros/core/isoneutral/diffusion.py"
        name = "_calc_implicit_part"
    elif kind == "vertical":
        path = REPOSITORY / "veros/core/thermodynamics.py"
        name = "vertmix_tempsalt"
    else:
        raise ValueError(kind)
    original = next(node for node in ast.parse(path.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == name)
    candidate = copy.deepcopy(original)
    changed = {}

    def remember(index):
        assert index not in changed
        changed[index] = copy.deepcopy(candidate.body[index])

    def rhs(old):
        return ast.Call(func=ast.Name(id="increment_rhs", ctx=ast.Load()),
                        args=[copy.deepcopy(old), ast.Name(id="delta", ctx=ast.Load()),
                              ast.Name(id="thickness", ctx=ast.Load()), ast.Name(id="water_mask", ctx=ast.Load())],
                        keywords=[])

    if kind == "redi":
        for index, node in enumerate(candidate.body):
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id == "sol":
                    assert ast.unparse(node.value.func) == "utilities.solve_implicit"
                    assert ast.unparse(node.value.args[3]) == "tr[2:-2, 2:-2, :, vs.taup1]"
                    remember(index)
                    node.value.args[3] = rhs(node.value.args[3])
                elif node.targets[0].id == "implicit_part":
                    assert ast.unparse(node.value.func) == "npx.where"
                    assert ast.unparse(node.value.args[1]) == "sol"
                    remember(index)
                    node.value.args[1] = ast.BinOp(left=copy.deepcopy(node.value.args[2]), op=ast.Add(),
                                                 right=ast.Name(id="sol", ctx=ast.Load()))
        assert len(changed) == 2
    else:
        replaced_rhs, replaced_updates = [], []
        for index, node in enumerate(candidate.body):
            if not isinstance(node, ast.Assign):
                continue
            target = ast.unparse(node.targets[0])
            if target == "d_tri" and isinstance(node.value, ast.Subscript):
                text = ast.unparse(node.value)
                if isinstance(node.value.value, ast.Call) and ast.unparse(node.value.value.func) == "allocate":
                    continue
                assert text in ("vs.temp[2:-2, 2:-2, :, vs.taup1]", "vs.salt[2:-2, 2:-2, :, vs.taup1]")
                remember(index)
                replaced_rhs.append(text)
                node.value = rhs(node.value)
            elif target in ("vs.temp", "vs.salt") and isinstance(node.value, ast.Call):
                where = node.value.args[-1]
                if not isinstance(where, ast.Call) or ast.unparse(where.func) != "npx.where":
                    continue
                assert ast.unparse(where.args[0]) == "water_mask" and ast.unparse(where.args[1]) == "sol"
                remember(index)
                replaced_updates.append(target)
                where.args[1] = ast.BinOp(left=copy.deepcopy(where.args[2]), op=ast.Add(),
                                         right=ast.Name(id="sol", ctx=ast.Load()))
        assert len(changed) == 4 and len(replaced_rhs) == len(replaced_updates) == 2
    restored = copy.deepcopy(candidate)
    for index, statement in changed.items():
        restored.body[index] = statement
    assert ast.dump(restored) == ast.dump(original)
    return path, original, ast.fix_missing_locations(candidate), dict(
        original=ref(path), function=name, changed_statement_indices=sorted(changed),
        restoring_changed_statements_matches_original_AST=True,
        unchanged="Matrices, bottom-edge diagonals, masks, surface-source additions, dry fallback, boundary exchange and final-minus-initial diagnostics.")


def install(directory):
    """Install both candidates before any model setup or compiled timestep."""
    directory = Path(directory)
    result = dict(helper=ref(__file__), candidates=[], production_source_changed=False,
        scope="Research increment arithmetic on the ideal conservative backward-Euler equations. Rounded assembled diagonals need not retain exact row sums, so bitwise identity or exact equivalence to the rounded absolute-tracer linear system is not claimed.")
    for kind, module_name in (("redi", "veros.core.isoneutral.diffusion"), ("vertical", "veros.core.thermodynamics")):
        path, original, candidate, audit = transformed_function(kind)
        module = importlib.import_module(module_name)
        assert Path(module.__file__).resolve() == path
        tree = ast.fix_missing_locations(ast.Module(body=[candidate], type_ignores=[]))
        output = directory / ("increment_" + kind + ".py")
        output.write_text(ast.unparse(tree) + "\n")
        namespace = dict(vars(module), increment_rhs=increment_rhs)
        exec(compile(tree, str(output), "exec"), namespace)
        setattr(module, original.name, namespace[original.name])
        result["candidates"].append(dict(audit, variant=ref(output)))
    return result
