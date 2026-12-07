"""Source-audited process-local setup and prescribed-pressure selection."""

import ast
import copy
import hashlib
import importlib
from pathlib import Path


FIELD = "passage_pressure_density_fixed"


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def setup_factory(directory, specification):
    from benchmarks.ad_demos import passage_response
    import jax.numpy as jnp

    initialization_source = checked(specification["smooth_initialization_source"])
    initialization_tree = ast.parse(initialization_source.read_text())
    initialization = next(node for node in initialization_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "smooth_initial_tracers")
    initialization_module = ast.fix_missing_locations(ast.Module(body=[initialization], type_ignores=[]))
    initialization_path = Path(directory) / "physical_smooth_initialization.py"
    initialization_path.write_text(ast.unparse(initialization_module) + "\n")
    namespace = dict(vars(passage_response), jnp=jnp, ORIGINAL_INITIAL_TRACERS=passage_response.initial_tracers)
    exec(compile(initialization_module, str(initialization_path), "exec"), namespace)

    prior_source = checked(specification["factory_source"])
    tree = ast.parse(prior_source.read_text())
    original = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "simulation")
    changed = copy.deepcopy(original)
    parameter = next(node for node in ast.walk(changed)
        if isinstance(node, ast.FunctionDef) and node.name == "set_parameter")
    additions = ast.parse('''
from veros.variables import Variable
state.var_meta["passage_pressure_density_fixed"] = Variable(
    "Prescribed pressure density anomaly", ("xt", "yt", "zt"), "kg/m^3",
    time_dependent=False, write_to_restart=False)
''').body
    parameter.body.extend(additions)
    restored = copy.deepcopy(changed)
    restored_parameter = next(node for node in ast.walk(restored)
        if isinstance(node, ast.FunctionDef) and node.name == "set_parameter")
    assert ast.dump(ast.Module(body=restored_parameter.body[-2:], type_ignores=[])) == ast.dump(ast.Module(body=additions, type_ignores=[]))
    del restored_parameter.body[-2:]
    assert ast.dump(restored) == ast.dump(original)
    module = ast.fix_missing_locations(ast.Module(body=[changed], type_ignores=[]))
    path = Path(directory) / "external_density_setup.py"
    path.write_text(ast.unparse(module) + "\n")
    factory_namespace = dict(vars(passage_response), initial_tracers=namespace["smooth_initial_tracers"])
    exec(compile(module, str(path), "exec"), factory_namespace)
    audit = dict(prior_factory=ref(prior_source), variant=ref(path), initialization_source=ref(initialization_source),
        initialization_variant=ref(initialization_path), initialization_AST_unchanged=True,
        metadata_addition_only=True, restored_factory_AST_identical=True, external_field=FIELD)
    return factory_namespace["simulation"], audit


def pressure_variants(directory, specification):
    from passage_pressure_override import install
    from benchmarks.ad_demos.passage_pressure import face_average_pressure

    checked(specification["pressure_installer"])
    checked(specification["pressure_helper"])
    installed = install(directory)
    assert installed["installer"] == specification["pressure_installer"]
    assert installed["helper"] == specification["pressure_helper"]
    module = importlib.import_module("veros.core.external.solve_pressure")
    coupled_function = module.prepare_forcing
    tree = ast.parse(checked(installed["override"]).read_text())
    original = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "prepare_forcing")
    changed = copy.deepcopy(original)
    calls = [node for node in ast.walk(changed) if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name) and node.func.id == "face_average_pressure"]
    assert len(calls) == 1
    argument = copy.deepcopy(calls[0].args[0])
    assert ast.dump(argument) == ast.dump(ast.parse("vs.rho[..., vs.tau]", mode="eval").body)
    calls[0].args[0] = ast.parse("vs.passage_pressure_density_fixed", mode="eval").body
    restored = copy.deepcopy(changed)
    next(node for node in ast.walk(restored) if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name) and node.func.id == "face_average_pressure").args[0] = argument
    assert ast.dump(restored) == ast.dump(original)
    compiled = ast.fix_missing_locations(ast.Module(body=[changed], type_ignores=[]))
    path = Path(directory) / "prescribed_density_prepare_forcing.py"
    path.write_text(ast.unparse(compiled) + "\n")
    namespace = dict(vars(module), face_average_pressure=face_average_pressure)
    exec(compile(compiled, str(path), "exec"), namespace)
    audit = dict(coupled=installed, prescribed=ref(path), restored_pressure_AST_identical=True,
        changed_argument="vs.rho[...,vs.tau] -> vs.passage_pressure_density_fixed",
        same_helper_and_all_other_expressions=True, external_field=FIELD,
        no_pressure_observer_or_callback=True)
    return module, coupled_function, namespace["prepare_forcing"], audit
