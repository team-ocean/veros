"""Install only the salinity member of the frozen centering preflight."""

import ast
import importlib
from pathlib import Path

from tracer_advection_centering_override_v1 import ref, transformed_function


def install(directory):
    module = importlib.import_module("veros.core.thermodynamics")
    unchanged = {name: getattr(module, name)
                 for name in ("advect_temperature", "advect_tracer", "advect_temp_salt_enthalpy")}
    path, original, candidate, audit = transformed_function("salt")
    assert Path(module.__file__).resolve() == path
    output = Path(directory) / "centered_advect_salt.py"
    assert not output.exists()
    tree = ast.fix_missing_locations(ast.Module(body=[candidate], type_ignores=[]))
    output.write_text(ast.unparse(tree) + "\n")
    namespace = dict(vars(module))
    exec(compile(tree, str(output), "exec"), namespace)
    module.advect_salinity = namespace[original.name]
    assert all(getattr(module, name) is value for name, value in unchanged.items())
    return dict(installer=ref(__file__), generator=ref(Path(__file__).with_name("tracer_advection_centering_override_v1.py")),
                candidate=dict(audit, variant=ref(output)), production_source_changed=False,
                temperature_and_direct_enthalpy_operators_identical=True,
                scope="Salinity-only member of the same preflighted translation identity, with35*A(ones) retained. No native compiled or annual acceptance is implied.")
