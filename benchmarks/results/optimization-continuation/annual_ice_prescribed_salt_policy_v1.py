"""Research cooling cap with independently prescribed salinity restoring."""
import ast
import copy
import hashlib
import importlib
from pathlib import Path
from veros.core.operators import numpy as npx


def surface_flux(temperature, raw_heat, raw_salt, thickness, dt):
    """Cap cooling by sensible heat and preserve the imposed salt source."""
    cooling = raw_heat < 0
    capacity = npx.maximum(temperature - (-1.8), 0) * thickness / dt
    denominator = npx.where(cooling, -raw_heat, 1)
    fraction = npx.where(cooling, npx.clip(capacity / denominator, 0, 1), 1)
    return fraction * raw_heat, raw_salt, fraction


def install(directory):
    module = importlib.import_module('veros.setups.global_4deg.global_4deg')
    original_path = Path(__file__).resolve().parents[3] / 'veros/setups/global_4deg/global_4deg.py'
    original = next(n for n in ast.parse(original_path.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'set_forcing_kernel')
    node = copy.deepcopy(original)
    index = next(i for i, n in enumerate(node.body) if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'mask' for t in n.targets))
    previous = copy.deepcopy(node.body[index:index + 3])
    assert len(previous) == 3 and [n.targets[0].attr for n in previous[1:]] == ['forc_temp_surface', 'forc_salt_surface']
    replacement = ast.parse('vs.forc_temp_surface, vs.forc_salt_surface, fraction = surface_flux(vs.temp[:, :, -1, vs.tau], vs.forc_temp_surface, vs.forc_salt_surface, vs.dzt[-1], settings.dt_tracer)').body
    node.body[index:index + 3] = replacement
    restored = copy.deepcopy(node)
    restored.body[index:index + len(replacement)] = previous
    assert ast.dump(restored, include_attributes=False) == ast.dump(original, include_attributes=False)
    definition = next(n for n in ast.parse(Path(__file__).read_text()).body
                      if isinstance(n, ast.FunctionDef) and n.name == 'surface_flux')
    variant = ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(definition), node], type_ignores=[]))
    path = Path(directory) / 'prescribed_salt_forcing_kernel.py'
    assert not path.exists()
    path.write_text(ast.unparse(variant) + '\n')
    namespace = dict(module.__dict__)
    exec(compile(variant, str(path), 'exec'), namespace)
    module.set_forcing_kernel = namespace['set_forcing_kernel']
    def ref(p):
        return dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    return dict(helper=ref(Path(__file__)), source=ref(path), original_source=ref(original_path),
                changed='Only ice-source assignments; prescribed salt restoring is independent of thermal cooling gate.',
                scope='Process-local research policy. No latent-heat/ice/freshwater reservoir. Heat capacity kinks remain; zero research heat/salt control fields required in this pilot.')
