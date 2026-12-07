"""Install a source-audited, process-local experimental pressure candidate."""
import ast
import copy
import hashlib
import importlib
from pathlib import Path


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def install(directory):
    from benchmarks.ad_demos.passage_pressure import face_average_pressure
    module=importlib.import_module('veros.core.external.solve_pressure')
    original_path=Path(module.__file__)
    tree=ast.parse(original_path.read_text())
    original=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='prepare_forcing')
    candidate=copy.deepcopy(original)
    assert isinstance(candidate.body[3],ast.FunctionDef) and candidate.body[3].name=='compute_p_hydro'
    assert all(isinstance(candidate.body[i],ast.Assign) and ast.unparse(candidate.body[i].targets[0])=='vs.p_hydro' for i in (2,4))
    candidate.body[2:5]=ast.parse('''
assert settings.enable_partial_cells and not settings.enable_conserve_energy
assert settings.eq_of_state_type == 1 and not settings.enable_streamfunction
vs.p_hydro, pressure_jump_u, pressure_jump_v = face_average_pressure(
    vs.rho[..., vs.tau], vs.dzt * vs.hfacT, vs.dzt * vs.hfacU,
    vs.dzt * vs.hfacV, vs.zw, grav=settings.grav, rho0=settings.rho_0)
''').body
    targets={ast.dump(ast.parse(expr,mode='eval').body):replacement for expr,replacement in (
        ('vs.p_hydro[3:-1, 2:-2, :] - vs.p_hydro[2:-2, 2:-2, :]', 'pressure_jump_u[2:-2, 2:-2, :]'),
        ('vs.p_hydro[2:-2, 3:-1, :] - vs.p_hydro[2:-2, 2:-2, :]', 'pressure_jump_v[2:-2, 2:-2, :]'))}
    changed=[]
    class Replace(ast.NodeTransformer):
        def visit_BinOp(self,node):
            key=ast.dump(node)
            if key in targets:
                changed.append(key)
                return ast.copy_location(ast.parse(targets[key],mode='eval').body,node)
            return self.generic_visit(node)
    candidate=Replace().visit(candidate)
    assert len(changed)==2
    # The remaining forcing, Adams–Bashforth, surface solve and velocity update
    # statements must be structurally identical after restoring the two jumps.
    class Restore(ast.NodeTransformer):
        def visit_Subscript(self,node):
            for source,replacement in targets.items():
                if ast.dump(node)==ast.dump(ast.parse(replacement,mode='eval').body):
                    return copy.deepcopy(next(n for n in ast.walk(original) if ast.dump(n)==source))
            return self.generic_visit(node)
    restored=Restore().visit(copy.deepcopy(candidate))
    restored.body[2:5]=copy.deepcopy(original.body[2:5])
    assert ast.dump(restored)==ast.dump(original)
    path=Path(directory)/'experimental_prepare_forcing.py'
    source=ast.fix_missing_locations(ast.Module(body=[candidate],type_ignores=[]))
    path.write_text(ast.unparse(source)+'\n')
    namespace=dict(vars(module),face_average_pressure=face_average_pressure)
    exec(compile(source,str(path),'exec'),namespace)
    module.prepare_forcing=namespace['prepare_forcing']
    return dict(original=ref(original_path),override=ref(path),installer=ref(__file__),
                helper=ref('benchmarks/ad_demos/passage_pressure.py'),
                scope='Experimental linear-EOS, partial-cell, energy-disabled shared-face quadrature. Existing production sources and pressure/enthalpy path unchanged.',
                changed_expressions='Hydrostatic construction and the two pressure jumps only; complete remaining AST restored identically.')
