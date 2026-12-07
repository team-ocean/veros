"""Verify the extracted pressure contribution in the frozen native ocean fixture."""
import ast,hashlib,importlib.util,sys
from pathlib import Path
from native_midpoint_background_policy_v18 import install as install_base
T=Path('/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/worktrees/pressure-transport-rounding')
def install():
 metadata=install_base()
 def load(name,path):
  spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module
 load('veros.core.external.transport',T/'veros/core/external/transport.py');module=load('validated_pressure_contribution',T/'veros/core/external/solve_pressure.py');source=T/'veros/core/external/solve_pressure.py';node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='prepare_forcing');node.name='prepare_forcing_with_capture';ret=next(n for n in node.body if isinstance(n,ast.Return));output=ret.value.elts[0]
 for name,expression in [('provisional_u','vs.u[...,vs.taup1]'),('provisional_v','vs.v[...,vs.taup1]'),('uloc','uloc'),('vloc','vloc'),('rhs','forc')]:output.keywords.append(ast.keyword(arg='research_pressure_'+name,value=ast.parse(expression,mode='eval').body))
 namespace=vars(module).copy();exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(source),'exec'),namespace);module.prepare_forcing=namespace['prepare_forcing_with_capture']
 from veros.core import external
 external.solve_pressure=module.solve_pressure;metadata['extracted_pressure_sources']=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (source,T/'veros/core/external/transport.py')];metadata['extracted_pressure_scope']='Exactisolatedcontribution implementation,with5pressurecaptureoutputsfromoriginalexpressions. Alloriginalnativephysicalcriteriarequired; nosupported full-stateAD claim.';metadata['scope']='Symmetric tracer/CN/capped finite-bank research map with existing8epsilonreserve on every active background fraction; validation only in recorded scopes.';metadata['source_convention']='Stored midpoint CN friction source credited once. Actual pre/post-CN mixing stratification controls root, physical work, moments and background debit. Both tracer transport PEchanges are separate. Active fractions retain8epsilonroundoff reserve before consumption, with all original physical tolerances and nonnegative-store checks unchanged.';metadata['replaced']=['thermodynamics.advect_temp_salt_enthalpy',*metadata['replaced']];metadata['background_active_roundoff_eps']=8;return metadata
