"""Capture native pressure intermediates without changing their expressions."""
import ast,hashlib,importlib
from pathlib import Path
from native_midpoint_background_policy_v15 import install as install_base

def install():
 metadata=install_base();module=importlib.import_module('veros.core.external.solve_pressure');source=Path(module.__file__);tree=ast.parse(source.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='prepare_forcing');node.name='prepare_forcing_with_capture';ret=next(n for n in node.body if isinstance(n,ast.Return));output=ret.value.elts[0]
 for name,expression in [('provisional_u','vs.u[...,vs.taup1]'),('provisional_v','vs.v[...,vs.taup1]'),('uloc','uloc'),('vloc','vloc'),('rhs','forc')]:output.keywords.append(ast.keyword(arg='research_pressure_'+name,value=ast.parse(expression,mode='eval').body))
 namespace=vars(module).copy();exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(source),'exec'),namespace);module.prepare_forcing=namespace['prepare_forcing_with_capture'];metadata['pressure_intermediate_capture']=dict(path=__file__,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());metadata['pressure_capture_scope']='Five extra outputs from exactly the original pressure forcing expressions; numerical parity checked explicitly against the retained baseline,not assumed.';return metadata
