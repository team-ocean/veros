"""Check sampled EOS derivative error against independent 70-digit centered differences."""
import ast,hashlib,json,types
from pathlib import Path
from decimal import Decimal, getcontext
import numpy as np
root=Path(__file__).resolve().parent

def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
p=root/'annual-eos-derivative-precision-cpu/result.json';r=json.loads(p.read_text());checked(r['producer']);spec=json.loads(checked(r['specification']).read_text());neutral=json.loads(checked(r['neutral']).read_text());parent=json.loads(checked(r['parent']).read_text());source=checked(r['source']);getcontext().prec=70
tree=ast.parse(source.read_text());tree.body=[x for x in tree.body if not isinstance(x,(ast.Import,ast.ImportFrom))]
for node in tree.body:
 if isinstance(node,ast.FunctionDef):node.decorator_list=[]
ns=dict(npx=types.SimpleNamespace(asarray=lambda x:x),safe_sqrt=lambda x:x.sqrt(),runtime_settings=types.SimpleNamespace(pyom_compatibility_mode=False));exec(compile(ast.fix_missing_locations(tree),'<gsw-mpmath>','exec'),ns)
# Preserve scalar constant folds of the actual source polynomial before
# evaluating its variable-dependent arithmetic at70 decimal digits.
class FoldConstants(ast.NodeTransformer):
 def visit_BinOp(self,node):
  node=self.generic_visit(node)
  if all(isinstance(x,(ast.Expression,ast.BinOp,ast.UnaryOp,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.USub,ast.UAdd,ast.Constant,ast.Name,ast.Load)) for x in ast.walk(node)) and all(x.id in ns and isinstance(ns[x.id],(float,int)) for x in ast.walk(node) if isinstance(x,ast.Name)):
   value=eval(compile(ast.Expression(node),'<scalar-source-fold>','eval'),ns)
   if isinstance(value,(float,int)):return ast.copy_location(ast.Constant(value=value),node)
  return node
 def visit_UnaryOp(self,node):return self.visit_BinOp(node)
rho_node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='gsw_rho')
folded=FoldConstants().visit(rho_node)
for node in ast.walk(folded):
 if isinstance(node,ast.Constant) and isinstance(node.value,float):
  node.__class__=ast.Call;node.func=ast.Name(id='decimal_constant',ctx=ast.Load());node.args=[ast.Constant(value=node.value)];node.keywords=[];del node.value
ns['decimal_constant']=Decimal.from_float
exec(compile(ast.fix_missing_locations(ast.Module(body=[folded],type_ignores=[])),'<gsw-decimal-source-folds>','exec'),ns)
for name,value in list(ns.items()):
 if isinstance(value,float):ns[name]=Decimal.from_float(value)
with np.load(checked(parent['prepared_state'])) as a:pressure=np.abs(a['zt'])
rows=[];maximum_reference_error=0.
with np.load(checked(neutral['baseline_tracer_frames'])) as archive:
 for sample in r['samples']:
  step=sample['relative_step']-1;t=archive[f'temp-{step:03d}'];s=archive[f'salt-{step:03d}']
  with np.load(checked(sample['arrays'])) as a:
   wet=a['wet'];err_original=abs(a['original'].astype(np.longdouble)-a['reference']);err_stable=abs(a['stable'].astype(np.longdouble)-a['reference']);indices=[]
   for error in (err_original,err_stable):indices.append(np.unravel_index(np.argmax(np.where(wet,error,-1)),wet.shape))
   for index in indices:
    sal,tmp,press=Decimal.from_float(float(s[index])),Decimal.from_float(float(t[index])),Decimal.from_float(float(pressure[index[2]]));function=(lambda q:ns['gsw_rho'](sal,q,press)) if sample['derivative']=='T' else (lambda q:ns['gsw_rho'](q,tmp,press));point=tmp if sample['derivative']=='T' else sal;h=Decimal('1e-22');value=(function(point+h)-function(point-h))/(2*h);half=(function(point+h/2)-function(point-h/2))/h;assert abs(value-half)<Decimal('1e-35')
    error=float(abs(value-Decimal(str(a['reference'][index]))));maximum_reference_error=max(maximum_reference_error,error);assert error<2e-18
   assert float(err_original[wet].max())==sample['original_max_error'];assert float(err_stable[wet].max())==sample['stable_max_error'];assert sample['maximum_improvement']>=2
  rows.append({key:sample[key] for key in ('relative_step','derivative','original_max_error','stable_max_error','maximum_improvement')})
result=dict(status='passed',producer=ref(__file__),parent=ref(p),guard=ref(root/'annual-eos-derivative-precision-cpu-guard.json'),samples=rows,independent_decimal_digits=70,independent_reference_checks=2*len(rows),reference_scalar_coefficients="Same Python binary64 scalar folds as source producer, then70digit arithmetic and two centered-difference scales",maximum_extended_complex_step_reference_error=maximum_reference_error,new_ocean_steps=0,admission_decision='Both stable-anomaly derivatives improve every sampled maximum error by at least a factor11. A separately admitted process-local native test is justified. This does not prove that EOS arithmetic causes the annual floor or adopt changed production derivatives.')
(root/'annual-eos-derivative-precision-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2))
