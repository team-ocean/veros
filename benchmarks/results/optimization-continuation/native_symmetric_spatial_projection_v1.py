import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
from pathlib import Path
import ast,hashlib,json,time,numpy as np
from decimal import Decimal,localcontext
from accurate_spatial_projection_v1 import project
B=Path(__file__).resolve().parent;SP=B/'native-symmetric-spatial-projection-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-symmetric-spatial-projection-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter()
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
checked(SPEC['producer']);checked(SPEC['projection']);parent=json.loads(checked(SPEC['parent_specification']).read_text());raw=json.loads(checked(parent['native_baseline']).read_text());s=raw['settings'];primary=json.loads(checked(raw['specification']).read_text());source=json.loads(checked(primary['source_specification']).read_text());origin=json.loads(checked(source['native_configuration']).read_text());a=read(origin['cases'][0]['initial']);base=read(source['unperturbed_initial']);p=checked(parent['fixture_helper']);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('fixture','stratification')];exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals());cases=[]
for nx in (32,64):
 for control in (1.,1.001):
  data=fixture(a,base,nx,control,s);fixed=project(data);tops=[]
  with localcontext() as context:
   context.prec=80
   for i in range(nx):
    total=Decimal(0)
    for level in range(4):total-=Decimal.from_float(float(data['h'][level]))*(Decimal.from_float(float(data['u'][i,level]))-Decimal.from_float(float(data['u'][(i-1)%nx,level])))/Decimal.from_float(float(data['dx']))
    tops.append(np.longdouble(str(total)))
  expected=np.array(tops,dtype=np.longdouble);error=float(np.max(abs(fixed['ww'][:,-1]-expected)));limit=float(500*np.finfo(float).eps*np.max(abs(fixed['ww'])));assert error<=1e-22 and np.max(abs(fixed['ww'][:,-1]))<=limit;assert all(np.array_equal(data[n],fixed[n]) for n in data if n not in ('uw','ww','up','center'));assert np.allclose(data['up'],fixed['up'],rtol=1e-12,atol=1e-18);p=OUT/('case-'+str(nx)+'-'+str(control)+'.npz');np.savez_compressed(p,original_uw=data['uw'],original_ww=data['ww'],corrected_uw=fixed['uw'],corrected_ww=fixed['ww'],decimal_top=expected,original_operator=data['up'],corrected_operator=fixed['up']);cases.append(dict(nx=nx,control=control,original_top_m_s=float(np.max(abs(data['ww'][:,-1]))),corrected_top_m_s=float(np.max(abs(fixed['ww'][:,-1]))),original_500epsilon_bound_m_s=limit,maximum_decimal_error_m_s=error,maximum_operator_change_s_inv=float(np.max(abs(data['up']-fixed['up']))),fields=ref(p)))
report=dict(status='verified',cases=cases,native_evaluations=0,AD_calls=0,reference_ODE_integrations=0,seconds=time.perf_counter()-START,producer=ref(Path(__file__)),specification=ref(SP),scope='Reference arithmetic correction only.80digit independent depth-integral identity verifies original flat-bottom Wprojection. All input fields and original500epsilon closure bound unchanged; rounded conservative face matrices retain original native-operator tolerances. No new ocean/root/ODE calculation.');(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
