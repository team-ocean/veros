"""Check a high-precision coupled column on seven saved native transitions."""
import ast,hashlib,json,time,traceback
from decimal import Decimal as D
from pathlib import Path
import numpy as np
from native_background_decimal_column_v1 import step
B=Path(__file__).resolve().parent;SP=B/'native-background-decimal-preflight-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'native-background-decimal-preflight-v1.json';assert not OUT.exists();START=time.perf_counter();result=dict(status='running',rows=[],native_steps=0,AD_calls=0,reduced_column_steps=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item;return Path(item['path'])
def load(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
nodes=[n for n in ast.parse(checked(S['decimal_helper']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('dec','multiply','exponential')];exec(compile(ast.Module(body=nodes,type_ignores=[]),'frozen-decimal','exec'))
def incoming(a):
 t=int(a['tau']);x={n:list(map(dec,a[n][2,2,:,t])) for n in ('temp','salt','u','v','tke','Nsqr')};x['background']=list(map(dec,a['research_background_energy'][2,2]));return x
try:
 checked(S['column_helper']);proof=json.loads(checked(S['hour_verification']).read_text());assert proof['status']=='verified';raw=json.loads(checked(proof['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());physics=json.loads(checked(primary['physics_verification']).read_text());physics=json.loads(checked(physics['parent']).read_text());base=[json.loads(x) for x in checked(physics['levels'][0]['journal']).read_text().splitlines()]
 cases=[('baseline-'+str(i),base[i-1]) for i in (1,93,256)]
 for sample in raw['FD']:
  if sample['control']==3:
   for response in sample['responses']:cases.append((str(sample['epsilon'])+'-'+str(response['sign']),json.loads(checked(response['journal']).read_text().splitlines()[0])))
 settings={n:dec(raw['settings'][v]) for n,v in [('dt','dt_mom'),('c_k','c_k'),('c_eps','c_eps'),('alpha','alpha_tke'),('grav','grav')]};settings.update(betaT=dec(1.67e-4),betaS=dec(.78e-3),surface_flux=dec(.0001))
 for label,row in cases:
  a,b=load(row['input']),load(row['endpoint']);t0,t1=int(a['tau']),int(b['tau']);assert len(a)==len(b)==150
  for name in ('temp','salt','u','v','tke','Nsqr'):
   for item,t in ((a,t0),(b,t1)):assert np.all(item[name][2:4,2:4,:,t]==item[name][2,2,:,t]),'homogeneous native column'
  geom=(list(map(dec,a['dzt'])),list(map(dec,a['dzw'])));state=incoming(a);outputs=[];times=[]
  assert np.all(a['forc_temp_surface'][2:4,2:4]==.0001)
  for digits in (50,70):
   start=time.perf_counter();outputs.append(step(state,geom,settings,exponential,digits));times.append(time.perf_counter()-start);result['reduced_column_steps']+=1
  checks={}
  for name,native in [('temp','temp'),('salt','salt'),('u','u'),('v','v'),('tke','tke'),('Nsqr','Nsqr'),('background','research_background_energy'),('kappa','kappaM'),('total','kappaH'),('extra','research_background_kappa'),('production','K_diss_v')]:
   precision=max(abs(x-y) for x,y in zip(outputs[0][name],outputs[1][name]));assert precision<D('1e-38'),('precision convergence',name,precision)
   expected=b[native][2,2,:,t1] if native in ('temp','salt','u','v','tke','Nsqr') else b[native][2,2]
   actual=np.array(outputs[-1][name],dtype=float);assert np.allclose(actual,expected,rtol=1e-11,atol=1e-16),(label,name,actual,expected)
   checks[name]=float(np.max(abs(actual-expected)))
  assert np.allclose(np.array([x*y for x,y in zip(outputs[-1]['gamma'],outputs[-1]['mean'])],dtype=float),b['tke_diss'][2,2],rtol=1e-11,atol=1e-16)
  result['rows'].append(dict(label=label,seconds=times,maximum_absolute_errors=checks,root_residual=str(outputs[-1]['root_residual']),input=row['input'],endpoint=row['endpoint']))
 result.update(status='verified',producer=ref(__file__),specification=ref(SP),hour_verification=S['hour_verification'],settings={n:str(v) for n,v in settings.items()},scope='Independent homogeneous reduced V6 linearEOS column, same CN tracer/momentum equations, midpoint squared-gradient source, allfour physical moment root32iterations, finitebackground48bisections, transport, exact forced moments. 50/70digits against seven saved150field native transitions; no fullnative replay or gate promotion.')
except Exception as e:result.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result.get(k) for k in ('status','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
