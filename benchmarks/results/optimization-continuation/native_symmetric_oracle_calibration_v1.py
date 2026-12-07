import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
from pathlib import Path
import ast,json,hashlib,time
import numpy as np
from symmetric_saved_reference_v1 import half,from_snapshot
B=Path(__file__).resolve().parent;SP=B/'native-symmetric-oracle-calibration-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-symmetric-oracle-calibration-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter()
def ref(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):p=Path(v['path']);assert ref(p)==v;return p
def load(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
checked(SPEC['producer'])
for v in SPEC['sources']:checked(v)
p=checked(SPEC['cn_helper']);node=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='cn');exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),globals())
native=json.loads(checked(SPEC['native']).read_text());frozen=json.loads(checked(SPEC['frozen']).read_text());assert frozen['status']=='verified' and frozen['symmetric_frozen_component_screen_passed'];errors=[]
for case,recorded in zip(native['cases'],frozen['cases']):
 raw=json.loads(checked(case['coarse'][0]['native']).read_text());a=load(raw['initial']);b=load(raw['endpoint']);stored=load(recorded['fields']);s=raw['settings'];r=(slice(2,-2),slice(2,-2));tau=int(a['tau']);k=b['kappaM'][r].reshape(-1,4);total=k+np.r_[np.full(3,2e-5),0.]
 def step(temp,salt,dt):
  settings=dict(s,dt_mom=dt,dt_tracer=dt);pre,_=half(a,settings,temp,salt);mix={}
  mix['temp']=pre['temp'].copy();mix['salt']=pre['salt'].copy();mix['temp'][r]=cn(pre['temp'][r].reshape(-1,4),total,a['dzt'],a['dzw'],dt,a['forc_temp_surface'][r].ravel()).reshape(64,2,4);offset=pre['salt'][r].reshape(-1,4)[:,:1];mix['salt'][r]=(cn(pre['salt'][r].reshape(-1,4)-offset,total,a['dzt'],a['dzw'],dt,a['forc_salt_surface'][r].ravel())+offset).reshape(64,2,4)
  for n in mix:mix[n][:2]=mix[n][-4:-2];mix[n][-2:]=mix[n][2:4]
  final,_=half(a,settings,mix['temp'],mix['salt']);return final
 initial={n:a[n][...,tau] for n in ('temp','salt')};coarse=step(initial['temp'],initial['salt'],s['dt_mom']);first=step(initial['temp'],initial['salt'],s['dt_mom']/2);second=step(first['temp'],first['salt'],s['dt_mom']/2)
 for label,point in [('coarse',coarse),('first',first),('second',second)]:
  for name in ('temp','salt'):
   actual=point[name][r].reshape(-1,4);expected=stored[label+'_'+name];assert np.allclose(actual,expected,rtol=1e-12,atol=1e-11);errors.append(float(np.max(abs(actual-expected))))
report=dict(status='verified',maximum_tracer_error=max(errors),native_evaluations=0,AD_calls=0,reference_ODE_integrations=0,seconds=time.perf_counter()-START,producer=ref(Path(__file__)),specification=ref(SP),scope='Changed full-state independent symmetric tracer oracle reproduces all six previously accepted frozen tracer maps. Energy/whole-native claims require the separate one-interval audit.');(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
