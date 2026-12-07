"""Independent frozen-source checks for prescribed salinity restoring."""
import ast,hashlib,json,time,traceback
from decimal import Decimal as D,localcontext
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'annual-ice-prescribed-salt-preflight-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-ice-prescribed-salt-preflight-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble;P=(14,6);result=dict(status='running',cases=[],application=[],native_calls=0,AD_calls=0,GPU_calls=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item;return Path(item['path'])
def load(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def decimal(t,q,s,h,dt):
 with localcontext() as c:
  c.prec=80
  def exact(x):
   n,d=LD(x).as_integer_ratio();return D(n)/D(d)
  t,q,s,h,dt,freeze=map(exact,(t,q,s,h,dt,LD(-1.8)))
  if q>=0:return q,s,D(1)
  loss=min(-dt*q,max(t-freeze,D(0))*h);return -loss/dt,s,loss/(-dt*q)
try:
 prior=json.loads(checked(S['crossing_verification']).read_text());assert prior['status']=='verified';parent=json.loads(checked(prior['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text());original=json.loads(checked(primary['annual_parent']).read_text());settings=original['settings'];initial=load(primary['resume_checkpoint']);states=dict(baseline=load(prior['baseline_complete']),negative=load(prior['negative_complete']))
 nodes=[n for n in ast.parse(checked(S['policy']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='surface_flux'];assert len(nodes)==1;scope=dict(npx=np);exec(compile(ast.Module(body=nodes,type_ignores=[]),'frozen-policy','exec'),scope);surface_flux=scope['surface_flux']
 nodes=[n for n in ast.parse(checked(prior['producer']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='forcing'];assert len(nodes)==1;exec(compile(ast.Module(body=nodes,type_ignores=[]),'frozen-forcing','exec'))
 baseline=states['baseline'];f=forcing(baseline);t=baseline['temp'][P+(-1,int(baseline['tau']))];q=f['raw'][P];salt=f['rawsalt'][P];h=baseline['dzt'][-1];dt=LD(settings['dt_tracer']);freeze=LD(-1.8);request=-dt*q/h;points=[('actual_cold',t,q,salt),('actual_negative',states['negative']['temp'][P+(-1,int(states['negative']['tau']))],q,salt),('threshold',freeze,q,salt),('half_stock',freeze+request/2,q,salt),('full_stock',freeze+2*request,q,salt)]
 for name,temp in [('cold',freeze-LD('.01')),('threshold',freeze),('warm',freeze+LD('.01'))]:
  for sign in (-1,0,1):points.append((name+str(sign),temp,abs(q)*sign,salt))
 for name,temp,heat,ss in points:
  values=surface_flux(temp,heat,ss,h,dt);oracle=decimal(temp,heat,ss,h,dt)
  for x,y in zip(values,oracle):assert abs(x-LD(str(y)))<=256*np.finfo(LD).eps*(abs(x)+abs(LD(str(y)))+LD('1e-30'))
  assert values[1]==ss and 0<=values[2]<=1;assert dt*values[0]/h>=-max(temp-freeze,0)-500*np.finfo(LD).eps*(abs(temp)+abs(freeze)+1)
  result['cases'].append(dict(label=name,temperature=str(temp),raw_heat=str(heat),heat=str(values[0]),salt=str(values[1]),fraction=str(values[2])))
 probes=[]
 for scale in S['relative_heat_probe_scales']:
  eps=abs(q)*LD(scale);values=[surface_flux(t,sign*eps,salt,h,dt) for sign in (-1,0,1)];assert all(v[1]==salt for v in values);assert values[0][0]==0 and values[1][0]==0 and values[2][0]==eps;probes.append(dict(relative_heat_probe=scale,salt_jump=str(values[2][1]-values[0][1]),heat_difference=str(values[2][0]-values[0][0])))
 arrays={}
 for label,a in states.items():
  for name in ('research_heat_mean','research_heat_seasonal','research_salt_mean','research_salt_seasonal'):assert np.all(a[name]==0)
  old=forcing(a);temp=a['temp'][...,-1,int(a['tau'])];heat,sa,frac=surface_flux(temp,old['raw'],old['rawsalt'],h,dt);wet=a['maskT'][...,-1].copy();wet[:2]=wet[-2:]=False;wet[:,:2]=wet[:,-2:]=False;area=a['area_t'];volume=np.sum(area[2:-2,2:-2,None]*a['dzt']*a['maskT'][2:-2,2:-2],dtype=LD)
  heatpower=LD(settings['rho_0'])*LD(3991.86795711963)*np.sum((heat-old['heat'])[wet]*area[wet],dtype=LD);salt_volume=dt*np.sum((sa-old['salt'])[wet]*area[wet],dtype=LD)
  arrays.update({label+'_raw_heat':old['raw'],label+'_raw_salt':old['rawsalt'],label+'_heat':heat,label+'_salt':sa,label+'_fraction':frac})
  result['application'].append(dict(label=label,changed_salt_cells=int(np.count_nonzero(wet&(sa!=old['salt']))),additional_salt_inventory_input=str(salt_volume),equivalent_global_mean_salinity_change=str(salt_volume/volume),additional_heat_input_W=str(heatpower),local_heat=str(heat[P]),local_salt=str(sa[P])))
 path=B/'annual-ice-prescribed-salt-preflight-v1-arrays.npz';assert not path.exists();np.savez_compressed(path,**arrays)
 result.update(status='verified_frozen_source',producer=ref(__file__),specification=ref(SP),policy=S['policy'],crossing_verification=S['crossing_verification'],arrays=ref(path),joint_probes=probes,joint_source_continuity_passes=True,scope='Separate prescribedsalinity boundary formulation. Heat is bounded by available sensibleheat; salt is the unmasked imposedclimatological source. JointC0continuity follows from heatbounded by rawheat and minstock/request, and salt independence from thermalgate. Capacity/zeroheat derivative kinks remain. No latentice/freshwater model, annualresponse, coupledproduct or originalgate clearance.',decision='Frozen continuity and sourcebudgets pass. Actual backend-native coupled JVP/VJP and independently computed ordinaryreferences remain required before any horizon extension. Global salinity forcing changes are quantified, not adopted as physicaltruth.')
except Exception as e:result.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result.get(k) for k in ('status','seconds','error')}))
if result['status']!='verified_frozen_source':raise SystemExit(1)
