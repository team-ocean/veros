"""Frozen sensible-heat-cap candidate for the diagnosed surface switch."""
import ast,hashlib,json,time,traceback
from decimal import Decimal as D,localcontext
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'annual-ice-heat-cap-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-ice-heat-cap-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble;P=(14,6);result=dict(status='running',cases=[],native_calls=0,AD_calls=0,GPU_calls=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item;return Path(item['path'])
def load(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}

def capped_flux(temperature,raw_heat,raw_salt,thickness,dt):
    """Limit cooling to sensible heat above the original freezing threshold."""
    cold=raw_heat<0
    capacity=np.maximum(temperature-LD(-1.8),0)*thickness/dt
    denominator=np.where(cold,-raw_heat,LD(1))
    fraction=np.where(cold,np.clip(capacity/denominator,0,1),1)
    return fraction*raw_heat,fraction*raw_salt,fraction

def decimal_oracle(t,q,s,h,dt):
 with localcontext() as context:
  context.prec=80
  def exact(x):
   n,d=LD(x).as_integer_ratio();return D(n)/D(d)
  t,q,s,h,dt,freeze=map(exact,(t,q,s,h,dt,LD(-1.8)))
  if q>=0:return q,s,D(1)
  available=max(t-freeze,D(0))*h;request=-dt*q;loss=min(available,request);fraction=loss/request
  return -loss/dt,fraction*s,fraction

try:
 proof=json.loads(checked(S['crossing_verification']).read_text());assert proof['status']=='verified';parent=json.loads(checked(proof['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text());original=json.loads(checked(primary['annual_parent']).read_text());settings=original['settings'];initial=load(primary['resume_checkpoint']);baseline=load(proof['baseline_complete']);negative=load(proof['negative_complete'])
 source=checked(proof['producer']);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='forcing'];assert len(nodes)==1;exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'))
 for a in (baseline,negative):
  for n in ('research_heat_mean','research_heat_seasonal','research_salt_mean','research_salt_seasonal'):assert np.all(a[n]==0),'candidate restricted to fixedzero researchheat/salt controls'
 dt=LD(settings['dt_tracer']);h=baseline['dzt'][-1];threshold=LD(-1.8);b=forcing(baseline);n=forcing(negative);tb=baseline['temp'][P+(-1,int(baseline['tau']))];tn=negative['temp'][P+(-1,int(negative['tau']))];q=b['raw'][P];salt=b['rawsalt'][P];request=-dt*q/h
 cases=[('actual_baseline',tb,b['raw'][P],b['rawsalt'][P]),('actual_negative',tn,n['raw'][P],n['rawsalt'][P]),('threshold',threshold,q,salt),('cold',threshold-LD('.01'),q,salt),('half_stock',threshold+request/2,q,salt),('fully_funded',threshold+2*request,q,salt)]
 for label,t in [('cold',threshold-LD('.01')),('threshold',threshold),('warm',threshold+LD('.01'))]:cases.extend([(label+'_warming',t,-q,salt),(label+'_zero_heat',t,LD(0),salt)])
 for label,t,q0,s0 in cases:
  actual=capped_flux(t,q0,s0,h,dt);oracle=decimal_oracle(t,q0,s0,h,dt)
  for x,y in zip(actual,oracle):assert abs(x-LD(str(y)))<=256*np.finfo(LD).eps*(abs(x)+abs(LD(str(y)))+LD('1e-30')),'independent decimal source oracle'
  q1,s1,f=actual;assert 0<=f<=1 and abs(q1)<=abs(q0) and abs(s1)<=abs(s0)
  assert dt*q1/h>=-max(t-threshold,0)-500*np.finfo(LD).eps*(abs(t)+abs(threshold)+1),'cooling stock bound'
  if q0>=0:assert q1==q0 and s1==s0 and f==1
  if q0<0 and t<=threshold:assert q1==s1==f==0
  result['cases'].append(dict(label=label,temperature=str(t),raw_heat=str(q0),raw_salt=str(s0),heat=str(q1),salt=str(s1),fraction=str(f),surface_heat_increment=str(dt*q1/h)))
 continuity=[]
 for delta in map(LD,('1e-9','1e-12')):
  lo=capped_flux(threshold-delta,q,salt,h,dt);hi=capped_flux(threshold+delta,q,salt,h,dt);jump=hi[0]-lo[0];bound=h/dt*2*delta
  assert abs(jump)<=bound*(1+LD('1e-7')),'local temperature Lipschitz bound'
  continuity.append(dict(delta_K=str(delta),heat_difference=str(jump),heat_difference_bound=str(bound)))
 left=capped_flux(threshold-LD('1e-12'),q,salt,h,dt)[0];right=capped_flux(threshold+LD('1e-12'),q,salt,h,dt)[0];assert abs(right-left)<abs(q)*LD('1e-8')
 arrays={};summary=[];wet=baseline['maskT'][...,-1].copy();wet[:2]=wet[-2:]=False;wet[:,:2]=wet[:,-2:]=False
 for label,a,f in [('baseline',baseline,b),('negative',negative,n)]:
  temp=a['temp'][...,-1,int(a['tau'])];heat,sa,fraction=capped_flux(temp,f['raw'],f['rawsalt'],h,dt);arrays.update({label+'_temperature':temp,label+'_raw_heat':f['raw'],label+'_raw_salt':f['rawsalt'],label+'_heat':heat,label+'_salt':sa,label+'_fraction':fraction})
  changed=np.argwhere(wet&(heat!=f['heat']));power=LD(settings['rho_0'])*LD(3991.86795711963)*np.sum((heat-f['heat'])[wet]*a['area_t'][wet],dtype=LD)
  summary.append(dict(label=label,changed_owned_heat_cells=len(changed),changed_owned_indices=changed.tolist(),additional_ocean_heat_input_W=str(power),local_heat=str(heat[P]),local_salt=str(sa[P]),local_fraction=str(fraction[P]),local_surface_increment=str(dt*heat[P]/h)))
 path=B/'annual-ice-heat-cap-v1-arrays.npz';assert not path.exists();np.savez_compressed(path,**arrays)
 old=LD(proof['crossing']['isolated_surface_forcing_difference_K_per_day']);new=LD(summary[1]['local_surface_increment'])-LD(summary[0]['local_surface_increment'])
 result.update(status='verified_frozen_source',producer=ref(__file__),specification=ref(SP),crossing_verification=S['crossing_verification'],arrays=ref(path),continuity=continuity,application=summary,original_surface_impulse_difference=str(old),candidate_surface_impulse_difference=str(new),impulse_reduction_factor=float(abs(old/new)),scope='Separate frozen-source candidate, not original model repair/adoption. Samefreezingthreshold; cooling capped by surface sensibleheat above threshold for one86400sstep, rawsalt scaled by samefraction. Fixedzero researchheat/salt controls, partialcells off, strictlynegative heat around diagnosedevent. Continuous/Lipschitz in temperature there; kinks at exhausted/fullstock and salt behavior at zeroheat remain. No fullmap/annual derivative or branchgate clearance.',decision='Candidate removes the finite temperature-threshold cooling jump while retaining warm/fullstock and ice/cold limits and the isolated sensibleheat budget. It changes surfacephysics and globalheat input. Before any annual use, independently verify a separate coupled one-step frozen-state pilot, its heat/salt inventories and response bounds. Original annualTaylor/branch failures and allnative source/core remain unchanged.')
except Exception as e:result.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result.get(k) for k in ('status','seconds','error')}))
if result['status']!='verified_frozen_source':raise SystemExit(1)
