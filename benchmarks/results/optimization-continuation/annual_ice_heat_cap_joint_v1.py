"""Independent joint heat/salt continuity check at the cold zero-heat corner."""
import ast,copy,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'annual-ice-heat-cap-joint-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-ice-heat-cap-joint-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble;result=dict(status='running',rows=[],native_calls=0,AD_calls=0,GPU_calls=0,source_calls=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item;return Path(item['path'])
def load(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
try:
 coupled=json.loads(checked(S['coupled_verification']).read_text());assert coupled['status']=='verified' and coupled['coupled_pilot_passes'];prior=json.loads(checked(S['crossing_verification']).read_text());assert prior['status']=='verified';proof=json.loads(checked(S['source_verification']).read_text());assert proof['status']=='verified_frozen_source';candidate=checked(S['source_candidate']);nodes=[copy.deepcopy(n) for n in ast.parse(candidate.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='capped_flux'];assert len(nodes)==1;exec(compile(ast.Module(body=nodes,type_ignores=[]),str(candidate),'exec'))
 baseline=load(prior['baseline_complete']);t=baseline['temp'][14,6,-1,int(baseline['tau'])];h=baseline['dzt'][-1];dt=LD(86400);assert t<LD(-1.8)
 inputs=load(proof['arrays']);rawsalt=inputs['baseline_raw_salt'][14,6];reference_heat=abs(inputs['baseline_raw_heat'][14,6]);assert rawsalt!=0 and reference_heat>0
 for scale in S['relative_heat_probe_scales']:
  epsilon=reference_heat*LD(scale);points=[]
  for sign in (-1,0,1):
   q=epsilon*sign;heat,salt,fraction=capped_flux(t,q,rawsalt,h,dt);result['source_calls']+=1
   # At fixed T below freezing the available sensible heat is exactly zero.
   expected_fraction=LD(0) if q<0 else LD(1);expected_heat=LD(0) if q<0 else q;expected_salt=expected_fraction*rawsalt
   assert heat==expected_heat and salt==expected_salt and fraction==expected_fraction,'independent zero-stock piecewise oracle'
   points.append(dict(sign=sign,raw_heat=str(q),heat=str(heat),salt=str(salt),fraction=str(fraction)))
  jump=LD(points[2]['salt'])-LD(points[0]['salt']);assert jump==rawsalt
  result['rows'].append(dict(relative_heat_probe=scale,epsilon=str(epsilon),points=points,salt_jump=str(jump),salt_jump_over_raw_salt=float(jump/rawsalt)))
 assert result['source_calls']==6
 result.update(status='verified',producer=ref(__file__),specification=ref(SP),coupled_verification=S['coupled_verification'],source_candidate=S['source_candidate'],temperature=str(t),raw_salt_flux=str(rawsalt),joint_source_continuity_passes=False,salt_source_discontinuous_at_cold_zero_heat=True,scope='Frozen scalar source counterexample at actual cold incoming temperature and nonzero restoring saltflux. Heat probes are not new wind radii or ocean simulations. Verifies a mathematical source limit, not occurrence of this corner along the selected annual path.',decision='At cold T, anynegative rawheat suppresses salt while zero/positive rawheat restores the full nonzero saltflux. The finite saltjump persists as heatprobe shrinks. The heatcap is continuous in T for fixednegative heat but not jointly continuous in heat/salt at this corner; no general smoothsource derivative/adoption claim. Coupledlocal pilot remains valid. Do not scale this unchanged candidate to annual inference before deciding a physically explicit common heat/salt/ice exposure rule or proving exclusion of the corner in the claimed regime.')
except Exception as e:result.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result.get(k) for k in ('status','joint_source_continuity_passes','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
