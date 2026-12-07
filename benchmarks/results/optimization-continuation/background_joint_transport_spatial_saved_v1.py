"""Independent saved-coefficient verification of the two-to-four-cell spatial screen."""
from pathlib import Path
import ast,hashlib,json,time,traceback
import numpy as np
from background_joint_transport_spatial_oracle_v1 import verify_at_coefficient,reconstruct
B=Path(__file__).resolve().parent;SP=B/'background-joint-transport-spatial-saved-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'background-joint-transport-spatial-saved-v1.json';assert not OUT.exists();START=time.perf_counter();result=dict(status='running',checks=0,native_steps=0,AD_calls=0,roots_solved=0,cases=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(okay,name):result['checks']+=1;assert bool(okay),name
try:
 checked(SPEC['producer']);checked(SPEC['oracle']);raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer']);native=json.loads(checked(primary['parent']).read_text());settings=native['settings'];first=read(native['cases'][0]['initial']);base=read(primary['unperturbed_initial']);crit=primary['physical_criteria']
 check(raw['status']=='verified' and raw['local_roots']==4 and len(raw['solutions'])==4,'four completed reference roots')
 check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean reference guard')
 source=checked(primary['cn_helper']);node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='cn');exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),globals())
 for entry in raw['solutions']:
  row=verify_at_coefficient(first,base,entry,settings,crit,cn);result['cases'].append(row);result['checks']+=row['checks']
 effects={nx:next(v for v in result['cases'] if v['nx']==nx and v['control']==1.001)['work_J']-next(v for v in result['cases'] if v['nx']==nx and v['control']==1.)['work_J'] for nx in (2,4)}
 check(all(abs(effects[nx]-raw['first_interval_responses_J'][str(nx)])<=.02 for nx in effects),'independent response agreement below .02J')
 shift=effects[4]-effects[2];fraction=abs(shift)/primary['frozen_coarse_prediction_J'];check((fraction<=primary['maximum_spatial_response_fraction'])==raw['spatial_screen_passed'],'independent spatial decision agrees')
 result.update(status='verified',spatial_screen_passed=bool(raw['spatial_screen_passed']),first_interval_responses_J=effects,response_shift_J=shift,spatial_shift_fraction_of_frozen_prediction=fraction,scope='Independent32nodeGaussquadrature of smooth initial energy, direct donor-selecting faceflux matrix and DOP853coupled root/physical verification at all4saved coefficients. Reuses archived denseCNoracle; no reference root or native rerun.')
except Exception:result.update(status='failed',error=traceback.format_exc())
finally:
 result.update(producer=ref(__file__),specification=ref(SP),seconds=time.perf_counter()-START);OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','checks','spatial_screen_passed','first_interval_responses_J','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
