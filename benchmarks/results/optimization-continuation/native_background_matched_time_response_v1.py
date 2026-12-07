"""Single useful compensated point on the uniformly halved native schedule."""
from pathlib import Path
from decimal import Decimal as D,getcontext
import ast
import hashlib
import json
import time
import traceback
import numpy as np
from scipy.linalg import expm

B=Path(__file__).resolve().parent
SP=B/'native-background-matched-time-response-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-background-matched-time-response-v1.json';assert not OUT.exists()
START=time.perf_counter();getcontext().prec=90
ACTIVE=np.array([1.,1.,1.,0.]);FIELDS=['temp','salt','u','v','energy','Nsqr','bank']
result=dict(status='running',stage='source',checks=0,root_solves=0,primitive_calls=0,new_native_steps=0,AD_calls=0,steps=[])


def ref(p):
    p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def check(okay,name):
    result['checks']+=1;assert bool(okay),name


def save():
    result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n')


def run():
    checked(SPEC['producer'])
    proof=json.loads(checked(SPEC['coarse_verification']).read_text())
    check(proof['compensated_full_physical_response_admitted'],'coarse compensated mechanism independently admitted')
    source=checked(SPEC['response_helper']);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in {'Column','state','row_payload'}]
    check(len(nodes)==3,'exact frozen compensated primitives/root source')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
    raw=json.loads(checked(SPEC['native_report']).read_text());primary=json.loads(checked(raw['specification']).read_text())
    check(raw['status']=='measured' and raw['ordinary_steps']==74 and raw['AD_calls']==74 and len(raw['baseline']['states'])==74,'complete finer native stream')
    check(list(json.loads(checked(SPEC['native_guard']).read_text()))==['resource_budget'],'clean native stream guard')
    base=read(raw['baseline']['initial']);useful=read(raw['useful_initial']);states=[read(v) for v in raw['baseline']['states']]
    incoming={n:np.zeros(4) for n in FIELDS}
    incoming['bank']=np.array([float(D.from_float(float(p))-D.from_float(float(b))) for p,b in zip(useful['research_background_energy'][2,2],base['research_background_energy'][2,2],strict=True)])
    coarse=json.loads(checked(SPEC['coarse_response']).read_text())
    reference=next(t for t in coarse['trajectories'] if t['family']=='actual_input' and t['epsilon']==.001 and t['sign']==1)
    check(np.array_equal(incoming['bank'],np.asarray(reference['initial']['bank'])),'identical coarse/fine scientific funding increment')
    result['initial']={n:v.tolist() for n,v in incoming.items()}
    total=[];times=[]
    for i,b in enumerate(states):
        result['stage']='useful-response-step-'+str(i+1)
        a=base if i==0 else states[i-1];dt=raw['prefix_settings']['dt_mom'] if i<32 else raw['settings']['dt_mom']
        column=Column(a,b,raw['settings'],dt)
        zero={n:np.zeros(4) for n in FIELDS};z,zd=column.response(zero,np.zeros(4),0.)
        check(all(np.all(v==0) for v in z.values()) and zd['physical_work_change_J']==0,'exact zero finer response')
        tangent=read(raw['product']['steps'][i]['tangent'])
        delta,diagnostic,dk,q,error,iteration=column.solve(incoming,tangent,.001)
        check(diagnostic['maximum_balance_specific']<1e-23,'finer finite physical balance')
        check(abs(diagnostic['transport_global_specific'])<1e-23,'finer conservative transport')
        check(abs(diagnostic['temperature_inventory_change'])<1e-20 and abs(diagnostic['salt_inventory_change'])<1e-20,'finer finite tracer inventories')
        check(np.all(delta['salt']==0),'finer exact constant-salt response')
        check(min(column.end['energy']+delta['energy'])>=0 and min(column.end['bank']+delta['bank'])>=0,'finer positive physical and background energy')
        check(abs(diagnostic.get('constraint_transfer_correction',0))<1e-25,'finer active constraint transfer')
        result['steps'].append(row_payload(delta,diagnostic,dk,q,error,iteration,i+1,column))
        total.append(diagnostic['physical_work_change_J']);times.append(dt);incoming=delta
    check(result['root_solves']==74 and sum(times)==309.375,'matched full response horizon')
    effect=float(np.sum(total,dtype=np.longdouble));prediction=reference['prediction_J'];shift=effect-reference['physical_work_change_J']
    numerical=abs(shift)/abs(prediction);prediction_error=abs(effect-prediction)/abs(prediction)
    result.update(status='measured',stage='complete',physical_work_change_J=effect,coarse_effect_J=reference['physical_work_change_J'],coarse_prediction_J=prediction,
        time_effect_shift_J=shift,time_error_fraction=numerical,time_gate_passed=numerical<=.01,
        finer_prediction_error_fraction=prediction_error,finer_prediction_gate_passed=prediction_error<=.1,
        decision='Independent native physical/90digit response verification required before time admission or rejection.',
        scope='Only original+0.001fund2useful point. Residual-preserving compensated physical map on uniformly halved32prefix/42coarse native schedule. No new radius, physics or fitting.')


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({n:result.get(n) for n in ('status','stage','primitive_calls','physical_work_change_J','time_effect_shift_J','time_error_fraction','time_gate_passed','seconds','error')}))
if result['status']!='measured':raise SystemExit(1)
