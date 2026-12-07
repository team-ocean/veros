"""Independent full-native products, control, observer and concurrent energy checks."""
import ast
import textwrap
import hashlib
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
from scipy.optimize import brentq
from native_wbank_spectral_audit_v1 import spectral_reference

B=Path(__file__).resolve().parent
SP=B/'native-background-streamed-preflight-saved-v2-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-streamed-preflight-saved-v2.json'
assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,physical_pairs=0,FD=[],new_native_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def check(condition,name):
    result['checks']+=1;assert bool(condition),name


def functions(item,names,scope):
    p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


def features(a,b,normalization,settings):
    t0,t1=int(a['tau']),int(b['tau']);r=(slice(2,4),slice(2,4));sl=(*r,slice(None),t1)
    energy,coefficient=normalization['energy'].astype(LD),normalization['coefficient'].astype(LD)
    bank_ref=LD(normalization['background']);boundary=normalization['boundary'].astype(LD)
    nmid=.5*(a['Nsqr'][2:4,2:4,:,t0].astype(LD)+b['Nsqr'][2:4,2:4,:,t1].astype(LD));gamma=LD(settings['c_eps'])*np.sqrt(nmid/2)
    mean=b['tke_diss'][r].astype(LD)/gamma;k=b['kappaM'][r].astype(LD)
    h=b['dzt'].astype(LD);width=b['dzw'].astype(LD).copy();width[-1]/=2;imported=np.zeros_like(mean)
    for i in range(3):
        flux=LD(settings['alpha_tke'])*.5*(k[...,i]+k[...,i+1])*(mean[...,i+1]-mean[...,i])/h[i+1]
        imported[...,i]+=flux/width[i];imported[...,i+1]-=flux/width[i+1]
    dt=LD(settings['dt_tracer'])
    return np.concatenate((b['temp'][sl].astype(LD).ravel(),(b['salt'][sl].astype(LD)-35).ravel(),(b['tke'][sl].astype(LD)/LD('1e-6')).ravel(),
        (b['kappaH'][r][...,:-1].astype(LD)/coefficient[...,:-1]).ravel(),b['u'][sl].astype(LD).ravel(),b['v'][sl].astype(LD).ravel(),
        (dt*b['K_diss_v'][r].astype(LD)/energy).ravel(),(dt*b['P_diss_v'][r].astype(LD)/energy).ravel(),(dt*b['tke_diss'][r].astype(LD)/energy).ravel(),(dt*imported/energy).ravel(),
        (b['research_background_energy'][r].astype(LD)/bank_ref).ravel(),(b['research_background_kappa'][r][...,:-1].astype(LD)/LD('2e-5')).ravel(),
        (dt*b['research_background_work'][r].astype(LD)/bank_ref).ravel(),b['research_background_factor'][r].astype(LD).ravel(),(b['research_boundary_pe_flux'][r].astype(LD)/boundary).ravel()))


def run():
    checked(SPEC['producer']);raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer'])
    check(raw['status']=='measured' and raw['stage']=='complete' and raw['native_evaluations']==24 and raw['ordinary_steps']==12 and raw['AD_calls']==12 and raw['control_AD_calls']==6 and raw['observer_AD_calls']==6,'complete six-direction two-step composition')
    check(all(x['passed'] for x in raw['checks']),'all producer checks pass');check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean resource guard')
    for n in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    normal=read(raw['normalization']);crit=primary['mechanism_criteria'];groups=[];maximum=0.;transpose_max=0.
    for definition,case in zip(primary['streamed_cases'],raw['streamed_cases'],strict=True):
        parent=json.loads(checked(definition['reference_report']).read_text());verified=json.loads(checked(definition['reference_verification']).read_text());check(verified['status']=='verified' and verified[definition['admission_key']],'verified local reference');row=parent['cases'][0];a=read(row['initial']);b=read(row['endpoint']);m=read(row['middle']);check(raw['settings']==parent['settings'],'same physical settings')
        expected_normal=read(parent['normalization']);check(normal.keys()==expected_normal.keys() and all(np.array_equal(normal[n],expected_normal[n]) for n in normal),'identical fixed normalization')
        observed=features(m,b,normal,raw['settings']);reverse=read(next(x['arrays'] for x in row['products'] if x['kind']=='VJP'));carry=read(next(x['carry_gradient'] for x in row['products'] if x['kind']=='VJP'))
        floating={n for n,v in a.items() if np.issubdtype(v.dtype,np.floating)}
        for product in case['products']:
            direction=np.asarray(product['direction']);index=int(np.flatnonzero(direction)[0]);check(np.array_equal(direction,np.eye(3)[index]),'three independent funding directions');initial=read(product['initial_tangent']);check(initial.keys()==floating,'complete floating input tangent')
            for n,v in initial.items():
                expected=np.zeros_like(a[n])
                if n=='research_background_energy':expected[...,index]=primary['background_reference']*a['maskW'][...,index]
                check(np.array_equal(v,expected),'independent linear funding tangent '+n)
            for step,item in enumerate(product['steps']):
                state=read(item['state']);expected=m if step==0 else b;check(state.keys()==expected.keys() and len(state)==150 and all(np.array_equal(state[n],expected[n]) for n in state),'exact independently verified full150field step')
                tangent=read(item['tangent']);check(tangent.keys()==floating and all(tangent[n].shape==state[n].shape and np.isfinite(tangent[n]).all() for n in tangent),'complete finite floating tangent at every step')
            x=read(product['features']);reference=read(next(v['arrays'] for v in row['products'] if v['kind']=='JVP' and v['direction']==product['direction']));check(x['primal'].shape==(208,) and np.allclose(x['primal'],observed,rtol=1e-12,atol=1e-11),'independent final208feature observer')
            passed=[]
            for name,lo,hi in primary['feature_groups']:
                error=float(np.max(abs(x['tangent'][lo:hi]-reference['tangent'][lo:hi])));maximum=max(maximum,error);okay=bool(np.allclose(x['tangent'][lo:hi],reference['tangent'][lo:hi],rtol=crit['product_rtol'],atol=crit['product_atol']));passed.append(okay)
            check(all(passed),'all15feature groups reproduce admitted two-step product')
            contracted=sum(np.sum(carry[n].astype(LD)*initial[n].astype(LD)) for n in floating);target=np.sum(reverse['seed'].astype(LD)*x['tangent'].astype(LD));error=float(abs(contracted-target));transpose_max=max(transpose_max,error);check(np.allclose(contracted,target,rtol=primary['criteria']['transpose_rtol'],atol=primary['criteria']['transpose_atol']),'independent retained full-carry transpose contraction')
            groups.append(dict(case=case['label'],direction=product['direction'],feature_groups_pass=passed,transpose_error=error))
    check(len(groups)==6,'six complete products checked');result.update(status='verified',stepwise_full_carry_propagation_admitted=True,feature_group_comparisons=90,products=groups,maximum_product_absolute_error=maximum,maximum_transpose_error=transpose_max,decision='Admit this stepwise tangent mechanism for a bounded22step initial-funding test. Longer-window physical/FD/allocation and full checkpoint gates remain required.')
try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,scope='Mechanism parity on both admitted local2step maps, including exact depletion; no22step sensitivity claim.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','stepwise_full_carry_propagation_admitted','maximum_product_absolute_error','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
