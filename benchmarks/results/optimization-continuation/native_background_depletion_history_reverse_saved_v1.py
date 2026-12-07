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
SP=B/'native-background-depletion-history-reverse-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-depletion-history-reverse-saved-v1.json'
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
    check(raw['status']=='measured' and raw['stage']=='complete' and raw['native_evaluations']==1 and raw['AD_calls']==1 and raw['control_VJP_calls']==1,'complete22step checkpoint measurement');check(all(x['passed'] for x in raw['checks']),'all producer prerequisites');check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean reverse resource guard')
    for n in ('policy','primitive','simulation_helper','carry_helper','checkpoint_source'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    forward=json.loads(checked(primary['forward_report']).read_text());verified=json.loads(checked(primary['forward_verification']).read_text());check(verified['status']=='verified' and verified['forward_original_funding_products_admitted'],'independently validated original-funding forward and cumulative products');check(forward['settings']==raw['settings'],'same physical settings')
    for n in ('runtime','versions','native_extensions','cpu_affinity'):check(forward['provenance'][n]==raw['provenance'][n],'compatible runtime '+n)
    a,b=read(raw['initial']),read(raw['endpoint']);aa,bb=read(forward['baseline']['initial']),read(forward['baseline']['states'][-1]);check(a.keys()==aa.keys() and b.keys()==bb.keys() and len(a)==150 and all(np.array_equal(a[n],aa[n]) and np.array_equal(b[n],bb[n]) for n in a),'exact complete initial and final checkpoint state replay')
    carry=read(raw['carry_gradient']);floating={n for n,v in a.items() if np.issubdtype(v.dtype,np.floating)};check(carry.keys()==floating and all(np.isfinite(v).all() and v.shape==a[n].shape for n,v in carry.items()),'all complete floating carry cotangents finite')
    product=read(raw['products']);seed=np.cos(np.arange(208)+.5);seed/=np.linalg.norm(seed);check(np.array_equal(product['seed'],seed),'fixed full208feature seed');normal=read(forward['normalization']);middle=read(forward['baseline']['states'][-2]);observed=features(middle,b,normal,raw['settings']);check(np.allclose(product['terminal_value'],np.vdot(seed,observed),rtol=1e-12,atol=1e-11),'independent checkpoint terminal observer')
    jac=np.stack([read(p['steps'][-1]['features'])['tangent'].astype(LD) for p in forward['streamed_products']]);target=jac@seed.astype(LD);bank_ref=LD(primary['background_reference']);composed=np.asarray([bank_ref*np.sum(carry['research_background_energy'][...,j].astype(LD)*a['maskW'][...,j]) for j in range(3)],dtype=LD);crit=primary['criteria'];check(np.allclose(composed,product['gradient'],rtol=crit['transpose_rtol'],atol=crit['transpose_atol']),'independent analytic initial funding pullback');check(np.allclose(composed,target,rtol=crit['transpose_rtol'],atol=crit['transpose_atol']),'full22step complete checkpoint transpose of independently admitted funding products')
    check(all(raw['statistics'][n]==v for n,v in primary['reverse']['required_statistics'].items()) and raw['statistics']['reverse_compiler_options']==primary['reverse']['compiler_options'],'frozen22step schedule and compiler policy');check(raw['statistics']['peak_ram_checkpoints']==4 and raw['statistics']['disk_saves']==0,'fourRAM checkpoint budget')
    result.update(status='verified',full_history_funding_products_admitted=True,forward_verification=primary['forward_verification'],maximum_transpose_error=float(np.max(abs(composed-target))),maximum_control_pullback_error=float(np.max(abs(composed-product['gradient']))),gradient=composed.astype(float).tolist(),checkpoint_statistics=raw['statistics'],physical_pairs_reused=286,final_feature_group_checks_reused=90,cumulative_allocation_checks_reused=48,decision='Admit tested22step309.375s initial-funding forward products, complete final208feature checkpoint contraction and forward cumulative energy allocations. Time accuracy, useful finite effect, cumulative-objective reverse, hour/nonlinear/global gates remain separate.')
try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,scope='Complete22step final208feature checkpoint contraction and all initial floating carry cotangents. Cumulative allocations independently forward-verified only; no cumulative-objective reverse claim.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','full_history_funding_products_admitted','maximum_transpose_error','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
