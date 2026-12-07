"""Independent spatial control, physical pairs, observer and product audit."""
from pathlib import Path
import ast
import copy
import hashlib
import json
import time
import traceback
import numpy as np
from scipy.optimize import brentq
from native_wbank_spectral_audit_v1 import spectral_reference
B=Path(__file__).resolve().parent
SP=B/'native-background-spatial-products-saved-v1-specification.json';SPEC=json.loads(SP.read_text())
OUT=B/'native-background-spatial-products-saved-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,physical_pairs=0,new_native_steps=0,AD_calls=0)


def ref(p):
    p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])

def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}

def check(okay,name):
    result['checks']+=1;assert bool(okay),name


def observer_tangent(a,b,d,normal,settings):
    r=(slice(2,4),slice(2,4));t0,t1=int(a['tau']),int(b['tau']);dt=LD(settings['dt_mom'])
    mid=(a['Nsqr'][r][:,:,:,t0].astype(LD)+b['Nsqr'][r][:,:,:,t1].astype(LD))/2
    dm=(d['Nsqr'][r][:,:,:,t0].astype(LD)+d['Nsqr'][r][:,:,:,t1].astype(LD))/2
    gamma=LD(settings['c_eps'])*np.sqrt(mid/2);dgamma=gamma*dm/(2*mid)
    mean=b['tke_diss'][r].astype(LD)/gamma;dmean=(d['tke_diss'][r].astype(LD)-mean*dgamma)/gamma
    k=b['kappaM'][r].astype(LD);dk=d['kappaM'][r].astype(LD);width=b['dzw'].astype(LD).copy();width[-1]/=2
    imported=np.zeros_like(mean)
    for i in range(3):
        flux=LD(settings['alpha_tke'])/(2*LD(b['dzt'][i+1]))*((dk[...,i]+dk[...,i+1])*(mean[...,i+1]-mean[...,i])+(k[...,i]+k[...,i+1])*(dmean[...,i+1]-dmean[...,i]))
        imported[...,i]+=flux/width[i];imported[...,i+1]-=flux/width[i+1]
    e=normal['energy'].astype(LD);coef=normal['coefficient'].astype(LD);bank=LD(normal['background']);boundary=normal['boundary'].astype(LD)
    sl=(*r,slice(None),t1)
    feature=np.concatenate((d['temp'][sl].astype(LD).ravel(),d['salt'][sl].astype(LD).ravel(),(d['tke'][sl].astype(LD)/LD('1e-6')).ravel(),
        (d['kappaH'][r][...,:3].astype(LD)/coef[...,:3]).ravel(),d['u'][sl].astype(LD).ravel(),d['v'][sl].astype(LD).ravel(),
        (dt*d['K_diss_v'][r].astype(LD)/e).ravel(),(dt*d['P_diss_v'][r].astype(LD)/e).ravel(),(dt*d['tke_diss'][r].astype(LD)/e).ravel(),(dt*imported/e).ravel(),
        (d['research_background_energy'][r].astype(LD)/bank).ravel(),(d['research_background_kappa'][r][...,:3].astype(LD)/LD('2e-5')).ravel(),
        (dt*d['research_background_work'][r].astype(LD)/bank).ravel(),d['research_background_factor'][r].astype(LD).ravel(),(d['research_boundary_pe_flux'][r].astype(LD)/boundary).ravel()))
    rho=LD(settings['rho_0']);wv=a['area_t'][r][...,None].astype(LD)*width;volume=a['area_t'][r][...,None].astype(LD)*a['dzt'].astype(LD)
    pe=rho*LD(settings['grav'])*np.sum((-LD(1.67e-4)*d['temp'][sl].astype(LD)+LD(.78e-3)*d['salt'][sl].astype(LD))*volume*a['zt'].astype(LD))
    physical=rho*dt*np.sum((dk[...,:3]*mid[...,:3]+k[...,:3]*dm[...,:3])*wv[...,:3])
    allocation=np.array([pe,rho*dt*np.sum(d['K_diss_v'][r].astype(LD)*wv),rho*dt*np.sum(d['tke_diss'][r].astype(LD)*wv),rho*np.sum(d['tke'][sl].astype(LD)*wv),
        rho*dt*np.sum(imported[...,1]*wv[...,1]),physical,rho*dt*np.sum(d['research_background_work'][r].astype(LD)*wv),rho*np.sum(d['research_background_energy'][r].astype(LD)*wv)],dtype=LD)
    return feature,allocation


def physical_work(a,b,settings):
    t0,t1=int(a['tau']),int(b['tau']);mid=(a['Nsqr'][2:4,2:4,:3,t0].astype(LD)+b['Nsqr'][2:4,2:4,:3,t1].astype(LD))/2
    return LD(settings['rho_0'])*LD(settings['dt_mom'])*np.sum(b['kappaM'][2:4,2:4,:3].astype(LD)*mid*a['area_t'][2:4,2:4,None].astype(LD)*a['dzw'][:3].astype(LD))


def run():
    checked(SPEC['producer']);raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer'])
    check(raw['status']=='measured' and raw['native_evaluations']==16 and raw['AD_calls']==4 and len(raw['FD'])==12,'complete native spatial product batch')
    check(all(c['passed'] for c in raw['checks']),'producer prerequisites')
    check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean spatial guard')
    for name in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[name])
    for item in primary['native_sources']:checked(item)
    proof=json.loads(checked(primary['spatial_verification']).read_text());check(proof['spatial_primal_admitted'],'independent spatial primal admission')
    original=json.loads(checked(primary['homogeneous_report']).read_text());homogeneous=read(original['baseline']['initial'])
    source=checked(proof['producer']);functions=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)]
    setup=copy.deepcopy(next(n for n in functions if n.name=='run'))
    cut=next(i for i,n in enumerate(setup.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='trial' for t in n.targets))
    setup.name='prepare';setup.body=setup.body[:cut]+ast.parse('return physics,solver,constants').body
    oldspec=json.loads(checked(proof['specification']).read_text());scope=dict(np=np,LD=LD,Path=Path,ast=ast,copy=copy,json=json,hashlib=hashlib,brentq=brentq,spectral_reference=spectral_reference,SPEC=oldspec,result=dict(checks=0))
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions+[setup],type_ignores=[])),str(source),'exec'),scope)
    physics,solver,constants=scope['prepare']();physics['check']=check
    observer_source=checked(SPEC['independent_observer']);node=next(n for n in ast.parse(observer_source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='features')
    obs_scope=dict(np=np,LD=LD);exec(compile(ast.Module(body=[node],type_ignores=[]),str(observer_source),'exec'),obs_scope)
    normal=read(raw['normalization']);settings=raw['settings'];a,b=read(raw['initial']),read(raw['baseline_endpoint']);t0,t1=int(a['tau']),int(b['tau'])
    for name in ('runtime','versions','native_extensions','cpu_affinity'):check(raw['provenance'][name]==original['provenance'][name],'same runtime '+name)
    def control(actual,z):
        check(actual.keys()==homogeneous.keys() and all(np.array_equal(actual[n],homogeneous[n]) for n in actual if n!='tke'),'only spatial initial energy changes')
        expected=homogeneous['tke'].copy();expected[2,2:4]*=z[0];expected[3,2:4]*=z[1];expected[-2:]=expected[2:4];expected[:2]=expected[-4:-2]
        check(np.array_equal(actual['tke'],expected),'analytic spatial control including histories/halos')
    def audit(aa,bb):
        trial=dict(label='ample-spatial-products',background_pattern=aa['research_background_energy'][2,2].tolist(),surface_temperature_flux=float(aa['forc_temp_surface'][2,2]))
        metric=physics['audit_pair'](aa,bb,settings,trial,primary['physical_criteria'],solver,constants);result['physical_pairs']+=1
        features=obs_scope['features'](aa,bb,normal,settings);allocation=np.array([metric[n] for n in SPEC['allocation_metrics']],dtype=LD);allocation[5]=physical_work(aa,bb,settings)
        return features,allocation,metric
    control(a,[1.,5.]);baseline,baseline_alloc,metric=audit(a,b)
    check(np.allclose(baseline,read(raw['baseline_features'])['features'],rtol=1e-12,atol=1e-11),'independent baseline208observer')
    width=a['dzw'].astype(LD).copy();width[-1]/=2;wv=a['area_t'][2:4,2:4,None].astype(LD)*width;rho=LD(settings['rho_0']);initial_energy=rho*np.sum(a['tke'][2:4,2:4,:,t0].astype(LD)*wv)
    floating={n for n,v in a.items() if np.issubdtype(v.dtype,np.floating)};products=[];initial_derivatives=[];observer_errors=[]
    for index,item in enumerate(raw['products']):
        p=np.array(primary['directions'][index]);check(np.array_equal(p,item['direction']),'frozen spatial direction')
        initial=read(item['initial_tangent']);expected=np.zeros_like(homogeneous['tke']);expected[2,2:4]=p[0]*homogeneous['tke'][2,2:4];expected[3,2:4]=p[1]*homogeneous['tke'][3,2:4];expected[-2:]=expected[2:4];expected[:2]=expected[-4:-2]
        check(initial.keys()==floating and all(np.array_equal(v,expected if n=='tke' else np.zeros_like(a[n])) for n,v in initial.items()),'analytic complete initial spatial tangent')
        di=rho*np.sum(initial['tke'][2:4,2:4,:,t0].astype(LD)*wv);initial_derivatives.append(di)
        if index==2:check(di==0,'energy transfer direction preserves total initial physical energy')
        carried=read(item['carry_tangent']);check(carried.keys()==floating and all(np.isfinite(v).all() and v.shape==a[n].shape for n,v in carried.items()),'complete finite spatial carried tangent')
        analytic,allocation=observer_tangent(a,b,carried,normal,settings);native=read(item['features'])
        check(np.allclose(native['primal'],baseline,rtol=1e-12,atol=1e-11),'native observer primal parity')
        check(np.allclose(analytic,native['tangent'],rtol=1e-11,atol=1e-9),'independent analytic complete208observer tangent')
        observer_errors.append(float(np.max(abs(analytic-native['tangent']))));products.append((analytic,allocation))
        closure=di+allocation[1]-allocation[2]-allocation[3]-allocation[5]
        layer_scale=rho*np.sum((abs(initial['tke'][2:4,2:4,:,t0].astype(LD))+abs(carried['tke'][2:4,2:4,:,t1].astype(LD))+LD(settings['dt_mom'])*(abs(carried['K_diss_v'][2:4,2:4].astype(LD))+abs(carried['tke_diss'][2:4,2:4].astype(LD))+abs(carried['P_diss_v'][2:4,2:4].astype(LD))+abs(carried['research_background_work'][2:4,2:4].astype(LD))))*wv)
        check(abs(closure)<=500*np.finfo(float).eps*(layer_scale+1),'directional physical energy allocation closes')
    reverse=raw['reverse'];carry=read(reverse['carry_gradient']);seeded=read(reverse['products']);seed=np.cos(np.arange(208)+.5);seed/=np.linalg.norm(seed)
    check(np.array_equal(seed,seeded['seed']),'fixed208feature cotangent')
    check(carry.keys()==floating and all(np.isfinite(v).all() and v.shape==a[n].shape for n,v in carry.items()),'complete finite input carry cotangent')
    gradient=[]
    for axis in (0,1):gradient.append(np.sum(carry['tke'].astype(LD)*read(raw['products'][axis]['initial_tangent'])['tke'].astype(LD)))
    gradient=np.array(gradient,dtype=LD)
    check(np.allclose(gradient,seeded['gradient'],rtol=primary['criteria']['transpose_rtol'],atol=primary['criteria']['transpose_atol']),'analytic full spatial control pullback')
    transpose=[]
    for index,p in enumerate(primary['directions']):
        error=abs(np.dot(gradient,p)-np.dot(products[index][0],seed.astype(LD)));transpose.append(float(error))
        check(np.isclose(np.dot(gradient,p),np.dot(products[index][0],seed.astype(LD)),rtol=primary['criteria']['transpose_rtol'],atol=primary['criteria']['transpose_atol']),'independent full spatial transpose')
    replay=read(reverse['endpoint']);check(replay.keys()==b.keys() and all(np.array_equal(replay[n],b[n]) for n in b),'exact150field checkpoint endpoint')
    stats=reverse['statistics'];check(stats['forward_steps']==1 and stats['recomputed_steps']==1 and stats['reverse_steps']==1 and stats['peak_ram_checkpoints']==1 and stats['reverse_compiler_options']==primary['reverse']['compiler_options'],'frozen spatial checkpoint policy')
    cases={};entries=[];trials=[]
    for row in raw['FD']:
        aa,bb=read(row['initial']),read(row['endpoint']);control(aa,row['controls']);f,allocation,m=audit(aa,bb)
        check(np.allclose(f,read(row['features'])['features'],rtol=1e-12,atol=1e-11),'independent actual spatial FDobserver')
        cases[(row['direction'],row['epsilon'],row['sign'])]=(f,allocation)
        change=allocation[5]-baseline_alloc[5];pred=LD(row['sign'])*LD(str(row['epsilon']))*products[row['direction']][1][5]
        trials.append(dict(direction=row['direction'],epsilon=row['epsilon'],sign=row['sign'],physical_work_change_J=float(change),predicted_change_J=float(pred),remainder_J=float(abs(change-pred)),prediction_error_fraction=float(abs(change-pred)/abs(pred))))
    for index in range(3):
        for epsilon in primary['FD_scales']:
            plus,minus=cases[(index,epsilon,1)],cases[(index,epsilon,-1)];fd=(plus[0]-minus[0])/(2*LD(str(epsilon)));afd=(plus[1]-minus[1])/(2*LD(str(epsilon))*initial_energy)
            errors=[float(np.linalg.norm(fd[lo:hi]-products[index][0][lo:hi])) for _,lo,hi in primary['feature_groups']]
            bounds=[primary['criteria']['FD_absolute']+primary['criteria']['FD_relative']*float(np.linalg.norm(products[index][0][lo:hi])) for _,lo,hi in primary['feature_groups']]
            passes=[e<=v for e,v in zip(errors,bounds)];ae=abs(afd-products[index][1]/initial_energy);ab=primary['criteria']['FD_absolute']+primary['criteria']['FD_relative']*abs(products[index][1]/initial_energy)
            check(all(passes) and np.all(ae<=ab),'original spatial groupedFD/allocation gates')
            entries.append(dict(direction=index,epsilon=epsilon,feature_group_pass=passes,feature_group_error_to_tolerance=[e/v for e,v in zip(errors,bounds)],allocation_pass=(ae<=ab).tolist()))
    orders=[]
    for index in range(3):
        for sign in (-1,1):
            pair=[next(t for t in trials if t['direction']==index and t['sign']==sign and t['epsilon']==eps) for eps in (.001,.0003)]
            order=float(np.log(LD(pair[1]['remainder_J'])/LD(pair[0]['remainder_J']))/np.log(LD('.0003')/LD('.001')))
            orders.append(dict(direction=index,sign=sign,order=order,passed=order>=1.8))
    finite_pass=all(t['passed'] for t in orders) and all(t['prediction_error_fraction']<=.1 for t in trials if t['sign']==1 and t['epsilon']==.001)
    check(result['physical_pairs']==13,'all13ordinary spatial physical pairs')
    result.update(status='verified',spatial_products_admitted=finite_pass,feature_group_checks=90,allocation_checks=48,FD=entries,Taylor_trials=trials,Taylor_orders=orders,
        maximum_transpose_error=max(transpose),maximum_analytic_observer_absolute_error=max(observer_errors),initial_physical_energy_derivatives_J=[float(v) for v in initial_derivatives],
        decision='Admit one-step nonuniform spatial energy products and complete carry transpose; next pressure/advection/history coupling remains a separate physical test.' if finite_pass else 'Retain passing spatial physical/grouped/transpose evidence separately; physical-work Taylor or finite prediction gate remains failed.',
        scope='Native V10single fine step at unequal column factors(1,5), two axes and total-energy-preserving exchange, original scales/tolerances. Independent13physical pairs and explicit face/T/Wenergy accounting. No multi-step spatial/time/source/nonlinear/global adoption.',original_ordinary_native_Taylor_gate_cleared=False)

try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START);OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','spatial_products_admitted','physical_pairs','feature_group_checks','maximum_transpose_error','Taylor_orders','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
