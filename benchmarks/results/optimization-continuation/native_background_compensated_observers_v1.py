"""Original observations/allocations evaluated from compensated physical responses."""
from pathlib import Path
from decimal import Decimal as D, getcontext
import hashlib
import json
import time
import traceback
import numpy as np

B=Path(__file__).resolve().parent
SP=B/'native-background-compensated-observers-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-background-compensated-observers-v1.json'
DATA=B/'native-background-compensated-observers-v1-cpu'
assert not OUT.exists() and not DATA.exists()
DATA.mkdir();START=time.perf_counter();getcontext().prec=90
LD=np.longdouble
result=dict(status='running',stage='source',checks=0,new_native_steps=0,AD_calls=0,observer_calls=0,inactive_state_checks=0,cases=[])


def ref(p):
    p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:
        return {n:z[n] for n in z.files}


def check(okay,name):
    result['checks']+=1;assert bool(okay),name


def save():
    result['seconds']=time.perf_counter()-START
    OUT.write_text(json.dumps(result,indent=2)+'\n')


def arrays(label,**values):
    p=DATA/(label+'.npz');assert not p.exists()
    np.savez_compressed(p,**values)
    return ref(p)


def tile(value):
    return np.broadcast_to(np.asarray(value,dtype=LD),(2,2,len(value)))


def observe(a,b,row,dt,normal,settings):
    result['observer_calls']+=1
    check(result['observer_calls']<=SPEC['budget']['maximum_observer_calls'],'observer cap')
    d={n:np.asarray(v,dtype=LD) for n,v in row['delta'].items()}
    diagnostic={n:np.asarray(v,dtype=LD) for n,v in row['diagnostics'].items()}
    dk=np.asarray(row['delta_kappa'],dtype=LD)
    r=(slice(2,4),slice(2,4));ta,tb=int(a['tau']),int(b['tau'])
    mid=(a['Nsqr'][r][:,:,:,ta].astype(LD)+b['Nsqr'][r][:,:,:,tb].astype(LD))/2
    dm=tile(diagnostic['delta_mid']);bg=LD(2e-5);f=LD(b['research_background_factor'][2,2])
    df=f*LD(row['relative_fraction_change']);dbk=bg*df*np.array([1,1,1,0],dtype=LD)
    dtotal=dk+dbk;kp=b['kappaM'][r].astype(LD)+tile(dk)
    total=b['kappaH'][r].astype(LD)+tile(dtotal)
    bgp=b['research_background_kappa'][r].astype(LD)+tile(dbk)
    active=np.array([1,1,1,0],dtype=LD)
    total_work=LD(dt)*(tile(dtotal)*mid+total*dm)*active
    background_work=LD(dt)*(tile(dbk)*mid+bgp*dm)*active
    heat=tile(diagnostic['delta_heat'])
    gamma=LD(settings['c_eps'])*np.sqrt(mid/2)
    delta_gamma=gamma*dm/(np.sqrt(mid)*(np.sqrt(mid+dm)+np.sqrt(mid)))
    mean=b['tke_diss'][r].astype(LD)/gamma
    delta_mean=(heat/LD(dt)-mean*delta_gamma)/(gamma+delta_gamma)
    imported=np.zeros((2,2,4),dtype=LD)
    k=b['kappaM'][r].astype(LD);width=b['dzw'].astype(LD).copy();width[-1]/=2
    for i in range(3):
        dc=LD(settings['alpha_tke'])*(dk[i]+dk[i+1])/(2*LD(b['dzt'][i+1]))
        c=LD(settings['alpha_tke'])*(k[...,i]+k[...,i+1])/(2*LD(b['dzt'][i+1]))
        flux=dc*(mean[...,i+1]-mean[...,i])+(c+dc)*(delta_mean[...,i+1]-delta_mean[...,i])
        imported[...,i]+=LD(dt)*flux/width[i];imported[...,i+1]-=LD(dt)*flux/width[i+1]
    energy=normal['energy'].astype(LD);coefficient=normal['coefficient'].astype(LD);bank_ref=LD(normal['background'])
    features=np.concatenate((tile(d['temp']).ravel(),tile(d['salt']).ravel(),(tile(d['energy'])/LD('1e-6')).ravel(),
        (tile(dtotal)[...,:3]/coefficient[...,:3]).ravel(),tile(d['u']).ravel(),tile(d['v']).ravel(),
        (LD(dt)*tile(diagnostic['delta_production'])/energy).ravel(),(total_work/energy).ravel(),
        (heat/energy).ravel(),(imported/energy).ravel(),(tile(d['bank'])/bank_ref).ravel(),
        (tile(dbk)[...,:3]/bg).ravel(),(background_work/bank_ref).ravel(),np.full(4,df,dtype=LD),np.zeros(4,dtype=LD)))
    check(features.shape==(208,) and np.isfinite(features).all(),'complete finite208observer')
    wv=a['area_t'][r].astype(LD)[...,None]*width;volume=a['area_t'][r].astype(LD)[...,None]*a['dzt'].astype(LD)
    rho=LD(settings['rho_0']);g=LD(settings['grav'])
    pe=rho*g*np.sum((-LD(1.67e-4)*tile(d['temp'])+LD(.78e-3)*tile(d['salt']))*volume*a['zt'].astype(LD))
    allocation=np.array([pe,rho*np.sum(LD(dt)*tile(diagnostic['delta_production'])*wv),rho*np.sum(heat*wv),
        rho*np.sum(tile(d['energy'])*wv),rho*np.sum(imported[...,1]*wv[...,1]),
        rho*np.sum(tile(diagnostic['delta_work'])*wv),rho*np.sum(background_work*wv),rho*np.sum(tile(d['bank'])*wv)],dtype=LD)
    check(abs(rho*np.sum(imported*wv))<=500*np.finfo(float).eps*max(LD('1e-40'),rho*np.sum(abs(imported*wv))),'observer transport conservative')
    return features,allocation


def affine_row(fund):
    delta={n:np.zeros(4).tolist() for n in ('temp','salt','u','v','energy','Nsqr','bank')};delta['bank']=fund.tolist()
    diagnostic={n:np.zeros(4).tolist() for n in ('delta_mid','delta_mean','delta_production','delta_work','delta_heat','delta_import','delta_background_work')}
    return dict(delta=delta,diagnostics=diagnostic,delta_kappa=[0.]*4,relative_fraction_change=0.)


def run():
    checked(SPEC['producer'])
    history=json.loads(checked(SPEC['history']).read_text());proof=json.loads(checked(SPEC['history_verification']).read_text())
    check(history['status']=='measured' and proof['compensated_full_physical_response_admitted'],'full physical response independently verified')
    raw=json.loads(checked(SPEC['native_report']).read_text());primary=json.loads(checked(raw['specification']).read_text())
    native_proof=json.loads(checked(SPEC['native_verification']).read_text())
    check(native_proof['candidate_forward_products_admitted'] and not native_proof['candidate_positive_Taylor_gate_passed'],'native passing products and failed ordinary Taylor retained')
    for item in primary['native_sources']:checked(item)
    base=read(raw['baseline']['initial']);states=[read(v) for v in raw['baseline']['states']]
    normal=read(raw['normalization']);settings=raw['settings'];bank_ref=float(normal['background'])
    initial_energy=LD(settings['rho_0'])*np.sum(base['tke'][2:4,2:4,:,int(base['tau'])].astype(LD)*base['area_t'][2:4,2:4,None].astype(LD)*np.r_[base['dzw'][:-1],base['dzw'][-1]/2].astype(LD))
    result['initial_physical_energy_J']=float(initial_energy)
    # Saved ordinary inactive-fund trajectories independently establish exact invariance.
    for index in (0,1):
        for epsilon in primary['FD_scales']:
            for sign in (-1,1):
                trajectory=next(t for t in raw['FD_trajectories'] if t['direction']==index and t['epsilon']==epsilon and t['sign']==sign)
                for item,reference in zip(trajectory['states'],states,strict=True):
                    actual=read(item)
                    check(actual.keys()==reference.keys(),'complete inactive saved carry keys')
                    check(all(np.array_equal(actual[n],reference[n]) for n in reference if n!='research_background_energy'),'inactive fund exact whole-carry physical/branch invariance')
                    check(np.all(actual['research_background_energy']>=0),'inactive feasible background funds')
                    result['inactive_state_checks']+=1
    result['stage']='observers';jac=[];sums=[]
    for product in raw['streamed_products']:
        chain=np.stack([read(step['features'])['tangent'].astype(LD) for step in product['steps']])
        check(chain.shape==(37,208),'native full-history observer tangent shape')
        jac.append(chain[-1]);sums.append(chain.sum(axis=0))
    jac=np.stack(jac,axis=1)
    allocation_jac=np.array(native_proof['cumulative_allocation_Jacobian_per_initial_physical_bank'],dtype=LD)
    for family in ('ideal','actual_input'):
        for index in range(3):
            for epsilon in primary['FD_scales']:
                for sign in (-1,1):
                    if index==2:
                        trajectory=next(t for t in history['trajectories'] if t['family']==family and t['epsilon']==epsilon and t['sign']==sign)
                        rows=trajectory['steps'];fund=np.array(trajectory['initial']['bank'],dtype=LD)
                    else:
                        fund=np.zeros(4,dtype=LD)
                        if family=='ideal':fund[index]=LD(str(epsilon))*sign*LD(bank_ref)
                        else:
                            trajectory=next(t for t in raw['FD_trajectories'] if t['direction']==index and t['epsilon']==epsilon and t['sign']==sign)
                            actual=read(trajectory['initial'])['research_background_energy'][2,2]
                            fund=np.array([LD(str(D.from_float(float(p))-D.from_float(float(b)))) for p,b in zip(actual,base['research_background_energy'][2,2],strict=True)])
                        rows=[affine_row(fund) for _ in range(37)]
                    fs=[];alloc=[]
                    for step,(b,row) in enumerate(zip(states,rows,strict=True)):
                        a=base if step==0 else states[step-1];dt=raw['prefix_settings']['dt_mom'] if step<16 else settings['dt_mom']
                        f,allocation=observe(a,b,row,dt,normal,settings);fs.append(f);alloc.append(allocation)
                    allocation=np.array([alloc[-1][i] if i in (0,3,7) else sum(row[i] for row in alloc) for i in range(8)],dtype=LD)
                    artifact=arrays(f'{family}-direction-{index}-{epsilon}-{sign}',features=np.stack(fs),allocations=allocation,initial_bank_delta=fund)
                    result['cases'].append(dict(family=family,direction=index,epsilon=epsilon,sign=sign,data=artifact))
    entries=[]
    for family in ('ideal','actual_input'):
        for index in range(3):
            for epsilon in primary['FD_scales']:
                cases={s:read(next(c['data'] for c in result['cases'] if c['family']==family and c['direction']==index and c['epsilon']==epsilon and c['sign']==s)) for s in (-1,1)}
                fd=(cases[1]['features'][-1]-cases[-1]['features'][-1])/(2*LD(str(epsilon)))
                errors=[float(np.linalg.norm(fd[lo:hi]-jac[lo:hi,index])) for _,lo,hi in primary['feature_groups']]
                norms=[float(np.linalg.norm(jac[lo:hi,index])) for _,lo,hi in primary['feature_groups']]
                bounds=[primary['criteria']['FD_absolute']+primary['criteria']['FD_relative']*n for n in norms]
                passes=[e<=b for e,b in zip(errors,bounds,strict=True)]
                afd=(cases[1]['allocations']-cases[-1]['allocations'])/(2*LD(str(epsilon))*initial_energy)
                ae=abs(afd-allocation_jac[:,index]);ab=LD(str(primary['criteria']['FD_absolute']))+LD(str(primary['criteria']['FD_relative']))*abs(allocation_jac[:,index])
                check(all(passes) and np.all(ae<=ab),'original grouped observer and allocation FD gates')
                entries.append(dict(family=family,direction=index,epsilon=epsilon,group_pass=passes,group_errors=errors,group_error_to_tolerance=[e/b for e,b in zip(errors,bounds,strict=True)],allocation_pass=(ae<=ab).tolist(),allocation_errors=ae.astype(float).tolist()))
    result.update(status='measured',stage='complete',FD=entries,feature_group_checks_per_family=90,allocation_checks_per_family=48,
        feature_groups=primary['feature_groups'],physical_Taylor_orders=history['Taylor_orders'],
        scope='Original208observations/eight allocations for the residual-preserving compensated physical map, all3funding controls. Inactive controls use independently checked exact native carry invariance. Physical work target uses direct physical component, preserving original audit convention and avoiding total-minus-background cancellation. Ordinary-native Taylor failure retained.',
        original_ordinary_native_Taylor_gate_cleared=False)


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({n:result.get(n) for n in ('status','stage','observer_calls','inactive_state_checks','feature_group_checks_per_family','allocation_checks_per_family','seconds','error')}))
if result['status']!='measured':raise SystemExit(1)
