"""Independently reconstruct the replayed temperature stages and neutral choices."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import time as clock_time
import traceback

import numpy as np

B=Path(__file__).resolve().parent
SP=B/'annual-prescribed-salt-wind3-burst-saved-v2-specification.json'
S=json.loads(SP.read_text())
OUT=B/'annual-prescribed-salt-wind3-burst-saved-v2.json'
assert not OUT.exists()
LD=np.longdouble;EPS=np.finfo(LD).eps;START=clock_time.perf_counter()
report=dict(status='running',checks=0,model_calls=0,AD_calls=0,GPU_calls=0,days=[],neutral=[],linear_counts={},maximum_linear_backward_error={})

def ref(p):
    p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):
    assert ref(i['path'])==i;return Path(i['path'])
def load(i,names=None):
    with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in (z.files if names is None else names)}
def check(c,n):
    report['checks']+=1;assert bool(c),n
def norm(a):return np.sqrt(np.sum(a*a,dtype=LD))
def even(a):return ((a[1]-a[0])+(a[2]-a[0]))/2
def profiles(a):return np.stack([np.sum(a[2:-2,2:-2]*w,axis=(0,1),dtype=LD)/den for w,den in weights])
def close(a,b,name):
    check(np.all(abs(a-b)<=128*EPS*(abs(a)+abs(b)+LD('1e-30'))),name)

try:
    parent=json.loads(checked(S['parent']).read_text());spec=json.loads(checked(parent['specification']).read_text())
    checked(spec['producer']);checked(spec['helper'])
    check(parent['status']=='measured_replay' and parent['native_calls_completed']==parent['native_calls_requested']==51,'complete three-path replay')
    guard=json.loads(checked(S['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean replay guard')
    native=json.loads(checked(spec['native']).read_text());settings=native['settings'];dt=LD(settings['dt_tracer'])
    cases=parent['cases'];check([x['label'] for x in cases]==['baseline','plus','minus'],'declared paths')
    geometry=load(cases[0]['initial']);owned=geometry['maskT'].copy();owned[:2]=owned[-2:]=False;owned[:,:2]=owned[:,-2:]=False
    volume=geometry['area_t'][2:-2,2:-2,None]*geometry['dzt']*geometry['maskT'][2:-2,2:-2]
    lon=(geometry['xt'][2:-2]+180)%360-180;lat=geometry['yt'][2:-2]
    north=(lon[:,None]>-80)&(lon[:,None]<20)&(lat[None,:]>15)&(lat[None,:]<65)
    south=np.broadcast_to((lat[None,:]>-65)&(lat[None,:]<-30),north.shape)
    weights=[(volume*r[...,None],np.maximum(np.sum(volume*r[...,None],axis=(0,1),dtype=LD),1)) for r in (north,south)]
    growth=json.loads(checked(S['localization']).read_text());g=load(growth['evidence_arrays']);terminal=g['temperature_even_K'][-1,1];direction=terminal/norm(terminal)
    helper=checked(S['pressure_helper']);node=next(copy.deepcopy(n) for n in ast.parse(helper.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='action')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(helper),'exec'),globals())
    operator=load(spec['GPU_operator']);shape=operator['boundary_mask'].shape
    all_stages=[];archive=[]
    for case,entry in zip(cases,spec['cases']):
        a=load(case['initial']);original=load(entry['restart'])
        check(a.keys()==original.keys() and len(a)==172 and all(np.array_equal(a[n],original[n]) and a[n].dtype==original[n].dtype for n in a),'full172 exact numerical restart')
        prior=json.loads(checked(entry['parent']).read_text());archive.append(load(prior['observations'])['values'])
        check(case['parameters']==prior['parameters'],'same physical parameters')
        check([x['day'] for x in case['days']]==list(range(241,258)),'complete chronology')
    keys=('before','after_advection','after_isopycnal','after_skew','after_vertical','after')
    for offset,day in enumerate(range(241,258)):
        rows=[c['days'][offset] for c in cases];states=[load(r['stages']) for r in rows]
        for ci,(a,row) in enumerate(zip(states,rows)):
            check(all(np.isfinite(v).all() for v in a.values()),'finite stage capture')
            check(all(a[k].dtype==np.dtype(LD) for k in keys),'lossless stage precision')
            check(np.array_equal(a['after_vertical'],a['after']),'terminal stage identity')
            current,nexttime=int(a['before_tau']),int(a['after_tau']);old=next(iter({0,1,2}-{current,nexttime}))
            adv=dt*((LD(1.5)+LD(settings['AB_eps']))*a['after_dtemp'][...,current]-(LD(.5)+LD(settings['AB_eps']))*a['after_dtemp'][...,old])*geometry['maskT']
            checks=((a['after_advection']-a['before'],adv),
                    (a['after_skew']-a['after_advection'],dt*a['after_dtemp_iso']),
                    (a['after_vertical']-a['after_skew'],dt*a['after_dtemp_vmix']))
            for actual,expected in checks:
                bound=500*EPS*(sum(abs(a[k]) for k in keys)+abs(expected)+1)
                check(np.all(abs(actual[owned]-expected[owned])<=bound[owned]),'independent complete thermal stage budget')
            observed=profiles(a['after']);recorded=np.stack((a['observations'][:15],a['observations'][30:45]))*LD(.05)
            check(np.all(abs(observed-recorded)<=500*EPS*(abs(observed)+abs(recorded)+1)),'independent regional observation')
            check(np.array_equal(a['observations'],archive[ci][day-121]),'independent exact archived observation replay')
            time=LD(31104000)+(day-1)*dt;phase=time%(360*86400.);month=int(phase//(30*86400.));w=(phase-month*30*86400.)/(30*86400.)
            cl={n:(1-w)*geometry[n][...,month]+w*geometry[n][...,(month+1)%12] for n in ('qnet','qnec','sst_clim','sss_clim')}
            T=a['before'][...,-1];raw=(cl['qnet']+cl['qnec']*(cl['sst_clim']-T))*geometry['maskT'][...,-1]/LD(3991.86795711963)/LD(settings['rho_0'])
            stock=np.maximum(T-LD(-1.8),0)*geometry['dzt'][-1]
            heat=np.where(raw<0,-np.minimum(stock,np.maximum(-raw*dt,0))/dt,raw)
            salt=LD(1./(30*86400.))*(cl['sss_clim']-a['before_salt'][...,-1])*geometry['maskT'][...,-1]*geometry['dzt'][-1]
            close(a['heat_flux'],heat,'independent imposed heat');close(a['salt_flux'],salt,'independent imposed salt')
            for sample in row['selected_linear_samples']:
                v=load(sample['arrays']);kind=sample['kind'];x,rhs=v['solution'],v['rhs']
                check(all(a.dtype==np.dtype(LD) and np.isfinite(a).all() for a in v.values()),'extended linear witness')
                if kind=='pressure':
                    residual=action(x)-rhs;scale=action(abs(x),True)+abs(rhs)
                    check(norm(residual)<=max(LD('1e-8'),100*np.finfo(float).eps*norm(rhs)),'original pressure residual')
                    check(np.max(abs(residual-v['residual'])/np.maximum(scale,np.finfo(LD).tiny))<=128*EPS,'independent pressure action')
                else:
                    residual=np.sum(v['matrix']*x[None,:],axis=1,dtype=LD)-rhs;scale=np.sum(abs(v['matrix'])*abs(x)[None,:],axis=1,dtype=LD)+abs(rhs)
                backward=np.max(abs(residual)/np.maximum(scale,np.finfo(LD).tiny));check(backward<=128*EPS,'independent selected linear backward error')
                report['linear_counts'][kind]=report['linear_counts'].get(kind,0)+1
                report['maximum_linear_backward_error'][kind]=max(report['maximum_linear_backward_error'].get(kind,0),float(backward))
        e={k:even(np.stack([a[k] for a in states])) for k in keys}
        stage_fields=np.stack([e[keys[i+1]]-e[keys[i]] for i in range(4)])
        stage_profiles=np.stack([profiles(a) for a in stage_fields]);all_stages.append(stage_profiles)
        change=profiles(e['after']-e['before'])
        check(np.all(abs(np.sum(stage_profiles,axis=0,dtype=LD)-change)<=128*EPS*(sum(abs(v) for v in stage_profiles)+1)),
              'even process budget closes')
        projection=np.sum(stage_profiles[:,1]*direction[None,:],axis=1,dtype=LD)
        labels=('advection','isopycnal','skew','vertical_surface')
        strongest=int(np.argmax(abs(projection)))
        # Contributions of individual cells to the signed Southern profile increment.
        contribution=stage_fields[strongest][2:-2,2:-2]*weights[1][0]/weights[1][1]*direction
        index=np.unravel_index(np.argmax(abs(contribution)),contribution.shape);point=(int(index[0]+2),int(index[1]+2),int(index[2]))
        report['days'].append(dict(day=day,stage_norms_K={n:str(norm(a[1])) for n,a in zip(labels,stage_profiles)},
                                   stage_projections_K={n:str(v) for n,v in zip(labels,projection)},
                                   incoming_southern_norm_K=str(norm(profiles(e['before'])[1])),outgoing_southern_norm_K=str(norm(profiles(e['after'])[1])),
                                   dominant_signed_stage=labels[strongest],largest_cell=dict(index=point,latitude=float(geometry['yt'][point[1]]),
                                                                                          longitude=float(geometry['xt'][point[0]]),depth_m=float(-geometry['zt'][point[2]]),
                                                                                          signed_contribution_K=str(contribution[index]))))
        if day not in spec['capture_days']:
            continue
        operands=[[load(item) for item in row['slope_calls']] for row in rows]
        check(all(len(c)==16 for c in operands),'all sixteen slope calls per path')
        decomposed=[]
        for ci,(a,calls) in enumerate(zip(states,operands)):
            K=geometry['K_iso'];de=np.zeros_like(K);dn=np.zeros_like(K)
            de[1:-2,2:-2,1:]=LD(.25)*(K[1:-2,2:-2,1:]+K[1:-2,2:-2,:-1]+K[2:-1,2:-2,1:]+K[2:-1,2:-2,:-1]);de[1:-2,2:-2,0]=LD(.5)*(K[1:-2,2:-2,0]+K[2:-1,2:-2,0])
            dn[2:-2,1:-2,1:]=LD(.25)*(K[2:-2,1:-2,1:]+K[2:-2,1:-2,:-1]+K[2:-2,2:-1,1:]+K[2:-2,2:-1,:-1]);dn[2:-2,1:-2,0]=LD(.5)*(K[2:-2,1:-2,0]+K[2:-2,2:-1,0])
            sum11=np.zeros_like(K[1:-2,2:-2]);sum22=np.zeros_like(K[2:-2,1:-2]);sumx=np.zeros_like(K[2:-2,2:-2,:-1]);sumy=np.zeros_like(sumx);choices=[]
            for i,c in enumerate(calls):
                h,v=c['horizontal'],c['vertical'];policy=bool(c['zero_nonstable']);check(policy==settings['enable_neutral_nonstable_zero_slope'],'same neutral policy')
                denominator=np.minimum(LD(0),v)-LD(1e-20);numerator=-h
                if policy:numerator=np.where(v<0,numerator,LD(0));denominator=np.where(v<0,denominator,LD(-1))
                expected=numerator/denominator;close(c['slope'],expected,'independent neutral slope')
                taper=LD(.5)*(1+np.tanh((-abs(expected)+LD(settings['iso_slopec']))/LD(settings['iso_dslope'])))
                if i<8:
                    kr=(i%4)//2;q=i%2;ki=1-kr
                    if i<4:mask=geometry['maskU'][1:-2,2:-2,ki:];diff=de[1:-2,2:-2,ki:];actual=a['neutral_Ai_ez'][1:-2,2:-2,ki:,q,kr];offsets=(1,2,ki)
                    else:mask=geometry['maskV'][2:-2,1:-2,ki:];diff=dn[2:-2,1:-2,ki:];actual=a['neutral_Ai_nz'][2:-2,1:-2,ki:,q,kr];offsets=(2,1,ki)
                    close(actual,taper*expected*mask,'independent horizontal neutral tensor')
                    term=geometry['dzw'][None,None,:-1+kr or None]*mask*np.maximum(LD(settings['K_iso_steep']),diff*taper)
                    if i<4:sum11[:,:,ki:]+=term
                    else:sum22[:,:,ki:]+=term
                    floor=(diff*taper>LD(settings['K_iso_steep']))
                else:
                    kr=(i-8)//4;q=(i-8)%2;is_x=(i-8)%4<2;mask=geometry['maskW'][2:-2,2:-2,:-1];offsets=(2,2,0);floor=None
                    actual=a['neutral_Ai_bx' if is_x else 'neutral_Ai_by'][2:-2,2:-2,:-1,q,kr]
                    close(actual,taper*expected*mask,'independent vertical neutral tensor')
                    if is_x:sumx+=geometry['dxu'][1+q:-3+q,None,None]*K[2:-2,2:-2,:-1]*taper*expected**2*mask
                    else:sumy+=(geometry['cosu'][1+q:-3+q]*geometry['dyu'][1+q:-3+q])[None,:,None]*K[2:-2,2:-2,:-1]*taper*expected**2*mask
                choices.append(dict(stable=v<0,positive=c['slope']>=0,floor=floor,mask=mask,offsets=offsets))
            close(a['neutral_K_11'][1:-2,2:-2],sum11/(4*geometry['dzt']),'independent K11')
            close(a['neutral_K_22'][2:-2,1:-2],sum22/(4*geometry['dzt']),'independent K22')
            expected33=sumx/(4*geometry['dxt'][2:-2,None,None])+sumy/(4*geometry['dyt'][None,2:-2,None]*geometry['cost'][None,2:-2,None])
            close(a['neutral_K_33'][2:-2,2:-2,:-1],expected33,'independent K33')
            decomposed.append(choices)
        differences={}
        for ci,label in ((1,'plus'),(2,'minus')):
            counts=dict(stable=0,positive=0,floor=0);locations=[]
            for call,(a,b) in enumerate(zip(decomposed[0],decomposed[ci])):
                for key in counts:
                    if a[key] is None:continue
                    changed=(a[key]!=b[key])&a['mask'];counts[key]+=int(np.count_nonzero(changed))
                    for index in np.argwhere(changed)[:8]:locations.append(dict(call=call,predicate=key,index=[int(v+o) for v,o in zip(index,a['offsets'])]))
            differences[label]=dict(counts=counts,first_locations=locations[:20])
        coefficient_even={n:str(norm(even(np.stack([a['neutral_'+n] for a in states])))) for n in ('K_11','K_22','K_33')}
        report['neutral'].append(dict(day=day,branch_differences=differences,even_coefficient_norms=coefficient_even))
    check(report['linear_counts']==dict(pressure=51,island=51,TDMA=918),'all1020selected systems')
    p=B/'annual-prescribed-salt-wind3-burst-stages-v2.npz';check(not p.exists(),'new saved stage profiles')
    np.savez_compressed(p,days=np.arange(241,258),stage_profiles_K=np.stack(all_stages),stage_labels=np.asarray(['advection','isopycnal','skew','vertical_surface']))
    report.update(status='verified_burst',producer=ref(__file__),specification=ref(SP),parent=S['parent'],stage_profiles=ref(p),
                  scope='Independently reconstructs all51thermal stage balances, source fields, exact numerical observation replays and1020selected systems. Four days of all16neutral-slope operands and all7returned tensor/coefficient fields reconstruct. Predicate counts cover captured face-supported stability/abs-sign and horizontal steep-floor choices only, not full annual neutral identity. Stage contribution is not alone a counterfactual attribution of coefficient curvature. Original Taylor failure and inference prohibition remain.')
except Exception as error:report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds']=clock_time.perf_counter()-START;OUT.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({n:report.get(n) for n in ('status','seconds','days','neutral','error')}),flush=True)
if report['status']!='verified_burst':raise SystemExit(1)
