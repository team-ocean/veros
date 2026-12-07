"""Fixed-domain spatial response of the independently calibrated symmetric map."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
from pathlib import Path
import ast,hashlib,json,time,traceback,sys
import numpy as np
import scipy
from capped_tke_coupled_moments_v1 import conditional
from accurate_spatial_projection_v1 import project

B=Path(__file__).resolve().parent
SP=B/'native-symmetric-spatial-reference-v2-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-symmetric-spatial-reference-v2-cpu'
OUT.mkdir(exist_ok=False)
START=time.perf_counter();L=np.longdouble
report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,local_roots=0,conditional_integrations=0,calibration=[],solutions=[])
def ref(p):
    p=Path(p)
    return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):
    assert ref(v['path'])==v,v['path']
    return Path(v['path'])
def read(v):
    with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(okay,name):
    report['checks'].append(dict(name=name,passed=bool(okay)));save();assert bool(okay),name
def arrays(label,values):
    p=OUT/(label+'.npz');assert not p.exists();np.savez_compressed(p,**values);return ref(p)
def advect(data,theta):
    east=.5*(theta+np.roll(theta,-1,axis=0))*data['u']
    top=np.zeros_like(theta);top[:,:-1]=.5*(theta[:,:-1]+theta[:,1:])*data['w'][:,:-1]
    return -(east-np.roll(east,1,axis=0))/data['dx']-(top-np.concatenate((np.zeros_like(top[:,:1]),top[:,:-1]),axis=-1))/data['h']
def half(data,theta):
    interval=.5*s['dt_tracer']
    return theta+interval*advect(data,theta+.5*interval*advect(data,theta))
def symmetric_fixture(nx,control):
    data=project(fixture(original,base,nx,control,s))
    data['pre']={n:half(data,data[n]) for n in ('temp','salt')}
    data['npre']=stratification(data['pre']['temp'],data['pre']['salt'],data['d'],s['grav'])
    eps=L(np.finfo(float).eps);volume=data['volume'].astype(L).ravel();q=data['up'].astype(L)
    check(np.all(data['energy']>=0) and data['positive_continuum_minimum']>0,'nonnegative original smooth energy field')
    check(abs(np.mean(data['average'])-3)<=500*eps*3,'unchanged analytic total-energy average')
    check(np.max(abs(volume@q))<=500*eps*np.max(volume@abs(q)) and np.all(q-np.diag(np.diag(q))>=0),'conservative positive donor-face energy transport')
    check(abs(data['ww'][:,-1]).max()<=500*eps*abs(data['ww']).max(),'closed incoming projected transport')
    return data
def moments(data,k,method):
    report['conditional_integrations']+=1
    check(report['conditional_integrations']<=SPEC['budget']['conditional_integrations'],'original bounded integration count')
    return conditional(data,s,k,cn,limits,method=method)
def work(data,k,v):
    return L(s['rho_0'])*L(s['dt_mom'])*np.sum(k[:,:3].astype(L)*v['nmid'][:,:3].astype(L)*data['volume'][:,:3].astype(L))
def validate_stages(data,v):
    final={n:half(data,v[n]) for n in ('temp','salt')}
    area=L(data['dx']*data['cross']);volume=area*data['h'].astype(L)
    for name in ('temp','salt'):
        incoming=np.sum(data[name].astype(L)*volume);pre=np.sum(data['pre'][name].astype(L)*volume)
        mixed=np.sum(v[name].astype(L)*volume);end=np.sum(final[name].astype(L)*volume)
        forcing=L(s['dt_tracer'])*area*np.sum(data['forcing'][name].astype(L))
        bound=L(crit['inventory_relative'])*max(1,abs(incoming))
        check(abs(pre-incoming)<=bound and abs(end-mixed)<=bound and abs(end-incoming-forcing)<=bound,'original inventory through both symmetric transport stages '+name)
    check(np.all(stratification(final['temp'],final['salt'],data['d'],s['grav'])>0),'stable actual post-transport endpoint')
    return final
def invariants(data):
    area=L(data['dx']*data['cross']);vol=area*data['h'].astype(L);wv=data['volume'].astype(L)
    return dict(energy_J=float(L(s['rho_0'])*np.sum(data['energy'].astype(L)*wv)),background_J=float(L(s['rho_0'])*np.sum(data['bank'].astype(L)*wv)),mode_KE_J=float(L(s['rho_0'])/2*np.sum(data['u_mode'].astype(L)**2*vol)),temp_inventory=float(np.sum(data['temp'].astype(L)*vol)),salt_inventory=float(np.sum(data['salt'].astype(L)*vol)),area_m2=float(area*data['nx']),domain_length_m=float(data['nx']*data['dx']),cross_m=data['cross'])

try:
    checked(SPEC['producer']);check(json.loads(checked(SPEC['projection_verification']).read_text())['status']=='verified','independent80digit projected-transport arithmetic verified')
    for v in SPEC['sources']:checked(v)
    baseline=json.loads(checked(SPEC['native_baseline']).read_text());primary=json.loads(checked(baseline['specification']).read_text());s=baseline['settings'];crit=primary['physical_criteria'];source=json.loads(checked(primary['source_specification']).read_text());origin=json.loads(checked(source['native_configuration']).read_text());original=read(origin['cases'][0]['initial']);base=read(source['unperturbed_initial']);CONSTANTS=dict(zt=original['zt']);limits=np.array([40.,100.,160.,80.]);report['runtime']=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,affinity=sorted(os.sched_getaffinity(0)),longdouble_bits=np.finfo(L).nmant+1)
    for item,names in [(SPEC['fixture_helper'],{'fixture','stratification'}),(SPEC['cn_helper'],{'cn'}),(SPEC['physical_helper'],{'physical'})]:
        p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
    coarse_data={};fine_data={};native_coefficients={};fine_work=[]
    for entry in SPEC['native_points']:
        control=entry['control'];raw=json.loads(checked(entry['native']).read_text());audit=json.loads(checked(entry['physical_audit']).read_text());a,b=read(raw['initial']),read(raw['endpoint']);t0,t1=int(a['tau']),int(b['tau']);r=(slice(2,-2),slice(2,-2))
        check(audit['complete_native_capped_primal_verified'],'original native point independently physically verified')
        check(np.all(a['v']==0) and np.all(b['research_capped_stage_v']==0) and all(np.array_equal(a[n][2:-2,2],a[n][2:-2,3]) for n in ('temp','salt','u','w','tke','Nsqr','research_background_energy')),'actual incoming symmetry and zero V justify conservative two-row reduction')
        data=symmetric_fixture(64,control);fine_data[control]=data;native_coefficients[control]=b['kappaM'][2:-2,2]
        for name,saved in [('u',a['u'][2:-2,2,:,t0]),('w',a['w'][2:-2,2,:,t0]),('temp',a['temp'][2:-2,2,:,t0]),('salt',a['salt'][2:-2,2,:,t0]),('energy',a['tke'][2:-2,2,:,t0]),('bank',a['research_background_energy'][2:-2,2])]:check(np.array_equal(data[name],saved),'exact native64 incoming '+name)
        q=read(raw['transport_generator'])['generator'];indices=(np.arange(64)[:,None]*8+np.arange(4)[None,:]).ravel();other=indices+4
        check(np.allclose(q[np.ix_(indices,indices)],data['up'],rtol=1e-12,atol=1e-18) and np.allclose(q[np.ix_(other,other)],data['up'],rtol=1e-12,atol=1e-18) and np.all(q[np.ix_(indices,other)]==0) and np.all(q[np.ix_(other,indices)]==0),'actual full512-node native operator reduces to both symmetric blocks')
        report['stage']='changed64-reference-calibration';save();k=native_coefficients[control];v=moments(data,k,'RK45');summary=physical(data,s,k,v,crit,limits);final=validate_stages(data,v)
        for name,actual in [('temp',b['research_capped_postmix_temp'][2:-2,2]),('salt',b['research_capped_postmix_salt'][2:-2,2]),('nmid',b['research_capped_nmid'][2:-2,2]),('u',b['research_capped_stage_u'][2:-2,2]),('production',b['K_diss_v'][2:-2,2]),('end',b['tke'][2:-2,2,:,t1]),('mean',b['research_capped_mean_energy'][2:-2,2]),('target',b['research_capped_mean_kappa'][2:-2,2]),('heat',b['research_capped_mean_heat'][2:-2,2])]:
            moment=name in ('end','mean','target','heat');check(np.allclose(v[name],actual,rtol=1e-11 if moment else crit['native_equation_rtol'],atol=1e-16 if moment else crit['native_equation_atol']),'changed64 reduced reference native stage '+name)
        for n in ('temp','salt'):
            check(np.allclose(data['pre'][n],b['research_capped_premix_'+n][2:-2,2],rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']) and np.allclose(final[n],b[n][2:-2,2,:,t1],rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'changed64 symmetric pre/end stages '+n)
        value=work(data,k,v);error=float(value-L(audit['mixing_work_J']));check(abs(error)<=SPEC['point_work_J'],'changed64 reference matches independently accepted native work within .01J');fine_work.append(value);report['calibration'].append(dict(control=control,reference_work_J=float(value),native_work_J=audit['mixing_work_J'],work_error_J=error,invariants=invariants(data),physical=summary,fields=arrays('calibration-'+str(control),dict(k=k,**{n:v[n] for n in ('temp','salt','nmid','u','production','end','mean','target','heat','transport')}))));save()
    for control in SPEC['controls']:
        report['stage']='coarse32-root-'+str(control);report['local_roots']+=1;check(report['local_roots']<=2,'two missing coarse roots only');data=symmetric_fixture(32,control);coarse_data[control]=data;fine=fine_data[control];a_inv,b_inv=invariants(data),invariants(fine)
        check(all(abs(L(a_inv[n])-L(b_inv[n]))<=500*L(np.finfo(float).eps)*max(1,abs(L(b_inv[n]))) for n in a_inv),'original domain/initial energy/bank/mode/tracer invariants preserved across grids')
        xc=(np.arange(32)-.5)*data['dx'];xf=(np.arange(64)-.5)*fine['dx'];saved=native_coefficients[control];k=np.stack([np.interp(xc,xf,saved[:,level],period=200000.) for level in range(4)],axis=-1);iterations=[]
        for iteration in range(SPEC['budget']['maximum_fixed_point_iterations']):
            v=moments(data,k,'DOP853');error=float(np.max(abs(k-v['target'])/np.maximum(k,v['target'])));work_error=float(abs(work(data,k,v)-work(data,v['target'],v)));iterations.append(dict(iteration=iteration+1,relative_root_error=error,moment_work_error_J=work_error));report['active_iterations']=iterations;save()
            if error<=SPEC['iteration_relative_tolerance'] and work_error<=SPEC['point_work_J']:break
            k=v['target']
        check(error<=SPEC['iteration_relative_tolerance'] and work_error<=SPEC['point_work_J'],'bounded original coarse root and independent moment-work convergence');summary=physical(data,s,k,v,crit,limits);independent=moments(data,k,'RK45');independent_summary=physical(data,s,k,independent,crit,limits)
        check(all(np.allclose(v[n],independent[n],rtol=1e-11,atol=1e-16) for n in ('end','mean','target','heat')),'independent RK45/DOP853 coarse nonlinear moments at original tolerances');check(abs(work(data,k,v)-work(data,independent['target'],independent))<=SPEC['point_work_J'],'independent actual coarse moment work within .01J');final=validate_stages(data,independent)
        report['solutions'].append(dict(control=control,nx=32,iterations=iterations,work_J=float(work(data,k,independent)),invariants=a_inv,physical=summary,independent_physical=independent_summary,fields=arrays('coarse-'+str(control),dict(k=k,**{n:independent[n] for n in ('temp','salt','nmid','u','production','end','mean','target','heat','transport')},final_temp=final['temp'],final_salt=final['salt']))));save()
    coarse_effect=L(report['solutions'][1]['work_J'])-L(report['solutions'][0]['work_J']);fine_effect=fine_work[1]-fine_work[0];shift=coarse_effect-fine_effect;uncertainty=4*L(SPEC['point_work_J']);limit=L(SPEC['effect_allowance_J']);passed=abs(shift)+uncertainty<=limit;failed=abs(shift)-uncertainty>limit
    check(passed or failed,'paired spatial decision separated from original point-work precision');report.pop('active_iterations',None);report.update(status='verified',stage='complete',coarse_effect_J=float(coarse_effect),fine_effect_J=float(fine_effect),effect_shift_J=float(shift),point_precision_allowance_J=float(uncertainty),original_effect_allowance_J=float(limit),shift_fraction_of_original_prediction=float(abs(shift)/L(SPEC['frozen_prediction_J'])),paired_spatial_screen_passed=bool(passed),scope='Changed symmetric map, same original initial fields/domain/control/horizon. Two missing32 roots and two changed64 calibrations only. This paired32-to64 response screen is not a continuum spatial bound or full-native32/longer-horizon/other-control/inference/adoption proof. All original failures retained.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','local_roots','conditional_integrations','coarse_effect_J','fine_effect_J','effect_shift_J','original_effect_allowance_J','paired_spatial_screen_passed','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
