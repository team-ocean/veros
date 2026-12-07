"""Independent coupled physics, transport-observer and local-product checks."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from native_wbank_spectral_audit_v1 import build_auditor

B=Path(__file__).resolve().parent
SP=B/'native-wbank-ad-preflight-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-wbank-ad-preflight-saved-v1.json'
assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,physical_pairs=0,FD=[],new_model_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def check(value,name):
    result['checks']+=1;assert bool(value),name


def functions(item,names,scope):
    path=checked(item);nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)


def features(a,b,energy,coefficient,settings):
    t0,t1=int(a['tau']),int(b['tau']);r=(slice(2,4),slice(2,4));sl=(*r,slice(None),t1)
    nmid=(a['Nsqr'][2:4,2:4,:,t0].astype(LD)+b['Nsqr'][2:4,2:4,:,t1].astype(LD))/2
    gamma=LD(settings['c_eps'])*np.sqrt(nmid/2)
    mean=b['tke_diss'][r].astype(LD)/gamma
    k=b['kappaM'][r].astype(LD)
    h=b['dzt'].astype(LD);width=b['dzw'].astype(LD).copy();width[-1]/=2
    imported=np.zeros_like(mean)
    for i in range(3):
        flux=LD(settings['alpha_tke'])*(k[...,i]+k[...,i+1])*(mean[...,i+1]-mean[...,i])/(2*h[i+1])
        imported[...,i]+=flux/width[i];imported[...,i+1]-=flux/width[i+1]
    dt=LD(settings['dt_tracer'])
    values=np.concatenate((b['temp'][sl].astype(LD).ravel(),(b['salt'][sl].astype(LD)-35).ravel(),
        (b['tke'][sl].astype(LD)/LD('1e-6')).ravel(),(b['kappaH'][r][...,:-1].astype(LD)/coefficient[...,:-1]).ravel(),
        b['u'][sl].astype(LD).ravel(),b['v'][sl].astype(LD).ravel(),
        (dt*b['K_diss_v'][r].astype(LD)/energy).ravel(),(dt*b['P_diss_v'][r].astype(LD)/energy).ravel(),
        (dt*b['tke_diss'][r].astype(LD)/energy).ravel(),(dt*imported/energy).ravel()))
    check(values.shape==(156,) and np.isfinite(values).all(),'finite physical156feature observer')
    return values


def run():
    parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text())
    checked(parent['producer']);check(parent['producer']==primary['producer'] and parent['status']=='measured' and parent['native_evaluations']==17 and parent['AD_calls']==4,'complete declared local products')
    guard=json.loads(checked(SPEC['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean native guard')
    for name in ('policy','primitive','simulation_helper','carry_helper','oracle'):checked(primary[name])
    for item in primary['native_sources']:checked(item)
    hour=json.loads(checked(primary['hour_verification']).read_text());check(hour['status']=='verified' and hour['common_hour_accuracy_passes'],'verified transported-bank hour prerequisite')
    native=json.loads(checked(primary['native_reference']).read_text());canonical=next(c for c in native['cases'] if c['label']=='empty-coupled')
    baseline_a,baseline_b=read(parent['baseline_input']),read(parent['baseline_endpoint'])
    for item,actual in ((canonical['initial'],baseline_a),(canonical['endpoint'],baseline_b)):
        expected=read(item);check(actual.keys()==expected.keys() and len(actual)==145 and all(np.array_equal(actual[n],expected[n]) for n in actual),'exact145field canonical replay')
    settings=parent['settings'];check(settings==canonical['settings'],'unchanged native settings')
    for key in ('runtime','versions','native_extensions','cpu_affinity'):check(parent['provenance'][key]==canonical['provenance'][key],'compatible runtime '+key)
    for name,digest in canonical['provenance']['source_sha256'].items():check(parent['provenance']['source_sha256'][name]==digest,'unchanged native source '+name)
    calibration=json.loads(checked(primary['oracle_verification']).read_text());check(calibration['status']=='verified' and calibration['oracle']==primary['oracle'],'calibrated spectral physics oracle')
    cal_spec=json.loads(checked(calibration['specification']).read_text())
    audit,_=build_auditor(cal_spec['physical_helper'],cal_spec['column_helper'],cal_spec['solver_helper'],cal_spec['eos'],check,checked)
    constants={};eos=checked(cal_spec['eos'])
    for node in ast.parse(eos.read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),str(eos),'eval'),{},constants)
    control=dict(np=np,LD=LD,check=check,baseline_a=baseline_a,constants=constants)
    functions(primary['control_family_helper'],{'controlled_family'},control)
    normalization=read(parent['normalization']);reference=read(primary['normalization_reference']);tref=int(reference['tau'])
    energy=reference['tke'][2:4,2:4,:,tref].astype(LD)
    coefficient=LD(settings['c_k'])*np.sqrt(2/reference['Nsqr'][2:4,2:4,:,tref].astype(LD))*energy
    check(np.min(energy)>0 and np.allclose(energy,normalization['energy'],rtol=1e-15,atol=0) and np.allclose(coefficient,normalization['coefficient'],rtol=1e-15,atol=0),'fixed positive reference normalization')
    control['controlled_family'](baseline_a,np.zeros(3))
    baseline_physical=audit(baseline_a,baseline_b,settings,primary['PE_recovery_bound_J']);result['physical_pairs']+=1
    baseline=features(baseline_a,baseline_b,energy,coefficient,settings)
    check(np.allclose(baseline,read(parent['baseline_features'])['values'],rtol=1e-12,atol=1e-11),'independent baseline observer')
    columns=[]
    for i in range(3):
        data=read(next(p['arrays'] for p in parent['products'] if p['kind']=='JVP' and p['index']==i))
        check(data['tangent'].shape==(156,) and np.isfinite(data['tangent']).all() and np.allclose(data['primal'],baseline,rtol=1e-10,atol=1e-9),'JVP primal replay')
        columns.append(data['tangent'])
    jac=np.stack(columns,axis=1).astype(LD)
    reverse=read(next(p['arrays'] for p in parent['products'] if p['kind']=='VJP'))
    contraction=reverse['seed'].astype(LD)@jac
    check(np.array_equal(reverse['jacobian'],jac.astype(float)) and np.allclose(reverse['primal'],baseline,rtol=1e-10,atol=1e-9) and np.allclose(reverse['gradient'],contraction,rtol=1e-5,atol=1e-9),'complete independent transpose contraction')
    rho,g,bt,bs=[LD(v) for v in (settings['rho_0'],settings['grav'],constants['betaT'],constants['betaS'])]
    h=baseline_a['dzt'].astype(LD);width=baseline_a['dzw'].astype(LD).copy();width[-1]/=2
    volume=baseline_a['area_t'][2:4,2:4,None].astype(LD)*h
    wv=baseline_a['area_t'][2:4,2:4,None].astype(LD)*width
    t0=int(baseline_a['tau']);temp0=baseline_a['temp'][2:4,2:4,:,t0].astype(LD)
    dtemp0=np.zeros((2,2,4,3),dtype=LD);dtemp0[...,1]=temp0-np.sum(temp0*h,axis=-1,keepdims=True)/np.sum(h)
    pe=g*LD(constants['rho0'])*np.sum((-bt*(jac[:16].reshape(2,2,4,3)-dtemp0)+bs*jac[16:32].reshape(2,2,4,3))*(volume*baseline_a['zt'].astype(LD))[...,None],axis=(0,1,2))
    sum_feature=lambda lo,hi:rho*np.sum(jac[lo:hi].reshape(2,2,4,3)*(energy*wv)[...,None],axis=(0,1,2))
    source,work,heat=[sum_feature(lo,hi) for lo,hi in ((92,108),(108,124),(124,140))]
    remaining=rho*LD('1e-6')*np.sum(jac[32:48].reshape(2,2,4,3)*wv[...,None],axis=(0,1,2))
    imported=jac[140:156].reshape(2,2,4,3)*(rho*energy*wv)[...,None]
    global_import=np.sum(imported,axis=(0,1,2));absolute_import=np.sum(abs(imported),axis=(0,1,2))
    check(np.all(abs(global_import)<=500*np.finfo(float).eps*absolute_import),'transport derivative conserves global bank')
    empty_import=np.sum(imported[:,:,1],axis=(0,1))
    bank=LD(baseline_physical['initial_bank_J'])
    allocation=np.stack((pe,source,heat,remaining,empty_import,work))/bank
    groups=[(0,16),(16,32),(32,48),(48,60),(60,76),(76,92),(92,108),(108,124),(124,140),(140,156)]
    for index in range(3):
        for epsilon in primary['FD_scales']:
            values=[];physical=[]
            for sign in (1,-1):
                row=next(r for r in parent['evaluations'] if r['index']==index and r['epsilon']==epsilon and r['sign']==sign)
                z=np.eye(3)[index]*epsilon*sign;a,b=read(row['initial']),read(row['endpoint'])
                control['controlled_family'](a,z)
                metric=audit(a,b,settings,primary['PE_recovery_bound_J']);result['physical_pairs']+=1
                observed=features(a,b,energy,coefficient,settings)
                saved=read(row['arrays']);check(np.array_equal(saved['controls'],z) and np.allclose(observed,saved['features'],rtol=1e-12,atol=1e-11),'independent FD control and physical observer')
                values.append(observed);physical.append(metric)
            fd=(values[0]-values[1])/(2*LD(epsilon))
            errors=[float(np.linalg.norm(fd[a:b]-jac[a:b,index])) for a,b in groups];norms=[float(np.linalg.norm(jac[a:b,index])) for a,b in groups]
            passes=[e<=1e-8+.002*n for e,n in zip(errors,norms)];check(all(passes),'all original numeric physical/import groups')
            observed_alloc=[]
            for metric in physical:observed_alloc.append(np.array([metric['PE_gain_J'],metric['physical_shear_J'],metric['TKE_heat_J'],metric['remaining_TKE_J'],metric['per_interface_import_J'][1],metric['actual_mixing_work_J']],dtype=LD))
            fd_alloc=(observed_alloc[0]-observed_alloc[1])/(2*LD(epsilon)*bank)
            alloc_error=abs(fd_alloc-allocation[:,index]);alloc_pass=alloc_error<=LD('1e-8')+LD('.002')*abs(allocation[:,index])
            check(np.all(alloc_pass),'independent allocation and import sensitivity budget')
            result['FD'].append(dict(index=index,epsilon=epsilon,errors=errors,norms=norms,groups_pass=passes,allocation_absolute_errors_per_initial_bank=alloc_error.astype(float).tolist()))
    check(result['physical_pairs']==13,'all declared ordinary physical pairs')
    imported_baseline=LD(baseline_physical['per_interface_import_J'][1])
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
        feature_group_checks=60,derived_allocation_checks=36,maximum_transpose_absolute_error=float(np.max(abs(reverse['gradient'].astype(LD)-contraction))),
        allocation_derivative_rows=['PE_gain','physical_shear','TKE_heat','remaining_TKE','empty_interface_import','actual_mixing_work'],
        allocation_derivative_columns=['log_initial_TKE','log_initial_stratification','log_initial_zonal_shear'],
        allocation_derivatives_per_initial_bank=allocation.astype(float).tolist(),
        empty_interface_import_J=float(imported_baseline),empty_interface_import_log_sensitivities=(empty_import/imported_baseline).astype(float).tolist(),
        scope='Native V4one14.0625sstep, three fixed-pattern initial logcontrols and156physical features with positive-reference scales. Mixed-empty energy pattern remains fixed; full145field captures retained. No complete-hour transported-bank AD or global boundary/adoption claim.',
        decision='Local native coupled-bank physical products and original-scale ordinary differences independently verify, including imported-energy feedback and complete transpose. Admit separately specified complete-hour checkpoint products for this exact control/observer family only.')


try:
    run()
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2,default=lambda value:value.item())+'\n')
print(json.dumps({k:result.get(k) for k in ('status','physical_pairs','feature_group_checks','seconds','error')}),flush=True)
