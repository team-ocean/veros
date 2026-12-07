"""Independent full-native products, control, observer and concurrent energy checks."""
import ast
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
SP=B/'native-background-ad-preflight-saved-v2-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-ad-preflight-saved-v2.json'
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
    check(raw['producer']==primary['producer'] and raw['status']=='measured' and raw['stage']=='complete' and raw['native_evaluations']==22 and raw['AD_calls']==5,'complete full-native product preflight')
    guard=json.loads(checked(SPEC['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean native guard')
    for n in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    with zipfile.ZipFile(raw['provenance']['source_snapshot']) as z:check({n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}==raw['provenance']['source_sha256'],'complete native source archive')
    primal=json.loads(checked(primary['primal_verification']).read_text());limiter=json.loads(checked(primary['limiter_verification']).read_text())
    check(primal['status']==limiter['status']=='verified' and primal['V5_primal_parity_passes'] and limiter['limiter_products_admitted'],'verified physical and limiter prerequisites')
    native=json.loads(checked(primal['parent']).read_text());native_spec=json.loads(checked(native['specification']).read_text());canonical=next(c for c in native['cases'] if c['label']=='limited-heating')
    check(raw['settings']==native['settings'],'same native settings')
    for n in ('runtime','versions','native_extensions','cpu_affinity'):check(raw['provenance'][n]==native['provenance'][n],'same native runtime '+n)
    calibration=json.loads(checked(native_spec['spectral_oracle_verification']).read_text());checked(calibration['oracle']);cal=json.loads(checked(calibration['specification']).read_text())
    solver=dict(np=np,LD=LD);functions(cal['solver_helper'],{'matrix','solve','shear_source'},solver);functions(cal['column_helper'],{'bank_flux'},solver)
    constants={}
    for node in ast.parse(checked(cal['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),cal['eos']['path'],'eval'),{},constants)
    physics=dict(np=np,LD=LD,check=check,brentq=brentq,spectral_reference=spectral_reference);functions(SPEC['physical_helper'],{'audit_pair'},physics)
    a0,b0=read(raw['baseline_input']),read(raw['baseline_endpoint']);settings=raw['settings'];crit=primary['criteria']
    for item,actual in ((canonical['initial'],a0),(canonical['endpoint'],b0)):
        expected=read(item);check(actual.keys()==expected.keys() and len(actual)==150 and all(np.array_equal(actual[n],expected[n]) for n in actual),'exact150field baseline replay')
    control=dict(np=np,LD=LD,check=check,constants=constants,baseline_a=a0);functions(SPEC['control_helper'],{'controlled_family'},control)
    normal=read(raw['normalization']);physical_normal=read(primary['physical_normalization'])
    check(np.array_equal(normal['energy'],physical_normal['energy']) and np.array_equal(normal['coefficient'],physical_normal['coefficient']) and np.min(normal['energy'])>0 and np.min(normal['coefficient'])>0 and float(normal['background'])==primary['background_reference'],'fixed positive physical/background references')
    expected_boundary=abs(LD(settings['grav'])*LD(a0['zt'][-1])*(-LD(constants['rho0'])*LD(constants['betaT'])*a0['forc_temp_surface'][2:4,2:4].astype(LD)))
    check(np.allclose(normal['boundary'],expected_boundary,rtol=1e-15,atol=0),'independent positive boundary reference')
    def physical(a,b,z):
        control['controlled_family'](a,z)
        trial=dict(label='limited-controlled',background_specific_energy=float(a['research_background_energy'][2,2,0]),surface_temperature_flux=float(a['forc_temp_surface'][2,2]))
        metric=physics['audit_pair'](a,b,settings,trial,primary['physical_criteria'],solver,constants);result['physical_pairs']+=1
        observer=features(a,b,normal,settings);check(observer.shape==(208,) and np.isfinite(observer).all(),'finite208feature physical observer')
        return metric,observer
    baseline_physics,baseline=physical(a0,b0,np.zeros(4));check(np.allclose(read(raw['baseline_features'])['values'],baseline,rtol=1e-12,atol=1e-11),'independent baseline features')
    columns=[]
    for index in range(4):
        saved=read(next(p['arrays'] for p in raw['products'] if p['kind']=='JVP' and p['index']==index));check(np.allclose(saved['primal'],baseline,rtol=1e-10,atol=1e-9) and np.isfinite(saved['tangent']).all(),'JVP208feature replay');columns.append(saved['tangent'])
    jac=np.stack(columns,axis=1).astype(LD);reverse=next(p for p in raw['products'] if p['kind']=='VJP');rev=read(reverse['arrays']);contraction=rev['seed'].astype(LD)@jac
    check(np.array_equal(rev['jacobian'],jac.astype(float)) and np.allclose(rev['gradient'],contraction,rtol=crit['transpose_rtol'],atol=crit['transpose_atol']),'complete independent native transpose')
    checkpoint=read(reverse['endpoint']);check(checkpoint.keys()==b0.keys() and all(np.array_equal(checkpoint[n],b0[n]) for n in b0),'full checkpoint endpoint replay')
    check(all(reverse['statistics'][n]==v for n,v in primary['reverse']['required_statistics'].items()) and reverse['statistics']['reverse_compiler_options']==primary['reverse']['compiler_options'],'one-step checkpoint counts and scoped compiler options')
    carry=read(reverse['carry_gradient']);expected_floats={n for n,v in a0.items() if np.issubdtype(v.dtype,np.floating)}
    check(carry.keys()==expected_floats and all(np.isfinite(v).all() for v in carry.values()),'complete floating150carry cotangents')
    temp=a0['temp'].astype(LD);h=a0['dzt'].astype(LD);mean=np.sum(temp*h[None,None,:,None],axis=2,keepdims=True)/np.sum(h);dtemp=(temp-mean)*a0['maskT'][...,None]
    drho=-LD(constants['rho0'])*LD(constants['betaT'])*dtemp*a0['maskT'][...,None];dhd=-LD(settings['grav'])*LD(constants['betaT'])*a0['zt'][None,None,:,None].astype(LD)*dtemp*a0['maskT'][...,None]
    composed=np.array([np.sum(carry['tke'].astype(LD)*a0['tke']),np.sum(carry['temp'].astype(LD)*dtemp)+np.sum(carry['rho'].astype(LD)*drho)+np.sum(carry['Hd'].astype(LD)*dhd)+np.sum(carry['Nsqr'].astype(LD)*a0['Nsqr']),np.sum(carry['u'].astype(LD)*a0['u']),np.sum(carry['research_background_energy'].astype(LD)*a0['research_background_energy'])])
    check(np.allclose(composed,rev['gradient'],rtol=crit['transpose_rtol'],atol=crit['transpose_atol']),'independent four-control composition of full carry pullback')
    r=(slice(2,4),slice(2,4));width=h.copy();width=a0['dzw'].astype(LD).copy();width[-1]/=2;wv=a0['area_t'][r].astype(LD)[...,None]*width;volume=a0['area_t'][r].astype(LD)[...,None]*h
    rho=LD(settings['rho_0']);g=LD(settings['grav']);bt=LD(constants['betaT']);bs=LD(constants['betaS']);energy=normal['energy'].astype(LD);bank_ref=LD(normal['background']);bank=LD(baseline_physics['initial_TKE_J'])
    oldtemp=a0['temp'][2:4,2:4,:,int(a0['tau'])].astype(LD);dtemp0=np.zeros((2,2,4,4),dtype=LD);dtemp0[...,1]=oldtemp-np.sum(oldtemp*h,axis=-1,keepdims=True)/np.sum(h)
    pe=g*LD(constants['rho0'])*np.sum((-bt*(jac[:16].reshape(2,2,4,4)-dtemp0)+bs*jac[16:32].reshape(2,2,4,4))*(volume*a0['zt'].astype(LD))[...,None],axis=(0,1,2))
    sums=lambda lo,hi:rho*np.sum(jac[lo:hi].reshape(2,2,4,4)*(energy*wv)[...,None],axis=(0,1,2))
    source,total_work,heat=[sums(lo,hi) for lo,hi in ((92,108),(108,124),(124,140))]
    remaining=rho*LD('1e-6')*np.sum(jac[32:48].reshape(2,2,4,4)*wv[...,None],axis=(0,1,2));bg_work=rho*bank_ref*np.sum(jac[184:200].reshape(2,2,4,4)*wv[...,None],axis=(0,1,2));bg_remaining=rho*bank_ref*np.sum(jac[156:172].reshape(2,2,4,4)*wv[...,None],axis=(0,1,2))
    imported=jac[140:156].reshape(2,2,4,4)*(rho*energy*wv)[...,None];check(np.all(abs(np.sum(imported,axis=(0,1,2)))<=500*np.finfo(float).eps*np.sum(abs(imported),axis=(0,1,2))),'physical transport derivative globally conservative')
    empty_import=np.sum(imported[:,:,1],axis=(0,1));allocation=np.stack((pe,source,heat,remaining,empty_import,total_work-bg_work,bg_work,bg_remaining))/bank
    all_pass=True
    for index in range(4):
        for epsilon in primary['FD_scales']:
            values=[];metrics=[]
            for sign in (1,-1):
                row=next(e for e in raw['evaluations'] if e['index']==index and e['epsilon']==epsilon and e['sign']==sign);z=np.eye(4)[index]*epsilon*sign;a,b=read(row['initial']),read(row['endpoint']);metric,observed=physical(a,b,z);saved=read(row['arrays'])
                check(np.array_equal(saved['controls'],z) and np.allclose(saved['features'],observed,rtol=1e-12,atol=1e-11),'independent ordinary control features');values.append(observed);metrics.append(metric)
            fd=(values[0]-values[1])/(2*LD(epsilon));errors=[float(np.linalg.norm(fd[lo:hi]-jac[lo:hi,index])) for _,lo,hi in primary['feature_groups']];norms=[float(np.linalg.norm(jac[lo:hi,index])) for _,lo,hi in primary['feature_groups']];passed=[e<=crit['FD_absolute']+crit['FD_relative']*n for e,n in zip(errors,norms)]
            observed=[]
            for metric in metrics:observed.append(np.array([metric[n] for n in ('PE_change_J','physical_shear_J','heat_J','remaining_TKE_J','imported_initially_empty_interface_J','physical_work_J','background_work_J','remaining_background_J')],dtype=LD))
            fd_alloc=(observed[0]-observed[1])/(2*LD(epsilon)*bank);alloc_error=abs(fd_alloc-allocation[:,index]);alloc_pass=alloc_error<=LD('1e-8')+LD('.002')*abs(allocation[:,index])
            all_pass=all_pass and all(passed) and bool(np.all(alloc_pass))
            result['FD'].append(dict(index=index,epsilon=epsilon,errors=errors,norms=norms,groups_pass=passed,allocation_errors_per_initial_physical_bank=alloc_error.astype(float).tolist(),allocation_pass=alloc_pass.tolist()))
    check(result['physical_pairs']==17,'all17ordinary physical pairs')
    result.update(status='verified',full_native_products_admitted=bool(all_pass),feature_group_checks=120,derived_allocation_checks=64,
        maximum_transpose_absolute_error=float(np.max(abs(rev['gradient']-contraction))),maximum_control_composition_error=float(np.max(abs(rev['gradient']-composed))),
        baseline_physics=baseline_physics,control_columns=primary['control_columns'],allocation_rows=['PE_gain','physical_shear','heat','remaining_TKE','empty_interface_import','physical_work','background_work','remaining_background'],allocation_derivatives_per_initial_physical_bank=allocation.astype(float).tolist(),
        background_factor_log_background_sensitivity=jac[200:204,3].astype(float).tolist(),checkpoint_statistics=reverse['statistics'])


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,
        scope='V6one14.0625snative limited-heating map, four fixed-pattern logcontrols,208features and full150carry. Checkpointed reverse and17independent ordinary physical pairs. No hour, finite-useful update, boundary/transition, nonlinear/global or background supply interpretation.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','full_native_products_admitted','physical_pairs','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
