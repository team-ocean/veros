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
SP=B/'native-background-depletion-history-forward-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-depletion-history-forward-saved-v1.json'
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
    check(raw['status']=='measured' and raw['stage']=='complete' and raw['native_evaluations']==418 and raw['AD_calls']==66 and raw['ordinary_steps']==352 and raw['control_AD_calls']==3 and raw['observer_AD_calls']==66,'complete22step initial-funding batch')
    check(all(x['passed'] for x in raw['checks']),'producer prerequisites');check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean resource guard')
    for n in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    check(json.loads(checked(primary['mechanism_verification']).read_text())['stepwise_full_carry_propagation_admitted'],'verified full-carry propagation mechanism')
    proof=json.loads(checked(primary['primal_verification']).read_text());native=json.loads(checked(proof['parent']).read_text());native_spec=json.loads(checked(native['specification']).read_text());canonical=next(c for c in native['cases'] if c['label']=='limited-heating')
    calibration=json.loads(checked(native_spec['spectral_oracle_verification']).read_text());cal=json.loads(checked(calibration['specification']).read_text());solver=dict(np=np,LD=LD);functions(cal['solver_helper'],{'matrix','solve','shear_source'},solver);functions(cal['column_helper'],{'bank_flux'},solver);constants={}
    for node in ast.parse(checked(cal['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),'frozen-EOS','eval'),{},constants)
    transform=json.loads(checked(SPEC['physical_helper_transform']).read_text());text=checked(transform['variant']).read_text()
    for edit in reversed(transform['changes']):check(text.count(edit['variant'])==1,'declared physical-oracle edit');text=text.replace(edit['variant'],edit['original'])
    check(text==checked(transform['original']).read_text(),'all other physical audit equations unchanged')
    physics=dict(np=np,LD=LD,check=check,brentq=brentq,spectral_reference=spectral_reference);functions(transform['variant'],{'audit_pair'},physics)
    base=read(canonical['initial']);normal=read(raw['normalization']);settings=raw['settings'];crit=primary['criteria'];bank_ref=LD(primary['background_reference']);r=(slice(2,4),slice(2,4));h=base['dzt'].astype(LD);width=base['dzw'].astype(LD).copy();width[-1]/=2;wv=base['area_t'][r].astype(LD)[...,None]*width;volume=base['area_t'][r].astype(LD)[...,None]*h;rho=LD(settings['rho_0']);g=LD(settings['grav']);bt=LD(constants['betaT']);bs=LD(constants['betaS']);energy=normal['energy'].astype(LD)
    local=json.loads(checked(primary['retained_baseline_local_verification']).read_text());tail=json.loads(checked(primary['retained_baseline_tail_verification']).read_text());check(local['status']=='verified' and local['two_step_funding_products_admitted'] and tail['status']=='verified' and tail['all_saved_physics_admitted'],'retained ordinary physical trajectory admitted')
    local_raw=json.loads(checked(local['parent']).read_text());tail_raw=json.loads(checked(tail['parent']).read_text());local_row=local_raw['cases'][0];expected_states=[local_row['middle'],local_row['endpoint']]+[x['endpoint'] for x in tail_raw['trajectory']];check(expected_states==primary['retained_states'],'all22states bound to independently verified ordinary pairs')
    baseline=raw['baseline'];check(read(baseline['initial']).keys()==base.keys() and all(np.array_equal(read(baseline['initial'])[n],base[n]) for n in base),'exact baseline input');baseline_metrics=[local['cases'][0]['first_step_physics'],local['cases'][0]['last_step_physics']]+[x['metric'] for x in tail['pairs']];check(len(baseline_metrics)==22,'all22baseline physical metrics reused')
    observed=[];previous=base
    for item,expected_item,saved_features in zip(baseline['states'],expected_states,baseline['step_features'],strict=True):
        current=read(item);expected=read(expected_item);check(current.keys()==expected.keys() and all(np.array_equal(current[n],expected[n]) for n in current),'exact full150field verified baseline state');f=features(previous,current,normal,settings);check(np.allclose(f,read(saved_features)['features'],rtol=1e-12,atol=1e-11),'independent baseline208features');observed.append(f);previous=current
    final=previous;floating={n for n,v in base.items() if np.issubdtype(v.dtype,np.floating)};columns=[];sums=[]
    for index,product in enumerate(raw['streamed_products']):
        check(product['direction']==np.eye(3)[index].tolist(),'three independent original funding directions');initial=read(product['initial_tangent']);check(initial.keys()==floating,'complete floating input tangent')
        for n,v in initial.items():
            expected=np.zeros_like(base[n])
            if n=='research_background_energy':expected[...,index]=float(bank_ref)*base['maskW'][...,index]
            check(np.array_equal(v,expected),'independent analytic funding tangent')
        chain=[]
        for step,item in enumerate(product['steps']):
            tangent=read(item['tangent']);x=read(item['features']);check(tangent.keys()==floating and all(np.isfinite(v).all() and v.shape==base[n].shape for n,v in tangent.items()),'complete finite full-carry tangent');check(np.allclose(x['primal'],observed[step],rtol=1e-10,atol=1e-9) and np.isfinite(x['tangent']).all() and x['tangent'].shape==(208,),'independent observer primal and finite product');chain.append(x['tangent'].astype(LD))
        check(len(chain)==22,'all22tangent steps');columns.append(chain[-1]);sums.append(np.sum(chain,axis=0))
    jac=np.stack(columns,axis=1);total_jac=np.stack(sums,axis=1);count=3
    pe=rho*g*np.sum((-bt*jac[:16].reshape(2,2,4,count)+bs*jac[16:32].reshape(2,2,4,count))*(volume*base['zt'].astype(LD))[...,None],axis=(0,1,2))
    integrated=lambda lo,hi:rho*np.sum(total_jac[lo:hi].reshape(2,2,4,count)*(energy*wv)[...,None],axis=(0,1,2))
    source,heat,total_work=[integrated(lo,hi) for lo,hi in ((92,108),(124,140),(108,124))];remaining=rho*LD('1e-6')*np.sum(jac[32:48].reshape(2,2,4,count)*wv[...,None],axis=(0,1,2));bgwork=rho*bank_ref*np.sum(total_jac[184:200].reshape(2,2,4,count)*wv[...,None],axis=(0,1,2));bgremaining=rho*bank_ref*np.sum(jac[156:172].reshape(2,2,4,count)*wv[...,None],axis=(0,1,2));transport=total_jac[140:156].reshape(2,2,4,count)*(rho*energy*wv)[...,None]
    check(np.all(abs(transport.sum((0,1,2)))<=500*np.finfo(float).eps*np.sum(abs(transport),axis=(0,1,2))),'cumulative physical transport derivative globally conservative');imported=transport[:,:,1].sum((0,1));initial_energy=LD(baseline_metrics[0]['initial_TKE_J']);allocation=np.stack((pe,source,heat,remaining,imported,total_work-bgwork,bgwork,bgremaining))/initial_energy
    depleted=final['research_background_energy'][r].ravel()==0;bound=500*LD(np.finfo(float).eps)*max(1,float(np.max(abs(jac[156:172]))));check(np.all(jac[156:172][depleted]>=-bound),'feasible final depleted-bank tangents')
    def window(metrics):
        names=SPEC['allocation_metrics'];values=[]
        for name in names:values.append(LD(metrics[-1][name]) if name in ('remaining_TKE_J','remaining_background_J') else sum(LD(m[name]) for m in metrics))
        return np.asarray(values,dtype=LD)
    all_pass=True;entries=[]
    for index in range(3):
        for epsilon in primary['FD_scales']:
            endpoints={};windows={}
            for sign in (-1,1):
                row=next(v for v in raw['FD_trajectories'] if v['direction']==index and v['epsilon']==epsilon and v['sign']==sign);a=read(row['initial']);controls=np.ones(3)+sign*epsilon*np.eye(3)[index];check(np.array_equal(row['controls'],controls),'ordinary controls');check(a.keys()==base.keys() and all(np.array_equal(a[n],base[n]) for n in base if n!='research_background_energy'),'only declared funding input differs');expected=float(bank_ref)*np.broadcast_to(np.r_[controls,0.],a['research_background_energy'].shape)*a['maskW'];check(np.array_equal(a['research_background_energy'],expected),'independent initial funding map');metrics=[]
                for step,item in enumerate(row['states']):
                    b=read(item);trial=dict(label='limited-history',background_pattern=a['research_background_energy'][2,2].tolist(),surface_temperature_flux=float(a['forc_temp_surface'][2,2]));metric=physics['audit_pair'](a,b,settings,trial,primary['physical_criteria'],solver,constants);check(metric['active_background_interfaces']==[2]*4,'same unique active interface');metrics.append(metric);result['physical_pairs']+=1;f=features(a,b,normal,settings);a=b
                check(len(metrics)==22 and np.allclose(f,read(row['features'])['features'],rtol=1e-12,atol=1e-11),'all22ordinary pairs and independent final208observer');endpoints[sign]=f;windows[sign]=window(metrics)
            fd=(endpoints[1]-endpoints[-1])/(2*LD(epsilon));allocation_fd=(windows[1]-windows[-1])/(2*LD(epsilon)*initial_energy);errors=[float(np.linalg.norm(fd[lo:hi]-jac[lo:hi,index])) for _,lo,hi in primary['feature_groups']];norms=[float(np.linalg.norm(jac[lo:hi,index])) for _,lo,hi in primary['feature_groups']];passed=[x<=crit['FD_absolute']+crit['FD_relative']*n for x,n in zip(errors,norms)];allocation_error=abs(allocation_fd-allocation[:,index]);allocation_pass=allocation_error<=LD(str(crit['FD_absolute']))+LD(str(crit['FD_relative']))*abs(allocation[:,index]);all_pass=all_pass and all(passed) and bool(np.all(allocation_pass));entries.append(dict(direction=index,epsilon=epsilon,feature_groups_pass=passed,feature_group_errors=errors,allocation_pass=allocation_pass.tolist(),allocation_errors_per_initial_physical_bank=allocation_error.astype(float).tolist()))
    check(result['physical_pairs']==264,'all264new physical pairs');result.update(status='verified',forward_original_funding_products_admitted=bool(all_pass),FD=entries,feature_group_checks=90,cumulative_allocation_checks=48,reused_physical_pairs=22,total_ordinary_physical_pairs=286,baseline_cumulative_allocation_J=window(baseline_metrics).astype(float).tolist(),cumulative_allocation_Jacobian_per_initial_physical_bank=allocation.astype(float).tolist(),baseline_energy_residual_J=sum(m['energy_residual_J'] for m in baseline_metrics),decision='Admit forward22step initial-funding products and cumulative physical allocations only if all original gates pass. Complete22step checkpoint contraction remains required.' if all_pass else 'Retain full-history product failure. Do not run reverse or extend horizon until localized.')
try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,scope='Full22step309.375s initial-funding derivative,208final features and8whole-window allocations. No temporal-convergence/finite-design/hour/global adoption claim.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','forward_original_funding_products_admitted','physical_pairs','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
