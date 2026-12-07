"""Independent implicit linearization of the saved native background limiter."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from scipy.optimize import brentq

B=Path(__file__).resolve().parent
SP=B/(sys.argv[1] if len(sys.argv)>1 else 'background-limiter-products-saved-v1-specification.json')
SPEC=json.loads(SP.read_text());OUT=B/SPEC['output_name'];assert not OUT.exists()
START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,cases=[],ordinary_evaluations_checked=0,new_native_steps=0,AD_calls=0)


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
    check(len(nodes)==len(names),'independent frozen functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


def oracle(a,b,settings,z,bank_reference,solver,constants):
    t0=int(a['tau']);dt=LD(settings['dt_mom']);g=LD(settings['grav']);bt=LD(constants['betaT']);bs=LD(constants['betaS'])
    blocks=[[] for _ in range(6)];jacblocks=[[] for _ in range(6)];branches=[]
    for i in range(2,4):
        for j in range(2,4):
            h,d=(a[n].astype(LD) for n in ('dzt','dzw'))
            old_t=a['temp'][i,j,:,t0].astype(LD);old_s=a['salt'][i,j,:,t0].astype(LD);old_n=a['Nsqr'][i,j,:,t0].astype(LD)
            available=a['research_background_energy'][i,j].astype(LD)*np.exp(LD(z[0]))
            turbulent=b['kappaM'][i,j].astype(LD)*np.exp(LD(z[1]));flux=LD(a['forc_temp_surface'][i,j])*np.exp(LD(z[2]))
            def values(factor):
                extra=np.r_[LD('2e-5')*LD(factor)*np.ones(3,dtype=LD),LD(0)]
                m=solver['matrix'](turbulent+extra,h,d,dt/2)
                rhs=(2*np.eye(4,dtype=LD)-m)@old_t;rhs[-1]+=dt*flux/h[-1]
                temp=solver['solve'](m,rhs);salt=solver['solve'](m,(2*np.eye(4,dtype=LD)-m)@old_s)
                n=g*(bt*np.diff(temp)-bs*np.diff(salt))/d[:-1];n=np.r_[n,n[-1]]
                nmid=.5*(old_n+n);debit=dt*extra*nmid
                return m,temp,salt,n,nmid,extra,debit
            full=values(1.)[-1]
            ample=bool(np.all(full[:-1]<=available[:-1]))
            factor=LD(1) if ample else LD(brentq(lambda f:float(np.max(values(f)[-1][:-1]-available[:-1])),0.,1.,xtol=1e-15,rtol=1e-14))
            m,temp,salt,n,nmid,extra,debit=values(factor)
            active=int(np.argmax(debit[:-1]-available[:-1]))
            if not ample:check(0<factor<1 and active==2,'strictly active interface2 retained')
            else:check(factor==1,'ample branch retained')
            check(np.all(n>0) and np.all(available-debit>=-500*LD(np.finfo(float).eps)*np.maximum(available,debit)),'stable feasible independent ordinary root')
            def partial(dk,df):
                dm=solver['matrix'](dk,h,d,dt/2)-np.eye(4,dtype=LD)
                rhs=-dm@(temp+old_t);rhs[-1]+=dt*df/h[-1]
                tt=solver['solve'](m,rhs);ss=solver['solve'](m,-dm@(salt+old_s))
                nn=g*(bt*np.diff(tt)-bs*np.diff(ss))/d[:-1];nn=np.r_[nn,nn[-1]]
                return tt,ss,nn
            dk_df=np.r_[np.full(3,LD('2e-5')),LD(0)]
            tf,sf,nf=partial(dk_df,LD(0));debit_f=dt*(dk_df*nmid+extra*.5*nf)
            deriv=[]
            for control in range(3):
                direct_t,direct_s,direct_n=partial(turbulent if control==1 else np.zeros(4,dtype=LD),flux if control==2 else LD(0))
                d_bank=available if control==0 else np.zeros(4,dtype=LD)
                direct_debit=dt*extra*.5*direct_n
                df=LD(0) if ample else (d_bank[active]-direct_debit[active])/debit_f[active]
                d_temp=direct_t+tf*df;d_salt=direct_s+sf*df;d_n=direct_n+nf*df
                d_debit=direct_debit+debit_f*df;d_remaining=d_bank-d_debit
                deriv.append((df,d_temp,d_salt,d_n/old_n,d_debit/LD(bank_reference),d_remaining/LD(bank_reference)))
            vals=(factor,temp,salt-35,n/old_n,debit/LD(bank_reference),(available-debit)/LD(bank_reference))
            for k,v in enumerate(vals):
                blocks[k].append(v);jacblocks[k].append(np.stack([p[k] for p in deriv],axis=-1))
            branches.append('ample' if ample else 'active2')
    observed=np.concatenate([np.asarray(v,dtype=LD).ravel() for v in blocks])
    jac=np.concatenate([np.asarray(v,dtype=LD).reshape(-1,3) for v in jacblocks],axis=0)
    return observed,jac,branches


def run():
    checked(SPEC['producer']);parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text());checked(parent['producer']);checked(primary['policy'])
    check(parent['status']=='measured' and parent['stage']=='complete' and parent['operator_evaluations']==68 and parent['AD_calls']==16 and parent['new_model_steps']==0,'complete bounded products')
    guard=json.loads(checked(SPEC['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean product guard')
    prior=json.loads(checked(primary['prerequisite']).read_text());check(prior['status']=='verified' and prior['concurrent_bank_primal_admitted'],'verified concurrent states')
    native=json.loads(checked(prior['parent']).read_text());native_spec=json.loads(checked(native['specification']).read_text())
    calproof=json.loads(checked(native_spec['spectral_oracle_verification']).read_text());cal=json.loads(checked(calproof['specification']).read_text())
    solver=dict(np=np,LD=LD);functions(cal['solver_helper'],{'matrix','solve'},solver)
    constants={}
    for node in ast.parse(checked(cal['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),cal['eos']['path'],'eval'),{},constants)
    crit=primary['criteria'];groups=primary['feature_groups']
    all_pass=True
    for case in parent['cases']:
        saved=read(case['arrays']);a,b=read(case['initial']),read(case['endpoint'])
        original=next(c for c in native['cases'] if c['label']==case['label']);check(case['initial']==original['initial'] and case['endpoint']==original['endpoint'],'exact saved physical case')
        baseline,oracle_jac,branch=oracle(a,b,parent['settings'],np.zeros(3),original['background_specific_energy'],solver,constants)
        check(np.allclose(saved['baseline'],baseline,rtol=crit['primal_rtol'],atol=crit['primal_atol']),'independent dense baseline features')
        result['ordinary_evaluations_checked']+=1
        jac=saved['jacobian'].astype(LD);check(jac.shape==(84,3) and np.isfinite(jac).all(),'finite operator Jacobian')
        analytic=[]
        for control in range(3):
            errors=[float(np.linalg.norm(jac[lo:hi,control]-oracle_jac[lo:hi,control])) for _,lo,hi in groups]
            norms=[float(np.linalg.norm(oracle_jac[lo:hi,control])) for _,lo,hi in groups]
            passed=[e<=crit['FD_absolute']+crit['FD_relative']*n for e,n in zip(errors,norms)]
            analytic.append(dict(control=control,errors=errors,norms=norms,groups_pass=passed));all_pass=all_pass and all(passed)
        transpose=saved['seed'].astype(LD)@jac;independent_transpose=saved['seed'].astype(LD)@oracle_jac
        check(np.allclose(saved['gradient'],transpose,rtol=crit['transpose_rtol'],atol=crit['transpose_atol']),'operator transpose consistency')
        reverse_pass=bool(np.allclose(saved['gradient'],independent_transpose,rtol=crit['transpose_rtol'],atol=crit['transpose_atol']));all_pass=all_pass and reverse_pass
        values={}
        for controls,features in zip(saved['controls'],saved['FD_features'],strict=True):
            observed,_,new_branch=oracle(a,b,parent['settings'],controls,original['background_specific_energy'],solver,constants)
            check(new_branch==branch,'same smooth branch for ordinary perturbation')
            check(np.allclose(features,observed,rtol=crit['primal_rtol'],atol=crit['primal_atol']),'independent ordinary controlled features')
            values[tuple(controls)]=features.astype(LD);result['ordinary_evaluations_checked']+=1
        numeric=[]
        for control in range(3):
            for epsilon in primary['FD_scales']:
                z=np.eye(3)[control]*epsilon;fd=(values[tuple(z)]-values[tuple(-z)])/(2*LD(epsilon))
                errors=[float(np.linalg.norm(fd[lo:hi]-jac[lo:hi,control])) for _,lo,hi in groups];norms=[float(np.linalg.norm(jac[lo:hi,control])) for _,lo,hi in groups]
                passed=[e<=crit['FD_absolute']+crit['FD_relative']*n for e,n in zip(errors,norms)];all_pass=all_pass and all(passed)
                numeric.append(dict(control=control,epsilon=epsilon,errors=errors,norms=norms,groups_pass=passed))
        result['cases'].append(dict(label=case['label'],analytic=analytic,FD=numeric,independent_transpose_passes=reverse_pass,
            transpose_absolute_error=float(np.max(abs(saved['gradient']-transpose))),independent_transpose_absolute_error=float(np.max(abs(saved['gradient']-independent_transpose))),
            actual_factor_log_bank_derivative=jac[:4,0].astype(float).tolist(),independent_factor_log_bank_derivative=oracle_jac[:4,0].astype(float).tolist(),
            analytic_jacobian=oracle_jac.astype(float).tolist()))
    check(result['ordinary_evaluations_checked']==52,'all independent ordinary calculations')
    result.update(status='verified',limiter_products_admitted=bool(all_pass),feature_group_FD_checks=144,analytic_group_checks=72)


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,
        scope='Actual background suboperator on four saved concurrent cases,84features and3controls. Strictly active and ample branches only; frozen physical diffusivity is an input, not the coupled native root or full timestep. No boundary or global derivative claim.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','limiter_products_admitted','ordinary_evaluations_checked','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
