"""Independently verify saved hourly boundary states and strict-side products."""

import ast
import hashlib
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[2]
SPEC_PATH=ROOT/'native-finite-energy-boundary-verification-v1-specification.json'
OUTPUT=ROOT/'native-finite-energy-boundary-verification-v1.json'
LD=np.longdouble


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])['sha256']==item['sha256'],item['path']
    return Path(item['path'])


def load(item):
    with np.load(checked(item)) as archive:
        return {name:archive[name] for name in archive.files}


def bits(left,right):
    return left.shape==right.shape and left.dtype==right.dtype and left.tobytes()==right.tobytes()


def main():
    assert not OUTPUT.exists()
    started=time.perf_counter()
    result=dict(status='running',producer=ref(__file__),specification=ref(SPEC_PATH),checks=[],ordinary=[],products=[],
        model_calls=0,native_kernel_calls=0,AD_calls=0,GPU_calls=0,physical_transition_claim=False)
    def save():
        result['seconds']=time.perf_counter()-started
        OUTPUT.write_text(json.dumps(result,indent=2)+'\n')
    def require(name,passed,detail=None):
        result['checks'].append(dict(name=name,passed=bool(passed),detail=detail))
        assert passed,name
    def close(name,left,right,rtol=1e-10,atol=1e-12):
        left,right=np.asarray(left),np.asarray(right)
        require(name,np.allclose(left,right,rtol=rtol,atol=atol),dict(maximum_absolute_difference=float(np.max(abs(left-right))),rtol=rtol,atol=atol))
    save()
    try:
        spec=json.loads(SPEC_PATH.read_text())
        for item in spec['bound_inputs']:checked(item)
        report=json.loads(checked(spec['report']).read_text())
        guard=json.loads(checked(spec['campaign_guard']).read_text())
        campaign=json.loads(checked(report['specification']).read_text())
        original=json.loads(checked(campaign['original_primal']).read_text())
        prediction=json.loads(checked(campaign['saved_prediction']).read_text())
        temporal=json.loads(checked(spec['temporal']).read_text())
        require('completed guarded campaign',report['status']=='measured_pending_independent_saved_verification' and report['stage']=='complete' and 'stop_reason' not in guard)
        require('declared counts',report['ordinary_steps']==12 and report['native_evaluations']==16 and report['AD_calls']==4 and report['maximum_column_TS_pairs']==3360)
        require('all recorded prerequisites',all(check['passed'] for check in report['checks']))
        require('ordinary admission precedes AD',report['four_ordinary_branch_and_physical_gates_passed'] and report['all_ordinary_physical_and_strict_branch_checks_passed'])
        for key in campaign['runtime_identity_keys']:
            require('original runtime '+key,report['provenance'][key]==original['provenance'][key])
        with zipfile.ZipFile(report['provenance']['source_snapshot']) as archive:
            for name,digest in report['provenance']['source_sha256'].items():
                require('archived source '+name,hashlib.sha256(archive.read(name)).hexdigest()==digest)
            for name in campaign['critical_numerical_sources']:
                require('unchanged numerical source '+name,ref(REPO/name)['sha256']==report['provenance']['source_sha256'][name]==original['provenance']['source_sha256'][name])
        require('same research policy',report['policy']['helper']==original['policy'] and report['policy']['transport_diffusivity']==0 and report['policy']['root_iterations']==48 and report['policy']['feasible_margin']==1e-10)
        parent=next(row for row in original['runs'] if row['label']=='limited-1')
        amplitude_two=next(row for row in original['runs'] if row['label']=='shear_powered-1')
        require('unchanged settings',report['settings']==parent['settings'])
        initial,unit=load(parent['initial']),load(amplitude_two['initial'])
        actual_initial=load(report['original_initial'])
        require('complete initial schema',set(initial)==set(actual_initial))
        for name in initial:require('initial bytes '+name,bits(initial[name],actual_initial[name]))
        settings=report['settings']
        require('one-hour scope retained',settings['dt_mom']==settings['dt_tracer']==3600 and temporal['temporal_gates']['hourly_comparison']['PE_gain_J']>.6)
        definitions=[node for node in ast.parse(checked(campaign['independent_audit']).read_text()).body
            if isinstance(node,ast.FunctionDef) and node.name in {'solve','matrix','feature','shear_source','audit'}]
        require('pure independent physical audit definitions',len(definitions)==5)
        constants={}
        for node in ast.parse(checked(campaign['linear_eos']).read_text()).body:
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
                constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),'linear_eq.py','eval'),{},constants)
        BT,BS,RHO_EOS=(LD(constants[name]) for name in ('betaT','betaS','rho0'))
        DT,RHO,GRAV=(LD(settings[name]) for name in ('dt_mom','rho_0','grav'))
        namespace=dict(np=np,LD=LD,brentq=brentq,settings=settings,constants=constants,BT=BT,BS=BS,RHO_EOS=RHO_EOS,DT=DT,RHO=RHO,GRAV=GRAV,checked=checked)
        exec(compile(ast.fix_missing_locations(ast.Module(body=definitions,type_ignores=[])),str(campaign['independent_audit']['path']),'exec'),namespace)
        audit,solve,matrix,source=(namespace[name] for name in ('audit','solve','matrix','shear_source'))
        groups=campaign['feature_groups']
        points={row['label']:row for row in campaign['four_points']}
        ordinary={}
        expected_labels=[row['label'] for row in campaign['four_points']]+[
            f"{row['label']}-FD-{epsilon}-{sign}" for row in campaign['outer_points'] for epsilon in (.001,.0003) for sign in (1,-1)]
        require('exact twelve ordinary evaluation order',[row['label'] for row in report['evaluations']]==expected_labels)
        for row in report['evaluations']:
            label=row['label']
            a,b=load(row['initial']),load(row['endpoint'])
            require(label+' full schema',set(a)==set(b)==set(initial))
            for name in a:
                if name!='u':require(label+' unchanged input bytes '+name,bits(a[name],initial[name]))
            close(label+' prescribed complete velocity history',a['u'],unit['u']/2*row['amplitude'],rtol=1e-14,atol=1e-15)
            if label in points:
                require(label+' frozen amplitude',row['amplitude']==points[label]['amplitude'] and row['expected_funded']==points[label]['funded'])
            else:
                point=points[row['base_label']]
                require(label+' original log FD scale',row['epsilon'] in (.001,.0003) and row['sign'] in (1,-1) and row['log_control']==row['sign']*row['epsilon'])
                close(label+' log control amplitude',row['amplitude'],point['amplitude']*np.exp(row['log_control']),rtol=0,atol=0)
            require(label+' time phase',int(a['itt'])==0 and int(b['itt'])==1 and float(a['time'])==0 and float(b['time'])==3600 and int(b['taum1'])==int(a['tau']))
            for name,value in b.items():require(label+' finite complete field '+name,np.isfinite(value).all())
            values,physical=audit(row['initial'],row['endpoint'],label,strict=not row['expected_funded'])
            projected=load(row['features'])['values']
            close(label+' independent feature projection',values,projected,rtol=1e-12,atol=1e-12)
            funded=row['expected_funded']
            require(label+' actual branch',np.all(values[-4:]==1) if funded else np.all((values[-4:]>0)&(values[-4:]<1)))
            for root in physical['roots']:
                require(label+' independent branch',root['funded']==funded)
                require(label+' vertical interface and gap',root['active_interface']==2 and root['next_interface_gap_normalized']>1000*np.finfo(float).eps)
                if not funded:require(label+' positive root slope',root['active_constraint_logfactor_derivative']>1000*np.finfo(float).eps)
            native_tau=int(b['tau'])
            require(label+' stable full output',np.all(b['Nsqr'][2:-2,2:-2,:-1,native_tau][b['maskW'][2:-2,2:-2,:-1]]>0))
            require(label+' unchanged full old bank',bits(b['tke'][...,int(a['tau'])],a['tke'][...,int(a['tau'])]))
            if label in points:close(label+' frozen predicted factor',values[-4:],points[label]['predicted_factor'],rtol=1e-8,atol=1e-12)
            occupied=b['area_t'][2:-2,2:-2,None].astype(LD)*b['dzt'].astype(LD)*b['maskT'][2:-2,2:-2]
            dT=b['temp'][2:-2,2:-2,:,native_tau].astype(LD)-a['temp'][2:-2,2:-2,:,int(a['tau'])].astype(LD)
            dS=b['salt'][2:-2,2:-2,:,native_tau].astype(LD)-a['salt'][2:-2,2:-2,:,int(a['tau'])].astype(LD)
            pe=GRAV*RHO_EOS*np.sum((-BT*dT+BS*dS)*occupied*b['zt'].astype(LD))
            ke=LD(0)
            for name,grid in (('u','U'),('v','V')):
                before=a[name][2:-2,2:-2,:,int(a['tau'])].astype(LD)
                after=b[name][2:-2,2:-2,:,native_tau].astype(LD)
                volume=b['area_'+name][2:-2,2:-2,None].astype(LD)*b['dzt'].astype(LD)*b['mask'+grid][2:-2,2:-2]
                ke+=RHO/2*np.sum((after-before)*(after+before)*volume)
            width=np.broadcast_to(b['dzw'].astype(LD),b['maskW'].shape).copy();width[...,-1]/=2
            tke=RHO*np.sum((b['area_t'][...,None].astype(LD)*width*b['maskW']*(b['tke'][...,native_tau].astype(LD)-a['tke'][...,int(a['tau'])].astype(LD)))[2:-2,2:-2])
            energy=np.asarray([pe,ke,tke,physical['physical_shear_J'],physical['BE_heat_J'],physical['TKE_heat_J']],dtype=float)
            roots=[]
            for root in physical['roots']:
                value=dict(root)
                if funded:
                    value['tightest_inactive_interface']=value.pop('active_interface')
                    value['tightest_inactive_gap_normalized']=value.pop('next_interface_gap_normalized')
                    value['full_work_logfactor_slope_at_tightest_inactive_interface']=value.pop('active_constraint_logfactor_derivative')
                roots.append(value)
            result['ordinary'].append(dict(label=label,amplitude=row['amplitude'],funded=funded,physical=physical|{'roots':roots},energy_changes_J=energy.tolist(),features=row['features']))
            ordinary[label]=dict(row=row,a=a,b=b,values=projected,physical=physical,energy=energy)
        # Derive the strict-side tangent directly from the conservative systems
        # and implicit scalar constraint. This performs no automatic differentiation.
        product_results={}
        expected_seed=np.cos(np.arange(84)+.5);expected_seed/=np.linalg.norm(expected_seed)
        for point in campaign['outer_points']:
            label=point['label'];data=ordinary[label];a,b=data['a'],data['b']
            tau0,tau1=int(a['tau']),int(b['tau'])
            h,distance=b['dzt'].astype(LD),b['dzw'].astype(LD)
            production=source(b)
            gamma=LD(settings['c_eps'])*b['sqrttke'].astype(LD)/b['mxl'].astype(LD)
            tangent_parts={name:np.zeros((2,2,4),dtype=LD) for name in ('temp','salt','u','v','tke')}
            factor_tangent=np.zeros((2,2),dtype=LD)
            for root in data['physical']['roots']:
                x,y=(index+2 for index in root['column'])
                nominal=b['kappaM'][x,y].astype(LD)/b['Prandtlnumber'][x,y].astype(LD)
                oldT,oldS=(a[name][x,y,:,tau0].astype(LD) for name in ('temp','salt'))
                def state_and_work(logfactor):
                    factor=np.exp(logfactor)
                    m=matrix(nominal*factor,h,distance,DT)
                    T,S=solve(m,oldT),solve(m,oldS)
                    dT,dS=solve(m,T-oldT),solve(m,S-oldS)
                    n=GRAV*RHO_EOS/RHO*(BT*np.diff(T)-BS*np.diff(S))/distance[:-1]
                    dn=GRAV*RHO_EOS/RHO*(BT*np.diff(dT)-BS*np.diff(dS))/distance[:-1]
                    work=DT*nominal[:-1]*factor*n
                    worklog=work+DT*nominal[:-1]*factor*dn
                    return T,S,dT,dS,worklog
                safe=LD(root['independently_rooted_factor'])
                if root['funded']:
                    log_factor_derivative=LD(0)
                else:
                    root_factor=safe/(1-LD('1e-10'))
                    worklog=state_and_work(np.log(root_factor))[-1]
                    active=root['active_interface']
                    log_factor_derivative=2*DT*production[x,y,active]/worklog[active]
                T,S,dT,dS,worklog=state_and_work(np.log(safe))
                ix=(x-2,y-2)
                tangent_parts['temp'][ix]=dT*log_factor_derivative
                tangent_parts['salt'][ix]=dS*log_factor_derivative
                tangent_parts['u'][ix]=b['u'][x,y,:,tau1].astype(LD)
                tangent_parts['v'][ix]=b['v'][x,y,:,tau1].astype(LD)
                dwork=np.zeros(4,dtype=LD);dwork[:-1]=worklog*log_factor_derivative
                tangent_parts['tke'][ix]=(2*DT*production[x,y]-dwork)/(1+DT*gamma[x,y])
                factor_tangent[ix]=safe*log_factor_derivative
            analytic=np.concatenate([tangent_parts[name].ravel()/(LD('1e-6') if name=='tke' else 1) for name in ('temp','salt','u','v')+('tke',)]+[factor_tangent.ravel()])
            jvp_row=next(row for row in report['products'] if row['label']==label and row['kind']=='JVP')
            vjp_row=next(row for row in report['products'] if row['label']==label and row['kind']=='VJP')
            jvp,vjp=load(jvp_row['arrays']),load(vjp_row['arrays'])
            close(label+' JVP primal',jvp['primal'],data['values'],rtol=1e-10,atol=1e-9)
            close(label+' VJP primal',vjp['primal'],data['values'],rtol=1e-10,atol=1e-9)
            require(label+' finite product shape',jvp['tangent'].shape==(84,) and vjp['gradient'].shape==() and np.isfinite(jvp['tangent']).all() and np.isfinite(vjp['gradient']).all())
            require(label+' same saved forward reference',bits(jvp['tangent'],vjp['tangent']))
            require(label+' exact frozen seed',bits(vjp['seed'],expected_seed))
            transpose=expected_seed.astype(LD)@jvp['tangent'].astype(LD)
            close(label+' complete scalar transpose',vjp['gradient'],transpose,rtol=1e-5,atol=1e-9)
            close(label+' independently differentiated root/system VJP',vjp['gradient'],expected_seed.astype(LD)@analytic,rtol=1e-5,atol=1e-9)
            analytic_errors=[]
            for index,(lo,hi) in enumerate(groups):
                error=float(np.linalg.norm(jvp['tangent'][lo:hi].astype(LD)-analytic[lo:hi]))
                norm=float(np.linalg.norm(jvp['tangent'][lo:hi]))
                require(label+f' independent analytic group {index}',error<=1e-8+2e-3*norm,dict(error=error,norm=norm))
                analytic_errors.append(error)
            fd_groups=[]
            for epsilon in (.001,.0003):
                plus=ordinary[f'{label}-FD-{epsilon}-1']['values'].astype(LD)
                minus=ordinary[f'{label}-FD-{epsilon}--1']['values'].astype(LD)
                fd=(plus-minus)/(2*LD(str(epsilon)))
                for index,(lo,hi) in enumerate(groups):
                    error=float(np.linalg.norm(fd[lo:hi]-jvp['tangent'][lo:hi].astype(LD)))
                    norm=float(np.linalg.norm(jvp['tangent'][lo:hi]))
                    require(label+f' FD group {index} at {epsilon}',error<=1e-8+2e-3*norm,dict(error=error,norm=norm))
                    fd_groups.append(dict(epsilon=epsilon,group=index,error=error,norm=norm))
            result['products'].append(dict(label=label,transpose_error=float(abs(vjp['gradient']-transpose)),analytic_tangent=analytic.astype(float).tolist(),analytic_group_errors=analytic_errors,FD_groups=fd_groups))
            product_results[label]=dict(native_jvp=jvp['tangent'],analytic=analytic)
        jumps=[]
        for scale in ('outer','inner'):
            lower,upper=(ordinary[scale+'-'+side] for side in ('limited','funded'))
            norms=[float(np.linalg.norm(upper['values'][lo:hi]-lower['values'][lo:hi])) for lo,hi in groups]
            jumps.append(dict(scale=scale,amplitude_interval=[lower['row']['amplitude'],upper['row']['amplitude']],feature_jump_L2=norms,energy_jump_J=(upper['energy']-lower['energy']).tolist()))
        sides=[]
        for side in ('limited','funded'):
            outer,inner=(ordinary[scale+'-'+side] for scale in ('outer','inner'))
            delta=inner['row']['amplitude']-outer['row']['amplitude']
            quotient=(inner['values']-outer['values'])/delta
            sides.append(dict(side=side,outer_amplitude=outer['row']['amplitude'],inner_amplitude=inner['row']['amplitude'],same_side_finite_quotient=quotient.tolist(),outer_strict_AD_per_unit_amplitude=(product_results['outer-'+side]['native_jvp']/outer['row']['amplitude']).tolist(),energy_finite_quotient_J_per_amplitude=((inner['energy']-outer['energy'])/delta).tolist()))
        require('no crossing point evaluated',all(row['amplitude']!=prediction['critical_amplitude'] for row in report['evaluations']))
        result.update(status='verified',jumps=jumps,one_sided_finite_responses=sides,
            energy_vector_order=['PE_gain','KE_change','TKE_change','physical_shear','BE_heat','TKE_heat'],
            physical_hourly_allocation_adequate=False,original_hourly_PE_excess_initial_bank_fraction=temporal['temporal_gates']['hourly_comparison']['PE_gain_J'],
            boundary_limit_convention=dict(limited_factor='exp(logroot)*(1-1e-10)',funded_factor=1,nominal_relative_safety_gap=1e-10,root_log_bracket_resolution=700/2**48,exact_continuity_certified=False,interpretation='The safety margin leaves an order1e-10 factor gap as an exact limited root approaches unity; finite48-step bracketing adds quantization. Shrinking finite-interval jumps do not remove this convention or resolve its floor.'),
            decision='The frozen four-point crossing and strict-side discrete products pass independent saved physical/root/system and derivative reconstruction. The ordinary jumps shrink across the sampled intervals. They do not establish exact continuity or a unique derivative at the transition. The hourly allocation remains physically temporally inadequate.',
            scope='Preserved3600s homogeneous linear-EOS research map only. Four identical columns share a threshold; the limited branch has one separated vertical active interface per column. Funded columns have no binding consuming inequality. No physical turbulence threshold, refined-map kink, nonlinear-EOS/global closure, production adoption or goal completion follows.')
    except Exception as error:
        result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
    finally:save()
    print(json.dumps(dict(status=result['status'],seconds=result['seconds'],checks=len(result['checks']))))


if __name__=='__main__':main()
