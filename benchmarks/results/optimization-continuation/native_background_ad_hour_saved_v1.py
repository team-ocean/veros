"""Independent exact-hour native physical/background product reconstruction."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from native_wbank_spectral_audit_v1 import spectral_reference
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parent
SP=ROOT/'native-background-ad-hour-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=ROOT/'native-background-ad-hour-saved-v1.json'
assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,physical_pairs_checked=0,new_model_steps=0,AD_calls=0,FD=[])


def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def check(value,name):
    result['checks']+=1;assert bool(value),name


def functions(item,names,scope):
    p=checked(item);nodes=[n for n in ast.walk(ast.parse(p.read_text())) if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


def features(state):
    t=int(state['tau']);old=int(state['taum1']);r=(slice(2,4),slice(2,4));sl=(*r,slice(None),t)
    nmid=(state['Nsqr'][2:4,2:4,:,old].astype(LD)+state['Nsqr'][2:4,2:4,:,t].astype(LD))/2
    gamma=LD(settings['c_eps'])*np.sqrt(nmid/2)
    mean=state['tke_diss'][r].astype(LD)/gamma
    k=state['kappaM'][r].astype(LD);h=state['dzt'].astype(LD)
    width=state['dzw'].astype(LD).copy();width[-1]/=2
    imported=np.zeros_like(mean)
    for i in range(3):
        flux=LD(settings['alpha_tke'])*(k[...,i]+k[...,i+1])*(mean[...,i+1]-mean[...,i])/(2*h[i+1])
        imported[...,i]+=flux/width[i];imported[...,i+1]-=flux/width[i+1]
    dt=LD(settings['dt_tracer'])
    return np.concatenate((state['temp'][sl].astype(LD).ravel(),(state['salt'][sl].astype(LD)-35).ravel(),
        (state['tke'][sl].astype(LD)/LD('1e-6')).ravel(),(state['kappaH'][r][...,:-1].astype(LD)/coefficient_reference[...,:-1]).ravel(),
        state['u'][sl].astype(LD).ravel(),state['v'][sl].astype(LD).ravel(),
        (dt*state['K_diss_v'][r].astype(LD)/energy_reference).ravel(),(dt*state['P_diss_v'][r].astype(LD)/energy_reference).ravel(),
        (dt*state['tke_diss'][r].astype(LD)/energy_reference).ravel(),(dt*imported/energy_reference).ravel(),
        (state['research_background_energy'][r].astype(LD)/background_reference).ravel(),
        (state['research_background_kappa'][r][...,:-1].astype(LD)/LD('2e-5')).ravel(),
        (dt*state['research_background_work'][r].astype(LD)/background_reference).ravel(),
        state['research_background_factor'][r].astype(LD).ravel(),
        (state['research_boundary_pe_flux'][r].astype(LD)/boundary_reference).ravel())).astype(float)


def observer_product(state,tangent):
    t=int(state['tau']);old=int(state['taum1']);r=(slice(2,4),slice(2,4));sl=(*r,slice(None),t)
    check(np.all(tangent['dzt']==0) and np.all(tangent['dzw']==0),'fixed observer geometry direction')
    nmid=(state['Nsqr'][2:4,2:4,:,old].astype(LD)+state['Nsqr'][2:4,2:4,:,t].astype(LD))/2
    dnmid=(tangent['Nsqr'][2:4,2:4,:,old].astype(LD)+tangent['Nsqr'][2:4,2:4,:,t].astype(LD))/2
    gamma=LD(settings['c_eps'])*np.sqrt(nmid/2)
    mean=state['tke_diss'][r].astype(LD)/gamma
    dmean=tangent['tke_diss'][r].astype(LD)/gamma-mean*dnmid/(2*nmid)
    k=state['kappaM'][r].astype(LD);dk=tangent['kappaM'][r].astype(LD)
    h=state['dzt'].astype(LD);width=state['dzw'].astype(LD).copy();width[-1]/=2
    derivative=np.zeros_like(mean)
    for i in range(3):
        dflux=LD(settings['alpha_tke'])*((dk[...,i]+dk[...,i+1])*(mean[...,i+1]-mean[...,i])+(k[...,i]+k[...,i+1])*(dmean[...,i+1]-dmean[...,i]))/(2*h[i+1])
        derivative[...,i]+=dflux/width[i];derivative[...,i+1]-=dflux/width[i+1]
    dt=LD(settings['dt_tracer'])
    return np.concatenate((tangent['temp'][sl].astype(LD).ravel(),tangent['salt'][sl].astype(LD).ravel(),
        (tangent['tke'][sl].astype(LD)/LD('1e-6')).ravel(),(tangent['kappaH'][r][...,:-1].astype(LD)/coefficient_reference[...,:-1]).ravel(),
        tangent['u'][sl].astype(LD).ravel(),tangent['v'][sl].astype(LD).ravel(),
        (dt*tangent['K_diss_v'][r].astype(LD)/energy_reference).ravel(),(dt*tangent['P_diss_v'][r].astype(LD)/energy_reference).ravel(),
        (dt*tangent['tke_diss'][r].astype(LD)/energy_reference).ravel(),(dt*derivative/energy_reference).ravel(),
        (tangent['research_background_energy'][r].astype(LD)/background_reference).ravel(),
        (tangent['research_background_kappa'][r][...,:-1].astype(LD)/LD('2e-5')).ravel(),
        (dt*tangent['research_background_work'][r].astype(LD)/background_reference).ravel(),
        tangent['research_background_factor'][r].astype(LD).ravel(),
        (tangent['research_boundary_pe_flux'][r].astype(LD)/boundary_reference).ravel())).astype(float)


def allocation_derivatives(initial,final,jacobian,settings,constants):
    rho,g,bt,bs=(LD(settings['rho_0']),LD(settings['grav']),LD(constants['betaT']),LD(constants['betaS']))
    h=initial['dzt'].astype(LD);width=initial['dzw'].astype(LD).copy();width[-1]/=2
    volume=initial['area_t'][2:4,2:4,None].astype(LD)*h;wvolume=initial['area_t'][2:4,2:4,None].astype(LD)*width
    t0,t1=int(initial['tau']),int(final['tau']);temp0=initial['temp'][2:4,2:4,:,t0].astype(LD)
    dt0=np.zeros((2,2,4,4),dtype=LD);dt0[...,1]=temp0-np.sum(temp0*h,axis=-1,keepdims=True)/np.sum(h)
    jt=jacobian[:16].reshape(2,2,4,4).astype(LD);js=jacobian[16:32].reshape(2,2,4,4).astype(LD);je=LD('1e-6')*jacobian[32:48].reshape(2,2,4,4).astype(LD)
    pe=g*LD(constants['rho0'])*np.sum((-bt*(jt-dt0)+bs*js)*(volume*initial['zt'].astype(LD))[...,None],axis=(0,1,2))
    bank=rho*np.sum(initial['tke'][2:4,2:4,:,t0].astype(LD)*wvolume)
    e0=np.array([bank,0,0,0],dtype=LD);e1=rho*np.sum(je*wvolume[...,None],axis=(0,1,2))
    bg0=np.zeros(4,dtype=LD);bg0[3]=rho*np.sum(initial['research_background_energy'][2:4,2:4].astype(LD)*wvolume)
    bg1=rho*background_reference*np.sum(jacobian[156:172].reshape(2,2,4,4).astype(LD)*wvolume[...,None],axis=(0,1,2));bgwork=bg0-bg1
    ke0=np.zeros(4,dtype=LD);ke1=np.zeros(4,dtype=LD)
    for name,grid,lo,hi in (('u','U',60,76),('v','V',76,92)):
        weight=initial['area_'+name][2:4,2:4,None].astype(LD)*h*initial['mask'+grid][2:4,2:4]
        old=initial[name][2:4,2:4,:,t0].astype(LD);new=final[name][2:4,2:4,:,t1].astype(LD)
        if name=='u':ke0[2]=rho*np.sum(old**2*weight)
        ke1+=rho*np.sum(new[...,None]*jacobian[lo:hi].reshape(2,2,4,4).astype(LD)*weight[...,None],axis=(0,1,2))
    source=ke0-ke1;physical_work=pe-bgwork;heat=e0+source-physical_work-e1
    return np.stack((pe,source,heat,e1,physical_work,bgwork,bg1))/bank,bank


def dot(first,second):
    check(first.keys()==second.keys(),'complete floating carry contraction schema')
    return float(sum(np.sum(first[n].astype(LD)*second[n].astype(LD),dtype=LD) for n in first))


def run():
    global settings,energy_reference,coefficient_reference,background_reference,boundary_reference
    parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text())
    checked(parent['producer']);check(parent['producer']==primary['producer'],'frozen producer identity')
    check(parent['status']=='measured' and parent['stage']=='complete','complete full-hour response')
    check(parent['canonical_steps']==256 and parent['timestep_JVP_products']==1024 and parent['checkpoint_sweeps']==2
          and parent['ordinary_FD_steps']==4096 and parent['ordinary_FD_responses']==16
          and parent['control_JVP_products']==parent['terminal_JVP_products']==4 and parent['control_VJP_products']==2,'exact full-hour calls')
    guard=json.loads(checked(SPEC['parent_guard']).read_text())
    check('status' not in guard and 'stop_reason' not in guard and guard['resource_budget']['seconds']<=primary['budget']['timeout_seconds'],'clean resource guard')
    for item in primary['native_sources']:checked(item)
    for name in ('policy','primitive','simulation_helper','response_helper','control_family_helper','physical_helper'):checked(primary[name])
    preflight_proof=json.loads(checked(primary['preflight_verification']).read_text())
    check(preflight_proof['status']=='verified','independent one-step product prerequisite')
    preflight=json.loads(checked(preflight_proof['parent']).read_text())
    physics_proof=json.loads(checked(primary['physics_verification']).read_text())
    check(physics_proof['status']=='verified' and physics_proof['temporal_gates']['passed'],'independent temporal physics prerequisite')
    physics_parent=json.loads(checked(physics_proof['parent']).read_text());level=physics_parent['levels'][0]
    rows=[json.loads(line) for line in checked(level['journal']).read_text().splitlines()]
    initial=read(parent['initial']);reference_initial=read(level['initial'])
    check(initial.keys()==reference_initial.keys() and len(initial)==150 and all(np.array_equal(initial[n],reference_initial[n]) for n in initial),'all150zero-control initial fields')
    settings=parent['settings']
    normalization=read(parent['normalization']);local_normal=read(preflight['normalization'])
    check(normalization.keys()==local_normal.keys() and all(np.array_equal(normalization[n],local_normal[n]) for n in normalization),'fixed references inherited from native preflight')
    energy_reference=normalization['energy'].astype(LD);coefficient_reference=normalization['coefficient'].astype(LD)
    background_reference=LD(normalization['background']);boundary_reference=normalization['boundary'].astype(LD)
    check(np.min(energy_reference)>0 and np.min(coefficient_reference)>0 and background_reference>0 and np.min(boundary_reference)>0,'positive fixed observer references')
    check(parent['settings']==level['settings'],'exact physical settings')
    check(all(parent['provenance'][k]==level['provenance'][k] for k in ('runtime','versions','native_extensions','cpu_affinity')),'exact physical runtime')
    for name,digest in level['provenance']['source_sha256'].items():check(ref(ROOT.parents[2]/name)['sha256']==digest,'source '+name)
    final=read(parent['canonical_endpoint']);reference_final=read(level['final'])
    check(final.keys()==reference_final.keys() and all(np.array_equal(final[n],reference_final[n]) for n in final),'all150canonical endpoint fields')
    products=read(parent['native_products']);baseline=features(final)
    check(np.allclose(baseline,products['baseline'],rtol=1e-12,atol=1e-11),'independent physical terminal features')
    check(np.array_equal(products['seed'],np.cos(np.arange(208)+.5)/np.linalg.norm(np.cos(np.arange(208)+.5))),'original full output seed')
    seed=products['seed'];directions=[read(item) for item in parent['initial_directions']]
    hourly_jacobians=[]
    for index,row in enumerate(parent['baseline_tangents']):
        check(row['step']==index+1,'ordered saved full-state tangents')
        saved=read(row['arrays']);state=read(rows[index]['endpoint']);columns=[]
        for control in range(4):
            tangent={n.split('__',1)[1]:v for n,v in saved.items() if n.startswith(f'c{control}__')}
            check(all(np.isfinite(value).all() for value in tangent.values()),'finite complete direction')
            columns.append(observer_product(state,tangent))
        hourly_jacobians.append(np.stack(columns,axis=1))
    check(len(hourly_jacobians)==256,'all256saved observer products')
    jacobian=hourly_jacobians[-1]
    check(np.allclose(jacobian,products['jacobian'],rtol=1e-5,atol=1e-9),'independent terminal observer differentiation')
    reverse_summaries=[]
    for count,key in ((1,'firststep_reverse'),(256,'hour_reverse')):
        reverse=parent[key];gradient=read(reverse['carry_gradient']);endpoint=read(reverse['endpoint'])
        expected=read(rows[count-1]['endpoint'])
        check(endpoint.keys()==expected.keys() and all(np.array_equal(endpoint[n],expected[n]) for n in endpoint),'all150checkpoint endpoint fields')
        check(all(np.isfinite(value).all() for value in gradient.values()),'all complete initial cotangents finite')
        contractions=np.array([dot(gradient,direction) for direction in directions])
        target=seed@hourly_jacobians[count-1]
        check(np.allclose(contractions,reverse['gradient'],rtol=1e-5,atol=1e-9) and np.allclose(contractions,target,rtol=1e-5,atol=1e-9),'independent complete carry adjoint contraction')
        check(np.isclose(reverse['value'],seed@features(endpoint),rtol=1e-10,atol=1e-9),'independent checkpoint scalar')
        stats=reverse['statistics'];expected_stats=primary['checkpoint_counts'][str(count)]
        check(all(stats[n]==v for n,v in expected_stats.items()) and stats['peak_ram_checkpoints']<=16,'correct schedule including reverse primals')
        check(stats['reverse_compiler_options']=={'xla_backend_optimization_level':0},'scoped reverse compilation workaround')
        reverse_summaries.append(dict(steps=count,gradient=reverse['gradient'],independent_contractions=contractions.tolist(),forward_seed_product=target.tolist(),statistics=stats))
    calibration=json.loads(checked(primary['oracle_verification']).read_text());check(calibration['status']=='verified','Radau-calibrated spectral physics oracle');checked(calibration['oracle'])
    cal_spec=json.loads(checked(calibration['specification']).read_text())
    solver=dict(np=np,LD=LD);functions(cal_spec['solver_helper'],{'matrix','solve','shear_source'},solver);functions(cal_spec['column_helper'],{'bank_flux'},solver)
    physics_scope=dict(np=np,LD=LD,check=check,brentq=brentq,spectral_reference=spectral_reference)
    functions(primary['physical_helper'],{'audit_pair'},physics_scope)
    def audit(a,b,settings,pe_bound):
        return physics_scope['audit_pair'](a,b,settings,dict(label='hour-response',surface_temperature_flux=float(a['forc_temp_surface'][2,2])),primary['physical_criteria'],solver,constants)
    constants={}
    eos=cal_spec['eos']
    for node in ast.parse(checked(eos).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),eos['path'],'eval'),{},constants)
    control_scope=dict(np=np,LD=LD,constants=constants,baseline_a=initial,check=check)
    functions(primary['control_family_helper'],{'controlled_family'},control_scope)
    for control,direction in enumerate(directions):
        expected={n:np.zeros_like(value,dtype=LD) for n,value in direction.items()}
        if control==0:expected['tke']=initial['tke'].astype(LD)
        elif control==1:
            h=initial['dzt'].astype(LD);temp=initial['temp'].astype(LD)
            mean=np.sum(temp*h[None,None,:,None],axis=2,keepdims=True)/np.sum(h)
            expected['temp']=(temp-mean)*initial['maskT'][...,None]
            expected['rho']=-LD(constants['betaT'])*LD(constants['rho0'])*expected['temp']
            expected['Hd']=-LD(constants['grav'])*LD(constants['betaT'])*initial['zt'][None,None,:,None].astype(LD)*expected['temp']
            expected['Nsqr']=initial['Nsqr'].astype(LD)
        elif control==2:expected['u']=initial['u'].astype(LD)
        else:expected['research_background_energy']=initial['research_background_energy'].astype(LD)
        for name,value in direction.items():
            tolerance=1e-14 if name=='Nsqr' else 1e-12
            check(np.allclose(value,expected[name],rtol=1e-10,atol=tolerance),'analytic complete initial direction '+name)
    allocation_jacobian,bank=allocation_derivatives(initial,final,jacobian,settings,constants)
    result['allocation_derivative_rows']=['PE_gain','physical_shear','physical_heat','remaining_TKE','physical_work','background_work','remaining_background']
    result['allocation_derivatives_per_initial_bank']=np.asarray(allocation_jacobian,dtype=float).tolist()
    result['derived_allocation_checks']=0
    bounds=tuple((lo,hi) for _,lo,hi in primary['feature_groups']);first_intermediate_failure=None;all_final_pass=True
    for sample in parent['FD']:
        pairs=[];response_allocations=[]
        for response in sample['responses']:
            trajectory=[json.loads(line) for line in checked(response['journal']).read_text().splitlines()]
            check(len(trajectory)==256,'complete ordinary FD journal')
            a=read(response['initial']);last=response['initial'];observations=[]
            check(a.keys()==initial.keys() and all(np.isfinite(v).all() for v in a.values()),'complete finite controlled initial state')
            for name in ('dzt','dzw','zt','zw','area_t','maskT','maskU','maskV','maskW','kbot'):
                check(np.array_equal(a[name],initial[name]),'fixed controlled geometry '+name)
            control_scope['controlled_family'](a,np.eye(4)[sample['control']]*sample['epsilon']*response['sign'])
            sums=np.zeros(5,dtype=LD)
            for index,row in enumerate(trajectory):
                check(row['step']==index+1 and row['input']==last,'exact ordinary FD chain')
                b=read(row['endpoint'])
                check(a.keys()==b.keys() and all(a[n].shape==b[n].shape and np.isfinite(b[n]).all() for n in a),'full finite native carry')
                check(float(b['time'])==(index+1)*14.0625 and int(b['itt'])==index+1 and int(b['tau'])==int(a['taup1'])
                      and int(b['taum1'])==int(a['tau']) and int(b['carry_failure_code'])==0,'clocks/slots/status')
                physical=audit(a,b,parent['settings'],primary['PE_recovery_bound_J'])
                sums+=np.array([physical['PE_change_J']-physical['boundary_PE_input_J'],physical['physical_shear_J'],physical['heat_J'],physical['physical_work_J'],physical['background_work_J']],dtype=LD)
                for n,v in row['physical'].items():
                    if isinstance(v,(int,float)):check(np.allclose(v,physical[n],rtol=1e-12,atol=1e-6),'independent FD physical '+n)
                    else:check(v==physical[n],'independent branch/metadata '+n)
                observations.append(features(b));result['physical_pairs_checked']+=1
                last=row['endpoint'];a=b
            check(last==response['endpoint'],'exact ordinary FD terminal state')
            check(np.allclose(observations[-1],response['features'],rtol=1e-12,atol=1e-11),'independent FD terminal observer')
            pairs.append(np.stack(observations))
            response_allocations.append(np.array([sums[0],sums[1],sums[2],physical['remaining_TKE_J'],sums[3],sums[4],physical['remaining_background_J']],dtype=LD)/bank)
        epsilon=sample['epsilon'];control=sample['control']
        fd=(pairs[0]-pairs[1])/(2*epsilon);metrics=[]
        for index in range(256):
            errors=[float(np.linalg.norm(fd[index,a:b]-hourly_jacobians[index][a:b,control])) for a,b in bounds]
            norms=[float(np.linalg.norm(hourly_jacobians[index][a:b,control])) for a,b in bounds]
            passed=[e<=1e-8+.002*n for e,n in zip(errors,norms)]
            if not all(passed) and first_intermediate_failure is None:first_intermediate_failure=dict(step=index+1,control=control,epsilon=epsilon,errors=errors,norms=norms)
            metrics.append(dict(step=index+1,errors=errors,norms=norms,groups_pass=passed))
        check(metrics[-1]['groups_pass']==sample['groups_pass'],'independent final numeric decisions agree')
        all_final_pass=all_final_pass and all(metrics[-1]['groups_pass'])
        allocation_fd=(response_allocations[0]-response_allocations[1])/(2*LD(epsilon))
        allocation_error=np.abs(allocation_fd-allocation_jacobian[:,control])
        allocation_pass=allocation_error<=LD('1e-8')+LD('.002')*abs(allocation_jacobian[:,control])
        all_final_pass=all_final_pass and bool(np.all(allocation_pass))
        for i in range(7):
            result['derived_allocation_checks']+=1
        result['FD'].append(dict(control=control,epsilon=epsilon,final=metrics[-1],daily=metrics,allocation_FD_per_initial_bank=np.asarray(allocation_fd,dtype=float).tolist(),allocation_absolute_errors_per_initial_bank=np.asarray(allocation_error,dtype=float).tolist(),allocation_pass=allocation_pass.tolist()))
    check(result['physical_pairs_checked']==4096,'all4096ordinary physical FDpairs')
    check(len(result['FD'])==8 and {(r['control'],r['epsilon']) for r in result['FD']}=={(i,e) for i in range(4) for e in (1e-3,3e-4)},'both original scales and controls')
    total=parent['canonical_steps']+parent['timestep_JVP_products']+parent['ordinary_FD_steps']+sum(sum(r['statistics'][n] for n in ('forward_steps','recomputed_steps','reverse_steps')) for r in reverse_summaries)
    check(total==parent['timestep_or_product_evaluations']==primary['budget']['maximum_timestep_or_product_evaluations']==6527,'authoritative total including reverse primals')
    check(result['derived_allocation_checks']==56,'all derived allocations')
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
                  complete_hour_derivative_gate_passes=bool(all_final_pass),reverse_checks=reverse_summaries,first_intermediate_group_failure=first_intermediate_failure,
                  canonical_replay_scope='All150initial/canonical/checkpoint endpoint fields verified from raw arrays. Per-step canonical replay is a frozen-source audited runtime monitor against the independently verified ordinary trajectory.',
                  scope='Four fixed-pattern initial logcontrols and208terminal physical/background features over the exact256step native V6finite-bank hour. Fixed positive-reference coefficient/transfer scales. Source/work/heat/import blocks are terminal-step values; cumulative physical/background allocations use exact endpoint energy budgets. Original scales/tolerances retained; intermediate groups auxiliary. No cumulative per-interface import, useful finite update, signed/nonlinear/global adoption claim.',
                  decision=('Complete-hour derivative gate passes.' if all_final_pass else 'Complete-hour derivative gate fails at the original scales/tolerances; independent verification confirms the failure. No useful finite update admitted.'))


try:
    run()
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2,default=lambda value:value.item())+'\n')
print(json.dumps({k:result.get(k) for k in ('status','physical_pairs_checked','seconds','error')}),flush=True)

if result['status']!='verified':raise SystemExit(1)
