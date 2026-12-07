"""Independent native-stencil, energy and local-order checks for bank transport."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.integrate import solve_ivp

B = Path(__file__).resolve().parent
SP = B/'native-wbank-transport-column-saved-v1-specification.json'
SPEC = json.loads(SP.read_text())
OUT = B/'native-wbank-transport-column-saved-v1.json'
assert not OUT.exists()
START = time.perf_counter()
LD = np.longdouble
result = dict(status='running',checks=0,cases=[],linear_rhs_calls=0,continuous_rhs_calls=0,native_steps=0,AD_calls=0)


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path']) == item,item['path']
    return Path(item['path'])


def check(value,name):
    result['checks'] += 1
    assert bool(value),name


def functions(item,names,scope):
    p = checked(item)
    nodes = [n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes) == len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


def bank_flux(energy,kappa,alpha,h,width):
    flux = alpha*(kappa[1:]+kappa[:-1])*(energy[1:]-energy[:-1])/(2*h[1:])
    tendency = np.zeros(4,dtype=np.result_type(energy,kappa))
    tendency[:-1] += flux/width[:-1]
    tendency[1:] -= flux/width[1:]
    return tendency


def physical_rhs(time,y):
    result['continuous_rhs_calls'] += 1
    assert result['continuous_rhs_calls'] <= SPEC['budget']['maximum_continuous_rhs_calls']
    state = y[:20].reshape(5,4)
    n = settings['grav']*(constants['betaT']*np.diff(state[0])-constants['betaS']*np.diff(state[1]))/d[:-1]
    n = np.r_[n,n[-1]]
    assert np.min(n)>0
    coefficient = settings['c_k']*np.sqrt(2/n)*state[4]
    gamma = settings['c_eps']*np.sqrt(n/2)
    source = np.r_[coefficient[:-1]*sum((np.diff(v)/d[:-1])**2 for v in state[2:4]),0.]
    work = np.r_[coefficient[:-1]*n[:-1],0.]
    derivative = np.zeros_like(state)
    for i in range(4):
        flux = coefficient[:-1]*np.diff(state[i])/d[:-1]
        derivative[i,:-1] += flux/h[:-1]
        derivative[i,1:] -= flux/h[1:]
    derivative[4] = bank_flux(state[4],coefficient,1.,h,width)+source-work-gamma*state[4]
    return np.r_[derivative.ravel(),source,work,gamma*state[4]]


def audit(before,after,aux,alpha,dt,h,d,z,limit,width,area,settings,constants,solver,pe_bound):
    before,after,aux = [np.asarray(v,dtype=LD) for v in (before,after,aux)]
    dt = LD(dt)
    k,nmid,gamma,mean,source,import_rate = aux
    nnew = LD(settings['grav'])*(LD(constants['betaT'])*np.diff(after[0])-LD(constants['betaS'])*np.diff(after[1]))/d[:-1]
    check(np.min(nnew)>0 and np.allclose(after[5],np.r_[nnew,nnew[-1]],rtol=1e-11,atol=1e-14),'stable actual EOS')
    check(np.allclose(nmid,(before[5]+after[5])/2,rtol=1e-12,atol=1e-16),'midpoint native buoyancy')
    a = LD(settings['c_k'])*np.sqrt(2/nmid)
    target = a*mean
    active = np.maximum(k,target)>0
    root = float(np.max(abs(k[active]-target[active])/np.maximum(k[active],target[active]))) if np.any(active) else 0.
    check(root<=1e-10 and np.all(k[~active]==0),'all four mean coefficients, including transport surface link')
    check(np.allclose(gamma,LD(settings['c_eps'])*np.sqrt(nmid/2),rtol=1e-12,atol=0),'physical dissipation rates')
    check(np.min(before[4])>=0 and np.min(mean)>=0 and np.min(after[4])>=0 and np.min(k)>=0,'nonnegative banks without clipping')
    cap = max(float(np.max(np.sqrt(2*before[4]/before[5])/limit)),float(np.max(np.sqrt(2*mean/nmid)/limit)))
    check(cap<1 and np.max(k)<settings['kappaM_max'],'inactive native constitutive caps')
    m = solver['matrix'](k,h,d,dt/2)
    for i in range(4):check(np.allclose(after[i],solver['solve'](m,2*before[i]-m@before[i]),rtol=1e-12,atol=1e-11),'independent native dense CN')
    midpoint = (before[2:4]+after[2:4])/2
    expected_source = np.r_[k[:-1]*np.sum((np.diff(midpoint,axis=1)/d[:-1])**2,axis=0),LD(0)]
    check(np.allclose(source,expected_source,rtol=1e-12,atol=1e-18),'actual midpoint physical shear')
    q = np.stack([bank_flux(v,k,alpha,h,width) for v in np.eye(4,dtype=LD)],axis=1)
    offdiag = q-np.diag(np.diag(q))
    check(np.min(offdiag)>=0 and np.max(abs(width@q))<=500*np.finfo(float).eps*np.sum(abs(width[:,None]*q)),'native W diffusion conserves volume and is Metzler')
    check(np.allclose(import_rate,q@mean,rtol=1e-12,atol=1e-18),'independent native face-flux import')
    loss = gamma+np.r_[a[:-1]*nmid[:-1],LD(0)]
    def linear_rhs(time,y):
        result['linear_rhs_calls'] += 1
        assert result['linear_rhs_calls'] <= SPEC['budget']['maximum_linear_rhs_calls']
        return np.r_[np.asarray(q@y[:4]-loss*y[:4]+source,dtype=float),y[:4]]
    reference = solve_ivp(linear_rhs,(0.,float(dt)),np.r_[before[4],np.zeros(4)].astype(float),method='Radau',rtol=2.5e-13,atol=1e-19)
    check(reference.success and np.allclose(after[4],reference.y[:4,-1],rtol=1e-11,atol=1e-16) and np.allclose(mean,reference.y[4:,-1]/float(dt),rtol=1e-11,atol=1e-16),'independent forced-linear energy endpoint and mean')
    work = np.r_[dt*k[:-1]*nmid[:-1],LD(0)]
    heat = dt*gamma*mean
    balance = before[4]+dt*(source+q@mean)-after[4]-work-heat
    scale = np.max(before[4]+dt*source+dt*np.maximum(q@mean,0))
    bank_error = float(np.max(abs(balance))/scale) if scale>0 else 0.
    check((np.all(balance==0) if scale==0 else bank_error<=500*np.finfo(float).eps),'per-interface transported source/work/heat identity')
    wv,volume = LD(area)*width,LD(area)*h
    rho,g,bt,bs = [LD(v) for v in (settings['rho_0'],settings['grav'],constants['betaT'],constants['betaS'])]
    pe0 = g*rho*np.sum((-bt*(before[0]-LD(constants['theta0']))+bs*(before[1]-LD(constants['S0'])))*volume*z)
    pe = g*rho*np.sum((-bt*(after[0]-before[0])+bs*(after[1]-before[1]))*volume*z)
    dk = rho/2*np.sum((after[2:4]-before[2:4])*(after[2:4]+before[2:4])*volume)
    ke0,ke1 = [rho/2*np.sum(x[2:4]**2*volume) for x in (before,after)]
    e0,e1 = [rho*np.sum(x[4]*wv) for x in (before,after)]
    production_j,work_j,heat_j,transport_j = [rho*np.sum(x*wv) for x in (dt*source,work,heat,dt*q@mean)]
    bound = LD(500)*np.finfo(float).eps*(abs(ke0)+abs(ke1)+abs(pe0)+abs(pe0+pe)+abs(e0)+abs(e1)+abs(production_j)+abs(work_j)+abs(heat_j)+1)
    check(abs(pe-work_j)<=pe_bound and abs(dk+production_j)<=bound and abs(dk+pe+e1-e0+heat_j)<=bound,'complete actual KE PE TKE heat recovery')
    for i in range(2):check(abs(np.sum((after[i]-before[i])*volume))<=LD('1e-12')*max(abs(np.sum(before[i]*volume)),1),'native tracer inventory')
    return dict(initial_bank_J=float(e0),remaining_TKE_J=float(e1),PE_gain_J=float(pe),actual_mixing_work_J=float(work_j),
        physical_shear_J=float(production_j),TKE_heat_J=float(heat_j),KE_change_J=float(dk),net_transport_J=float(transport_j),
        independent_recovery_bound_J=float(bound),maximum_internal_cap_fraction=cap,root_residual=root,bank_relative_error=bank_error,
        per_interface_import_J=(rho*dt*(q@mean)*wv).astype(float).tolist(),per_interface_work_J=(rho*work*wv).astype(float).tolist())


def run():
    global h,d,width,settings,constants
    parent = json.loads(checked(SPEC['parent']).read_text())
    primary = json.loads(checked(parent['specification']).read_text())
    checked(parent['producer'])
    check(parent['producer']==primary['producer'] and parent['status']=='measured' and parent['column_steps']==6 and parent['matrix_moments']==198 and parent['native_steps']==parent['AD_calls']==0,'complete frozen column pilots')
    guard = json.loads(checked(SPEC['parent_guard']).read_text())
    check('status' not in guard and 'stop_reason' not in guard,'clean primary guard')
    for item in primary['native_sources']:checked(item)
    checked(primary['native_tke_stencil']);checked(primary['native_settings'])
    with np.load(checked(parent['arrays']),allow_pickle=False) as saved:data={n:saved[n] for n in saved.files}
    native_report = json.loads(checked(primary['native_reference']).read_text())
    with np.load(checked(native_report['initial']),allow_pickle=False) as saved:native={n:saved[n] for n in saved.files}
    settings = native_report['settings']
    constants={};eos=checked(primary['eos'])
    for node in ast.parse(eos.read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),str(eos),'eval'),{},constants)
    h,d,z,limit,width = [data[n].astype(LD) for n in ('h','d','z','limit','width')]
    area = LD(data['area'])
    check(all(np.array_equal(data[k],native[n]) for k,n in [('h','dzt'),('d','dzw'),('z','zt')]),'actual native metric arrays')
    expected_width=native['dzw'].astype(LD).copy();expected_width[-1]/=2
    check(np.array_equal(width,expected_width) and area==np.sum(native['area_t'][2:4,2:4]),'native W volume including half surface cell')
    check(abs(width@(data['empty'][4].astype(LD)-data['original'][4].astype(LD)))<=np.finfo(float).eps*(width@data['original'][4]) and data['empty'][4,primary['empty_interface']]==0,'fixed total bank within input roundoff with declared empty interface')
    solver_proof=json.loads(checked(primary['solver_verification']).read_text());solver=dict(np=np,LD=LD)
    functions(solver_proof['producer'],{'matrix','solve'},solver)
    metrics={}
    for case in parent['cases']:
        label=case['label'];before,after,aux=[data[label+suffix] for suffix in ('-before','-after','-aux')]
        metric=audit(before,after,aux,case['alpha_tke'],case['dt_seconds'],h,d,z,limit,width,area,settings,constants,solver,LD(primary['unchanged_criteria']['PE_work_absolute_recovery_J']))
        metrics[label]=metric;result['cases'].append(dict(**case,physical=metric))
    source_raw=json.loads(checked(primary['no_transport_reference']).read_text());control=next(c for c in source_raw['cases'] if c['policy_version']==3 and c['energy_scale']==1)
    with np.load(checked(control['endpoint']),allow_pickle=False) as saved:
        physical=np.stack([saved[n][2,2,:,int(saved['tau'])] for n in ('temp','salt','u','v','tke','Nsqr')])
        check(np.allclose(data['original-no-transport-after'],physical,rtol=1e-11,atol=1e-14) and np.allclose(data['original-no-transport-aux'][0,:-1],saved['kappaM'][2,2,:-1],rtol=1e-11,atol=1e-14),'unchanged no-transport native physical/active-coefficient control')
    empty_index=primary['empty_interface']
    check(data['empty-no-transport-after'][4,empty_index]==0 and data['empty-no-transport-aux'][0,empty_index]==0,'no-transport empty interface remains inactive')
    check(data['empty-coupled-after'][4,empty_index]>0 and metrics['empty-coupled']['per_interface_import_J'][empty_index]>0 and metrics['empty-coupled']['per_interface_work_J'][empty_index]>0,'transport funds actual mixing at empty interface')
    check(np.all(data['all-zero-after'][4]==0) and np.all(data['all-zero-aux'][[0,3,4,5]]==0),'exact all-zero absorbing control')
    continuous=solve_ivp(physical_rhs,(0.,primary['dt_seconds']),np.r_[data['empty'][:5].ravel(),np.zeros(12)],method='Radau',rtol=2.5e-13,atol=np.r_[np.full(16,1e-14),np.full(16,1e-20)],dense_output=True)
    check(continuous.success,'independent continuous Radau reference')
    weights=float(settings['rho_0'])*float(area)*width.astype(float)
    errors=[];reference_errors=[]
    for suffix,dt in [('',primary['dt_seconds']),('-half',primary['dt_seconds']/2)]:
        exact=continuous.sol(dt);producer=data['continuous'+suffix]
        discrepancy=float(np.linalg.norm((exact[16:20]-producer[16:20])*weights))
        reference_errors.append(discrepancy)
        coupled=data['empty-coupled'+suffix+'-after'];late=data['empty-late-transport'+suffix]
        errors.append(dict(dt_seconds=dt,coupled_bank_error_norm_J=float(np.linalg.norm((coupled[4]-exact[16:20])*weights)),late_bank_error_norm_J=float(np.linalg.norm((late[4]-exact[16:20])*weights))))
        check(abs(width@(late[4]-data['empty-no-transport'+suffix+'-after'][4]))<=LD(500)*np.finfo(float).eps*(width@data['empty'][4]),'late transport also conserves the bank')
    coupled_order=float(np.log2(errors[0]['coupled_bank_error_norm_J']/errors[1]['coupled_bank_error_norm_J']))
    late_order=float(np.log2(errors[0]['late_bank_error_norm_J']/errors[1]['late_bank_error_norm_J']))
    precision=bool(max(reference_errors)<=primary['local_admission']['reference_error_fraction_of_smaller_defect']*min(r['coupled_bank_error_norm_J'] for r in errors))
    admitted=bool(precision and coupled_order>=primary['local_admission']['minimum_coupled_local_order'] and late_order<=primary['local_admission']['maximum_delayed_transport_local_order'])
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
        coupled_local_order=coupled_order,delayed_transport_local_order=late_order,local_errors=errors,
        independent_reference_bank_discrepancy_J=reference_errors,reference_precision_passes=precision,native_binding_admitted=admitted,
        empty_interface_import_J=metrics['empty-coupled']['per_interface_import_J'][empty_index],empty_interface_work_J=metrics['empty-coupled']['per_interface_work_J'][empty_index],
        scope='Six homogeneous native-stencil column pilots only. All four mean Wcoefficients are coupled because native transport uses the surface link. Original zero-transport physical control preserved. No native transported-bank step, full-hour temporal/product or global support follows.',
        decision='Read native_binding_admitted for unchanged physical checks plus separately declared resolved local-order discriminator. Coupled energy means permit imported TKE to fund actual mixing; endpoint-only transport preserves total bank but misses this within-step flux.')


try:
    run()
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result.get(k) for k in ('status','checks','native_binding_admitted','coupled_local_order','delayed_transport_local_order','seconds','error')}),flush=True)
