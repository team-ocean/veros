"""Preserved hourly finite-bank boundary campaign with ordinary gates before AD."""

import ast
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

os.environ['JAX_PLATFORMS'] = 'cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq
from benchmarks.ad_demos.provenance import collect
from native_finite_energy_policy_v1 import install, simulation

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
SPEC_PATH = ROOT / 'native-finite-energy-boundary-campaign-v2-specification.json'
SPEC = json.loads(SPEC_PATH.read_text())
OUT = ROOT / 'native-finite-energy-boundary-campaign-v2-cpu'
OUT.mkdir(exist_ok=False)
STARTED = time.perf_counter()
LD = np.longdouble


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])['sha256'] == item['sha256'], item['path']
    return Path(item['path'])


REPORT = dict(status='running',stage='source_admission',producer=ref(__file__),specification=ref(SPEC_PATH),
    evaluations=[],products=[],checks=[],native_evaluations=0,ordinary_steps=0,AD_calls=0,
    production_sources_changed=False,physical_transition_claim=False,
    provenance=collect(dict(setup='native_finite_energy_boundary_campaign_v2'),source_directory=OUT/'sources'))


def save():
    REPORT['seconds'] = time.perf_counter()-STARTED
    (OUT/'result.json').write_text(json.dumps(REPORT,indent=2)+'\n')


def check(name,passed,detail=None):
    REPORT['checks'].append(dict(name=name,passed=bool(passed),detail=detail))
    save()
    assert passed,name


def arrays(label,**values):
    path=OUT/(label+'.npz')
    assert not path.exists()
    np.savez_compressed(path,**{name:np.asarray(value) for name,value in values.items()})
    return ref(path)


def request(label,*,ad=False):
    REPORT['stage']=label
    REPORT['native_evaluations']+=1
    REPORT['AD_calls']+=int(ad)
    REPORT['ordinary_steps']+=int(not ad)
    # Inherited conservative counts include the original 48 root trials.
    REPORT['maximum_column_TS_pairs']=4*(50*REPORT['ordinary_steps']+60*REPORT['AD_calls'])
    budget=SPEC['budget']
    assert REPORT['native_evaluations']<=budget['maximum_native_evaluations']
    assert REPORT['AD_calls']<=budget['maximum_AD_calls']
    assert REPORT['maximum_column_TS_pairs']<=budget['maximum_column_TS_pairs']
    save()


save()
try:
    for item in SPEC['sources']:
        checked(item)
    prediction=json.loads(checked(SPEC['saved_prediction']).read_text())
    check('frozen offline admission',prediction['status']=='verified_saved_prediction' and prediction['discrete_boundary_campaign_admitted'])
    original=json.loads(checked(SPEC['original_primal']).read_text())
    parent=next(row for row in original['runs'] if row['label']=='limited-1')
    runtime_identity={key:REPORT['provenance'][key]==original['provenance'][key]
        for key in SPEC['runtime_identity_keys']}
    check('exact original numerical runtime and native-extension identity',all(runtime_identity.values()),runtime_identity)
    for name in SPEC['critical_numerical_sources']:
        check('unchanged original numerical source '+name,ref(REPO/name)['sha256']==original['provenance']['source_sha256'][name])
    policy=install(transport_diffusivity=0.)
    REPORT['policy']={name:value for name,value in policy.items() if not callable(value)}
    model=simulation(prandtl=1.,shear_amplitude=0.)
    prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    initial=prepared.pack(model.state)
    settings=dict(model.state.settings.items())
    REPORT['settings']=settings
    check('exact original settings',settings==parent['settings'])
    with np.load(checked(parent['initial'])) as archive:
        check('same original initial schema',set(initial.variables.fields())==set(archive.files))
        for name in archive.files:
            value=np.asarray(getattr(initial.variables,name))
            expected=archive[name]
            check('original unsheared initial bytes '+name,value.shape==expected.shape and value.dtype==expected.dtype and value.tobytes()==expected.tobytes())
        initial=prepared.replace_variables(initial,**{name:jnp.asarray(archive[name]) for name in archive.files})
    amplitude_two=next(row for row in original['runs'] if row['label']=='shear_powered-1')
    with np.load(checked(amplitude_two['initial'])) as archive:
        unit_u=jnp.asarray(archive['u'])/2
    REPORT['original_initial']=arrays('original-initial',**dict(initial.variables.items()))
    # Extract only previously verified independent physical equations. The
    # completed audit module itself is never imported or executed.
    audit_path=checked(SPEC['independent_audit'])
    definitions=[node for node in ast.parse(audit_path.read_text()).body if isinstance(node,ast.FunctionDef)
        and node.name in {'solve','matrix','feature','shear_source','audit'}]
    check('five independent audit definitions',len(definitions)==5)
    constants={}
    source=checked(SPEC['linear_eos'])
    for node in ast.parse(source.read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),str(source),'eval'),{},constants)
    namespace=dict(np=np,LD=LD,brentq=brentq,settings=settings,constants=constants,
        BT=LD(constants['betaT']),BS=LD(constants['betaS']),RHO_EOS=LD(constants['rho0']),
        DT=LD(settings['dt_mom']),RHO=LD(settings['rho_0']),GRAV=LD(settings['grav']),checked=checked)
    exec(compile(ast.fix_missing_locations(ast.Module(body=definitions,type_ignores=[])),str(audit_path),'exec'),namespace)
    independent_audit=namespace['audit']

    def controlled(amplitude):
        return prepared.replace_variables(initial,u=unit_u*amplitude)

    def features(endpoint):
        vs=endpoint.variables
        interior=(slice(2,-2),slice(2,-2),slice(None),vs.tau)
        nominal=vs.kappaM/vs.Prandtlnumber
        factors=jnp.mean(vs.kappaH[2:-2,2:-2,:-1]/nominal[2:-2,2:-2,:-1],axis=-1)
        return jnp.concatenate((vs.temp[interior].ravel(),(vs.salt[interior]-35).ravel(),
            vs.u[interior].ravel(),vs.v[interior].ravel(),(vs.tke[interior]/1e-6).ravel(),factors.ravel()))

    def ordinary(label,amplitude,expected_funded):
        request(label)
        start=controlled(jnp.asarray(amplitude))
        final,_=prepared.step(start)
        prepared.check_status(final)
        values=np.asarray(features(final))
        row=dict(label=label,amplitude=amplitude,expected_funded=expected_funded,
            initial=arrays(label+'-input',**dict(start.variables.items())),
            endpoint=arrays(label+'-endpoint',**dict(final.variables.items())),
            features=arrays(label+'-features',values=values))
        REPORT['evaluations'].append(row)
        save()
        independent_values,physical=independent_audit(row['initial'],row['endpoint'],label,strict=not expected_funded)
        # The funded branch has no binding consuming constraint. Its largest
        # residual identifies only the tightest inactive inequality.
        for root in physical['roots']:
            if expected_funded:
                root['constraint_status']='funded_all_consuming_constraints_slack'
                root['tightest_inactive_interface']=root.pop('active_interface')
                root['tightest_inactive_gap_normalized']=root.pop('next_interface_gap_normalized')
                root['full_work_logfactor_slope_at_tightest_inactive_interface']=root.pop('active_constraint_logfactor_derivative')
            else:
                root['constraint_status']='limited_binding_consuming_interface'
        row['independent_physical_checks']=physical
        check(label+' finite feature replay',np.isfinite(values).all() and np.allclose(values,independent_values,rtol=1e-12,atol=1e-12))
        factors=values[-4:]
        check(label+' actual predicted branch',np.all(factors==1) if expected_funded else np.all((factors>0)&(factors<1)),factors.tolist())
        interface_key='tightest_inactive_interface' if expected_funded else 'active_interface'
        gap_key='tightest_inactive_gap_normalized' if expected_funded else 'next_interface_gap_normalized'
        interface_scope='tightest inactive' if expected_funded else 'binding active'
        check(label+' unique predicted '+interface_scope+' vertical interface',all(root[interface_key]==2 and root[gap_key]>1000*np.finfo(float).eps for root in physical['roots']),physical['roots'])
        if not expected_funded:
            check(label+' positive active root slope',all(root['active_constraint_logfactor_derivative']>1000*np.finfo(float).eps for root in physical['roots']))
        vs=final.variables
        stability=np.asarray(vs.Nsqr[2:-2,2:-2,:-1,vs.tau])
        wet=np.asarray(vs.maskW[2:-2,2:-2,:-1])
        check(label+' stable output and unchanged old bank',np.all(stability[wet]>0) and np.array_equal(np.asarray(vs.tke[...,initial.variables.tau]),np.asarray(initial.variables.tke[...,initial.variables.tau])))
        return row,values

    baselines={}
    for item in SPEC['four_points']:
        row,values=ordinary(item['label'],item['amplitude'],item['funded'])
        check(item['label']+' predicted factor replay',np.allclose(values[-4:],item['predicted_factor'],rtol=1e-8,atol=1e-12))
        baselines[item['label']]=(row,values)
    REPORT['four_ordinary_branch_and_physical_gates_passed']=True
    save()
    # All finite differences are ordinary physical states and complete their
    # own independent branch/energy checks before any AD call is requested.
    differences={}
    for item in SPEC['outer_points']:
        for epsilon in (.001,.0003):
            pair=[]
            for sign in (1,-1):
                amplitude=float(item['amplitude']*np.exp(sign*epsilon))
                label=f"{item['label']}-FD-{epsilon}-{sign}"
                row,values=ordinary(label,amplitude,item['funded'])
                row.update(log_control=sign*epsilon,base_label=item['label'],epsilon=epsilon,sign=sign)
                pair.append(values)
            differences[item['label'],epsilon]=(pair[0]-pair[1])/(2*epsilon)
    REPORT['all_ordinary_physical_and_strict_branch_checks_passed']=True
    save()
    seed=np.cos(np.arange(84)+.5)
    seed/=np.linalg.norm(seed)
    for item in SPEC['outer_points']:
        label=item['label']
        baseline=baselines[label][1]
        def response(log_amplitude):
            endpoint,_=prepared.step(controlled(item['amplitude']*jnp.exp(log_amplitude)))
            return features(endpoint)
        point=jnp.asarray(0.)
        request(label+'-JVP',ad=True)
        primal,tangent=jax.jvp(response,(point,),(jnp.asarray(1.),))
        primal,tangent=np.asarray(primal),np.asarray(tangent)
        REPORT['products'].append(dict(label=label,kind='JVP',arrays=arrays(label+'-JVP',primal=primal,tangent=tangent)))
        check(label+' JVP primal and finite',np.allclose(primal,baseline,rtol=1e-10,atol=1e-9) and np.isfinite(tangent).all())
        request(label+'-VJP',ad=True)
        primal,pullback=jax.vjp(response,point)
        gradient=np.asarray(pullback(jnp.asarray(seed))[0])
        target=seed@tangent
        REPORT['products'].append(dict(label=label,kind='VJP',arrays=arrays(label+'-VJP',primal=primal,seed=seed,gradient=gradient,tangent=tangent)))
        check(label+' complete scalar-control transpose',np.allclose(primal,baseline,rtol=1e-10,atol=1e-9) and np.isfinite(gradient).all() and np.allclose(gradient,target,rtol=1e-5,atol=1e-9),dict(gradient=float(gradient),forward=float(target)))
        for epsilon in (.001,.0003):
            fd=differences[label,epsilon]
            errors=[float(np.linalg.norm(fd[a:b]-tangent[a:b])) for a,b in SPEC['feature_groups']]
            norms=[float(np.linalg.norm(tangent[a:b])) for a,b in SPEC['feature_groups']]
            check(label+f' six FD groups {epsilon}',all(error<=1e-8+2e-3*norm for error,norm in zip(errors,norms)),dict(errors=errors,norms=norms))
    jumps=[]
    for scale in ('outer','inner'):
        lower=baselines[scale+'-limited']
        upper=baselines[scale+'-funded']
        jumps.append(dict(scale=scale,feature_group_jump_L2=[float(np.linalg.norm(upper[1][a:b]-lower[1][a:b])) for a,b in SPEC['feature_groups']],
            lower_physical=lower[0]['independent_physical_checks'],upper_physical=upper[0]['independent_physical_checks']))
    REPORT.update(status='measured_pending_independent_saved_verification',stage='complete',ordinary_jumps=jumps,
        decision='The four frozen ordinary branch crossings, physical equations and strict-side products are recorded for independent saved verification. The hourly allocation remains physically temporally inadequate. No unique derivative at the boundary, physical transition, production adoption or original support promotion is claimed.')
except Exception as error:
    REPORT.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc(),decision='Preserve the frozen prediction and failed gate. Stop without moving the amplitude threshold, relaxing criteria or launching additional native/AD work.')
finally:save()
print(json.dumps(dict(status=REPORT['status'],stage=REPORT['stage'],seconds=REPORT['seconds'])),flush=True)
