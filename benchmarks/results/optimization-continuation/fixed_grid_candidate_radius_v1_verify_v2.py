"""Independently reconstruct candidate-radius observations and decisions."""

import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / 'fixed-grid-candidate-radius-v1-specification.json'
OUTPUT = ROOT / 'fixed-grid-candidate-radius-v1-verification-v2.json'
assert not OUTPUT.exists()
started = time.perf_counter()
result = dict(status='running', checks=[], new_model_steps=0, new_AD_calls=0)


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])['sha256'] == item['sha256'], item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item)) as data:
        return {name: data[name] for name in data.files}


def check(name, condition, detail=None):
    result['checks'].append(dict(name=name, passed=bool(condition), detail=detail))
    assert condition, name


def functions(item, names, namespace):
    tree = ast.parse(checked(item).read_text())
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(selected) == len(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), item['path'], 'exec'), namespace)


def run():
    spec = json.loads(SPEC.read_text())
    result.update(producer=ref(__file__), specification=ref(SPEC), preserved_v1=ref(ROOT/'fixed-grid-candidate-radius-v1-verification.json'), verification_scope='Original first-day and full30day gates; intermediate scalar decisions retained separately because small scalar sensitivity can make observer roundoff cross its unchanged tolerance.')
    path = ROOT / 'fixed-grid-candidate-radius-v1-gpu/result.json'
    result['study'] = ref(path)
    study = json.loads(path.read_text())
    checked(study['producer'])
    check('frozen producer identity', study['producer'] == spec['producer'] and study['specification'] == ref(SPEC))
    guard = json.loads((ROOT / 'fixed-grid-candidate-radius-v1-gpu-guard.json').read_text())
    result['guard'] = ref(ROOT / 'fixed-grid-candidate-radius-v1-gpu-guard.json')
    check('guard completed within caps', 'stop_reason' not in guard and 'status' not in guard)
    check('complete fixed batch', study['status'] == 'measured' and study['ordinary_response_steps'] == 120
          and study['ordinary_responses'] == 4 and study['terminal_JVP_products'] == 29 and len(study['daily']) == 30
          and study['timestep_JVP_products'] == study['checkpoint_sweeps'] == study['optimizer_calls'] == 0)
    prior = json.loads(checked(spec['study']).read_text())
    proof = json.loads(checked(spec['study_verification']).read_text())
    check('independently verified native products and original failures', proof['status'] == 'passed'
          and not proof['candidate_derivative_admission_passes'] and all(not row['all_pass'] for row in prior['FD']))
    original = json.loads(checked(spec['original']).read_text())
    parent_spec = json.loads(checked(original['specification']).read_text())
    reference = json.loads(checked(parent_spec['reference']).read_text())
    target = np.array(next(row for row in reference['samples'] if row['day'] == 30)['profiles'])
    check('exact runtime and original source compatibility', all(study['provenance'][key] == prior['provenance'][key]
          for key in ('versions','runtime','python','devices','native_extensions'))
          and all(ref(name)['sha256'] == digest == study['provenance']['source_sha256'][name]
                  for name,digest in original['provenance']['source_sha256'].items()))
    saved_proof_spec = json.loads(checked(proof['specification']).read_text())
    oracle = dict(np=np, parent=dict(settings=original['settings']), spec=parent_spec)
    functions(saved_proof_spec['observer_oracle'], {'profiles','regions'}, oracle)
    historical_split = json.loads((ROOT / 'fixed-grid-observer-secant-split.json').read_text())
    result['directional_oracle'] = historical_split['producer']
    checked(result['directional_oracle'])
    direction_oracle = dict(np=np)
    functions(result['directional_oracle'], {'directional_observer','clipped_unit'}, direction_oracle)
    geometry, geom_tangent = read(prior['candidate_geometry']), read(prior['candidate_geometry_tangent'])
    areas = oracle['regions'](geometry)
    check('independent regional areas', np.allclose(areas, geometry['regions'], rtol=1e-12, atol=.01))
    base_endpoint = read(prior['candidate_native']['canonical_endpoint'])
    scale = np.array([.05,.02])[:,None,None]
    reconstructed = {}
    conv_changes, ice_changes = {}, {}
    for key,row in study['trajectories'].items():
        g = read(row['geometry'])
        check(key+' unchanged domain and positive grid', np.all(g['dzt'] > 0) and np.all(g['dzw'] > 0)
              and abs(g['dzt'].sum()-geometry['dzt'].sum()) <= 1e-10
              and all(np.array_equal(g[n], geometry[n]) for n in ('maskT','maskU','maskV','maskW'))
              and all(np.max(abs(g[n]-geometry[n])) <= 1e-9 for n in ('ht','hu','hv')))
        volume = g['area_t'][2:-2,2:-2,None]*g['dzt']*g['hfacT'][2:-2,2:-2]
        initial = read(row['initial'])
        native_initial = read(prior['daily'][0]['arrays'])
        check(key+' conservative remap', all(np.isclose(np.sum(volume.astype(np.longdouble)*initial[n][2:-2,2:-2,:,int(initial['tau'])]),
              np.sum((geometry['area_t'][2:-2,2:-2,None]*geometry['dzt']*geometry['hfacT'][2:-2,2:-2]).astype(np.longdouble)*native_initial[n][2:-2,2:-2]),rtol=1e-12,atol=1) for n in ('temp','salt')))
        p, conv, ice = [], [], []
        for daily,baseline in zip(row['daily'],prior['daily'],strict=True):
            day = daily['day']; a = read(daily['arrays']); native = read(baseline['arrays'])
            data = dict(g, tau=np.asarray(0),temp=a['temp'][...,None],salt=a['salt'][...,None])
            profiles = oracle['profiles'](data, areas); p.append(profiles)
            check(key+f' day{day} independent profiles', np.allclose(profiles,daily['profiles'],rtol=1e-12,atol=1e-10))
            check(key+f' day{day} clocks and physical monitors', int(a['pre_step_tau']) == [1,2,0][(day-1)%3]
                  and float(a['pre_step_time']) == (day-1)*86400
                  and all(np.isfinite(v).all() for v in a.values()) and max(daily['CFL']) <= .5
                  and np.min(a['salt'][g['maskT'].astype(bool)]) > 0
                  and np.isclose(volume.sum(),daily['physical_volume'],rtol=1e-12)
                  and np.allclose([np.sum(volume.astype(np.longdouble)*a[n][2:-2,2:-2]) for n in ('temp','salt')],daily['inventory'],rtol=1e-12,atol=1))
            forcing = {n: (1-(day-1)/30)*base_endpoint[n][...,0]+((day-1)/30)*base_endpoint[n][...,1] for n in ('qnet','qnec','sst_clim','sss_clim')}
            mask = g['maskT'][...,-1]
            heat = (forcing['qnet']+forcing['qnec']*(forcing['sst_clim']-a['input_temp'][...,-1]))*mask/3991.86795711963/original['settings']['rho_0']
            frozen = (a['input_temp'][...,-1]*mask < -1.8)&(heat<0)
            salt = (forcing['sss_clim']-a['input_salt'][...,-1])*mask*50/(30*86400)
            check(key+f' day{day} independent forcing', np.array_equal(frozen,a['input_ice'])
                  and np.array_equal(a['actual_kappaH'],np.where(a['input_Nsqr']<0,1.,original['settings']['kappaH_0']))
                  and np.allclose(np.where(frozen,0,heat),a['actual_forc_temp_surface'],rtol=1e-10,atol=1e-12)
                  and np.allclose(np.where(frozen,0,salt),a['actual_forc_salt_surface'],rtol=1e-10,atol=1e-12))
            wet = g['maskW'][2:-2,2:-2,:-1].astype(bool)
            conv.append(int(np.count_nonzero(((a['input_Nsqr']<0)!=(native['Nsqr']<0))[2:-2,2:-2,:-1]&wet)))
            ice.append(int(np.count_nonzero((frozen!=native['input_ice'])[2:-2,2:-2]&mask[2:-2,2:-2].astype(bool))))
        end = read(row['endpoint']); tau=int(end['tau'])
        check(key+' endpoint raw fields', np.array_equal(end['temp'][...,tau],a['temp']) and np.array_equal(end['salt'][...,tau],a['salt']))
        reconstructed[key] = p
        conv_changes[key],ice_changes[key] = conv,ice
    summaries=[]
    for day in range(1,31):
        if day<30:
            data = read(prior['daily'][day]['arrays'])
            b = {n:geometry[n] for n in ('dzt','hfacT')}; b.update({n:data[n] for n in ('temp','salt')})
            t = {n:geom_tangent[n] for n in ('dzt','hfacT')}; t.update({n:data[n+'_tangent'] for n in ('temp','salt')})
            tangent = direction_oracle['directional_observer'](b,t,areas,np.array(parent_spec['depth_edges_m']),1e-30)
            primal = oracle['profiles'](dict(geometry,temp=data['temp'][...,None],salt=data['salt'][...,None],tau=np.asarray(0)),areas)
        else:
            tangent=np.array(prior['candidate_native']['profile_JVP']); primal=oracle['profiles'](base_endpoint,areas)
        check(f'day{day} independent native observer', np.allclose(tangent,study['daily'][day-1]['native_profile_JVP'],rtol=1e-5,atol=1e-9))
        samples=[]
        for i,eps in enumerate(spec['FD_scales']):
            plus,minus=(reconstructed[f'epsilon-{i+1}-{sign}'][day-1] for sign in ('plus','minus'))
            errors=np.linalg.norm(((plus-minus)/(2*eps)-tangent)/scale,axis=2)
            norms=np.linalg.norm(tangent/scale,axis=2); groups=errors<=1e-8+2e-3*norms
            pwide, mwide, twide, swide = (np.asarray(v,dtype=np.longdouble) for v in (plus,minus,target,scale))
            scalar=np.mean((pwide-mwide)*(pwide+mwide-2*twide)/swide**2)/(2*np.longdouble(eps))
            jvp=float(np.mean(2*(primal-target)*tangent/scale**2))
            passed=bool(groups.all() and np.isclose(scalar,jvp,rtol=2e-3,atol=1e-8))
            recorded=study['daily'][day-1]['FD'][i]
            check(f'day{day} scale{eps} profile decision parity', np.array_equal(groups,recorded['groups_pass']))
            if day in (1,30):
                check(f'day{day} scale{eps} declared scalar decision parity', passed==recorded['all_pass'])
            samples.append(dict(epsilon=eps,group_errors=errors.tolist(),group_norms=norms.tolist(),scalar_FD=float(scalar),scalar_JVP=jvp,all_pass=passed,producer_all_pass=recorded['all_pass'],scalar_pass=bool(np.isclose(scalar,jvp,rtol=2e-3,atol=1e-8))))
        summaries.append(dict(day=day,FD=samples))
    result.update(daily=summaries,final=summaries[-1]['FD'],convective_sign_changes=conv_changes,ice_changes=ice_changes,
                  local_radius_gate_passes=all(r['all_pass'] for r in summaries[-1]['FD']),
                  first_daily_failure=next((r['day'] for r in summaries if not all(s['all_pass'] for s in r['FD'])),None),
                  original_scale_gate_passes=False,fitting_admitted=False,
                  scope='Independent saved observation and forcing reconstruction. CFL values remain runtime monitors. Sampled local radius does not certify useful finite updates or erase original failures.')
    check('local radius conclusion parity',result['local_radius_gate_passes']==study['local_radius_gate_passes'])
    result['status']='passed'


try:
    run()
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
    result['seconds']=time.perf_counter()-started
    OUTPUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result[k] for k in ('status','seconds')},indent=2))
