"""Replay a localized ordinary-response burst with exact process captures."""
import ast
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time
import traceback
import zipfile

try:
    import mpi4py
except ImportError:
    pass
else:
    mpi4py.rc.initialize = False
os.environ.update(VEROS_BACKEND='numpy', VEROS_DEVICE='cpu', VEROS_FLOAT_TYPE='float64')
import numpy as np
from annual_extended_native_reference_v2 import ReferenceSolvers, restore_model, install_extended_solvers, LD

B = Path(__file__).resolve().parent
R = B.parents[2]
SP = B / 'annual-prescribed-salt-wind3-burst-replay-v2-specification.json'
S = json.loads(SP.read_text())
OUT = B / 'annual-prescribed-salt-wind3-burst-replay-v2-cpu'
OUT.mkdir(exist_ok=False)
START = time.perf_counter()
report = dict(status='running',stage='admission',native_calls_requested=0,native_calls_completed=0,
              AD_calls=0,GPU_calls=0,saved_bytes=0,checks=0,cases=[])
# Reuse the already exercised serialization, schema and provenance helpers.
boilerplate = Path(S['boilerplate']['path'])
assert hashlib.sha256(boilerplate.read_bytes()).hexdigest() == S['boilerplate']['sha256']
names = {'ref','checked','check','scalar','save','arrays','load','payload','functions'}
nodes = [copy.deepcopy(n) for n in ast.parse(boilerplate.read_text()).body
         if isinstance(n,ast.FunctionDef) and n.name in names]
assert len(nodes) == len(names)
exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(boilerplate),'exec'),globals())
report.update(producer=ref(__file__),specification=ref(SP))
model = None
save()

try:
    checked(S['helper'])
    localization = json.loads(checked(S['localization']).read_text())
    check(localization['status']=='verified_saved_localization','verified chronology')
    native = json.loads(checked(S['native']).read_text())
    original = json.loads(checked(S['annual_parent']).read_text())
    template = json.loads(checked(S['template']).read_text())
    settings, config, frame = native['settings'], original['config'], template['original_day_one_frame']
    for name,digest in original['provenance']['source_sha256'].items():
        if name.startswith('veros/'):
            check(ref(R/name)['sha256']==digest,'unchanged core '+name)
    from importlib import metadata
    versions = {n:metadata.version(n) for n in ('jax','jaxlib','numpy','scipy')}
    check(versions==native['runtime']['versions'],'same numerical versions')
    from veros import runtime_settings
    runtime_settings.update(backend='numpy',device='cpu',float_type='float64',linear_solver='scipy',
                            diskless_mode=True,mpi_comm=None)
    from annual_ice_prescribed_salt_policy_v1 import install
    report['policy'] = install(OUT)
    check(report['policy']['helper']==S['policy'],'unchanged imposed source')
    functions(checked(S['inventory_helper']),{'inventory','projection','norm'})
    functions(checked(S['forcing_helper']),{'forcing'})
    report['runtime'] = dict(versions=versions,mantissa_bits=np.finfo(LD).nmant,
                            itemsize=np.dtype(LD).itemsize,CPU_affinity=sorted(os.sched_getaffinity(0)))
    check(np.finfo(LD).nmant==63,'same extended ordinary arithmetic')
    thermo = importlib.import_module('veros.core.thermodynamics')
    neutral = importlib.import_module('veros.core.isoneutral.isoneutral')
    active_day, stage_arrays, slope_calls = 0, {}, []
    active_state = None
    original_slope = neutral.neutral_slope

    def captured_slope(horizontal,vertical,zero_nonstable=False):
        value = original_slope(horizontal,vertical,zero_nonstable=zero_nonstable)
        if active_day in S['capture_days']:
            slope_calls.append(dict(horizontal=np.asarray(horizontal).copy(),vertical=np.asarray(vertical).copy(),
                                    slope=np.asarray(value).copy(),zero_nonstable=np.asarray(zero_nonstable)))
        return value

    neutral.neutral_slope = captured_slope
    original_stages = {}
    def capture_stage(owner,name,label,temperature_only=False):
        original_function = getattr(owner,name)
        original_stages[label] = original_function
        def wrapped(state,*args,**kwargs):
            value = original_function(state,*args,**kwargs)
            if not temperature_only or kwargs.get('istemp') is True:
                temperature = state.variables.temp if value is None else value.temp
                stage_arrays[label] = np.asarray(temperature[...,int(state.variables.taup1)]).copy()
            return value
        setattr(owner,name,wrapped)

    capture_stage(thermo,'advect_temp_salt_enthalpy','after_advection')
    capture_stage(thermo.isoneutral,'isoneutral_diffusion','after_isopycnal',True)
    capture_stage(thermo.isoneutral,'isoneutral_skew_diffusion','after_skew',True)
    capture_stage(thermo,'vertmix_tempsalt','after_vertical')
    original_pre = thermo.isoneutral.isoneutral_diffusion_pre
    coefficient_names = ('K_11','K_22','K_33','Ai_ez','Ai_nz','Ai_bx','Ai_by')
    def captured_pre(state):
        value = original_pre(state)
        if active_day in S['capture_days']:
            stage_arrays.update({'neutral_'+n:np.asarray(getattr(value,n)).copy() for n in coefficient_names})
        return value
    thermo.isoneutral.isoneutral_diffusion_pre = captured_pre

    for entry in S['cases']:
        label = entry['label']
        prior = json.loads(checked(entry['parent']).read_text())
        proof = json.loads(checked(entry['verification']).read_text())
        check(prior['status']=='measured' and proof['status']=='verified_continuation'
              and proof['parent']==entry['parent'],'verified annual path')
        check(next(x['arrays'] for x in prior['checkpoints'] if x['day']==240)==entry['restart'],
              'exact saved day240 checkpoint')
        archived = load(prior['observations'])['values']
        check(archived.dtype==np.dtype(LD) and archived.shape==(240,64),'complete saved daily references')
        solvers = ReferenceSolvers(checked(S['GPU_operator']))
        island = install_extended_solvers(solvers)
        model,observer,callback = restore_model(checked(frame['arrays']),'baseline',frame,settings,config,solvers,LD)
        state = model.state
        a = load(entry['restart'])
        check(a.keys()==payload(state).keys() and len(a)==172,'complete restart schema')
        with state.variables.unlock():
            state.variables.update({n:a[n].copy() for n in state.variables.fields()})
        for name,d in state.diagnostics.items():
            if name!='snapshot' and getattr(d,'variables',None) is not None:
                with d.variables.unlock():
                    d.variables.update({n:a['diagnostic_'+name+'_'+n].copy() for n in d.variables.fields()})
        for n in ('failure_code','failed_iteration'):
            setattr(state,'_reference_'+n,a['carry_'+n].copy())
        check(all(np.array_equal(np.asarray(v),a[n]) and np.asarray(v).dtype==a[n].dtype
                  for n,v in payload(state).items()),'lossless full172 restart')
        parameters = load(prior['parameters'])
        state._settings = state.settings._with_parameters({n:v.astype(LD) for n,v in parameters.items()})
        check(report['runtime']==prior['runtime'] and hashlib.sha256(callback.encode()).hexdigest()==prior['callback_sha256']
              and hashlib.sha256(island.encode()).hexdigest()==prior['island_sha256'],'same callbacks/solvers/runtime')
        initial = {n:np.asarray(v).copy() for n,v in payload(state).items()}
        case = dict(label=label,parent=entry['parent'],verification=entry['verification'],restart=entry['restart'],
                    initial=arrays(label+'-initial',initial),parameters=prior['parameters'],days=[],checkpoints=[])
        report['cases'].append(case)
        report.update(stage='ordinary_burst_replay',current_case=label,last_day=240)
        save()
        for day in range(241,258):
            before = {n:np.asarray(v).copy() for n,v in payload(state).items()}
            active_day, stage_arrays, slope_calls = day, {}, []
            check(report['native_calls_requested']<51,'51 ordinary call cap')
            report['native_calls_requested']+=1
            model.step(state)
            report['native_calls_completed']+=1
            after = payload(state)
            check(after.keys()==before.keys() and len(after)==172,'full output schema')
            for n,v in after.items():
                check(v.shape==before[n].shape and v.dtype==before[n].dtype and np.isfinite(v).all(),
                      'finite same-shaped typed output '+n)
                if v.dtype.kind=='f':
                    check(v.dtype==np.dtype(LD),'no floating downcast '+n)
            check(state._solver_residual_ok and int(state._reference_failure_code)==0
                  and int(state._reference_failed_iteration)==-1,'solver and native status')
            check(int(after['itt'])==360+day and after['time']-before['time']==settings['dt_tracer'],
                  'daily clock')
            check(np.all(after['salt'][...,int(after['tau'])][initial['maskT']]>0),'positive wet salinity')
            budget = inventory(before,after,settings)
            old = forcing(before)
            dt,h = LD(settings['dt_tracer']),before['dzt'][-1]
            T = before['temp'][...,-1,int(before['tau'])]
            stock = np.maximum(T-LD(-1.8),0)*h
            heat = np.where(old['raw']<0,-np.minimum(stock,np.maximum(-old['raw']*dt,0))/dt,old['raw'])
            check(np.allclose(after['forc_temp_surface'],heat,rtol=128*np.finfo(LD).eps,atol=1e-30),
                  'independent heat cap')
            check(np.allclose(after['forc_salt_surface'],old['rawsalt'],rtol=128*np.finfo(LD).eps,atol=1e-30),
                  'independent imposed salinity restoring')
            observations = np.asarray(observer.observe(SimpleNamespace(variables=state.variables)))
            check(observations.dtype==np.dtype(LD) and np.array_equal(observations,archived[day-121]),
                  'exact numerical ordinary observation replay')
            check(np.allclose(observations,projection(after,settings),rtol=1e-12,atol=1e-12),
                  'independent physical observation')
            check(all(n in stage_arrays for n in ('after_advection','after_isopycnal','after_skew','after_vertical')),
                  'all requested temperature stages captured')
            check(np.array_equal(stage_arrays['after_vertical'],after['temp'][...,int(after['tau'])]),
                  'unchanged terminal temperature after physical stages')
            stage_arrays.update(before=before['temp'][...,int(before['tau'])],after=after['temp'][...,int(after['tau'])],
                                before_salt=before['salt'][...,int(before['tau'])],before_Nsqr=before['Nsqr'][...,int(before['tau'])],
                                after_kappaH=after['kappaH'],before_tau=before['tau'],after_tau=after['tau'],
                                after_dtemp=after['dtemp'],after_dtemp_iso=after['dtemp_iso'],after_dtemp_vmix=after['dtemp_vmix'],
                                heat_flux=after['forc_temp_surface'],salt_flux=after['forc_salt_surface'],observations=observations)
            for monitor in solvers.records:
                if monitor['kind']=='TDMA':
                    check(monitor['minimum_pivot']>0 and monitor['componentwise_backward_error']<=128*np.finfo(LD).eps,
                          'runtime full TDMA bounds')
            row = dict(day=day,stages=arrays(label+'-stages-'+str(day),stage_arrays),inventory=budget,
                       solver_monitors=copy.deepcopy(solvers.records),slope_calls=[],
                       selected_linear_samples=[dict(kind=v['kind'],arrays=arrays(label+'-linear-'+str(day)+'-'+str(i),
                                                    {n:a for n,a in v.items() if n!='kind'}))
                                                for i,v in enumerate(solvers.samples)])
            for i,v in enumerate(slope_calls):
                row['slope_calls'].append(arrays(label+'-slopes-'+str(day)+'-'+str(i),v))
            if day in S['capture_days']:
                check(len(slope_calls)==16,'all16 neutral-slope calls captured')
                checkpoint=arrays(label+'-checkpoint-'+str(day),after)
                case['checkpoints'].append(dict(day=day,arrays=checkpoint))
            case['days'].append(row)
            report['last_day']=day
            save()
            solvers.records.clear()
            solvers.samples.clear()
        model = None
    check(report['native_calls_completed']==51 and len(report['cases'])==3,'complete three-path replay')
    report.update(status='measured_replay',stage='three_path_burst_complete',
                  scope='Exact numerical ordinary observation replay of days241through257 on baseline/plus/minus paths from verified day240 full172 extended checkpoints. Return values and core source unchanged. All thermal stages retained daily, all16 raw neutral-slope operands and coefficient outputs on days254through257, full172 states at those days. Independent saved-data stage/neutral analysis remains required. No annual neutral identity, Taylor or inference adoption.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
    if model is not None:
        try:
            report['failed_current']=arrays('failed-current',payload(model.state))
            if 'before' in globals():
                report['failed_before']=arrays('failed-before',before)
        except Exception as archive_error:
            report['failed_archive_error']=str(archive_error)
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','seconds','native_calls_completed','saved_bytes','error')}),flush=True)
if report['status']!='measured_replay':
    raise SystemExit(1)
