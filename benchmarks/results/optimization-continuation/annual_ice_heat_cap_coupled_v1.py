"""Two frozen-state coupled steps with the separate sensible-heat-cap source."""

import ast
import copy
import hashlib
from importlib import metadata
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

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
SPEC_PATH = ROOT / 'annual-ice-heat-cap-coupled-v1-specification.json'
SPEC = json.loads(SPEC_PATH.read_text())
OUT = ROOT / 'annual-ice-heat-cap-coupled-v1-cpu'
OUT.mkdir(exist_ok=False)
STARTED = time.perf_counter()
report = dict(status='running', stage='source_admission', producer=None, specification=None,
              native_calls_requested=0, native_calls_completed=0, AD_calls=0, checkpoints=[],
              saved_bytes=0, timing=dict(setup_seconds=0., native_seconds=0., projection_seconds=0.,
              validation_seconds=0., IO_seconds=0.), checks=[])
model = None


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])['sha256'] == item['sha256'], item['path']
    return Path(item['path'])


def scalar(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(type(value).__name__)


def save():
    report['seconds'] = time.perf_counter() - STARTED
    temporary = OUT / 'progress.json.tmp'
    temporary.write_text(json.dumps(report, indent=2, default=scalar) + '\n')
    temporary.replace(OUT / 'result.json')


def check(condition, name):
    assert bool(condition), name


def arrays(label, values):
    started = time.perf_counter()
    path = OUT / (label + '.npz')
    assert not path.exists()
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, value in values.items():
            with archive.open(name + '.npy', 'w', force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
    report['saved_bytes'] += path.stat().st_size
    assert report['saved_bytes'] <= SPEC['budget']['maximum_saved_bytes']
    report['timing']['IO_seconds'] += time.perf_counter() - started
    return ref(path)


def payload(state):
    result = dict(state.variables.items())
    for name, diagnostic in state.diagnostics.items():
        if name == 'snapshot' or getattr(diagnostic, 'variables', None) is None:
            continue
        for field, value in diagnostic.variables.items():
            result['diagnostic_' + name + '_' + field] = value
    result['carry_failure_code'] = state._reference_failure_code
    result['carry_failed_iteration'] = state._reference_failed_iteration
    return result


def full_schema(state):
    return dict(variables=list(state.variables.fields()),
        diagnostics={name: list(item.variables.fields()) for name, item in state.diagnostics.items()
                     if name != 'snapshot' and getattr(item, 'variables', None) is not None},
        flags=['failure_code', 'failed_iteration'])


def pure_saved_functions():
    """Reuse previously verified pure inventory/predicate arithmetic only."""
    verified = json.loads(checked(SPEC['preflight_verification']).read_text())
    assert verified['status'] == 'verified'
    path = checked(verified['producer'])
    names = {'inventory', 'predicates'}
    nodes = [copy.deepcopy(node) for node in ast.parse(path.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    scope = dict(np=np, LD=LD, check=check)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), 'exec'), scope)
    return scope


def install_cap():
    import importlib
    module=importlib.import_module('veros.setups.global_4deg.global_4deg')
    source=checked(SPEC['forcing_source']);tree=ast.parse(source.read_text())
    original=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='set_forcing_kernel');node=copy.deepcopy(original)
    index=next(i for i,n in enumerate(node.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='mask' for t in n.targets))
    old=copy.deepcopy(node.body[index:index+3]);check(len(old)==3 and [n.targets[0].attr for n in old[1:]]==['forc_temp_surface','forc_salt_surface'],'only original ice assignments selected')
    replacement=ast.parse('vs.forc_temp_surface, vs.forc_salt_surface, fraction = capped_flux(vs.temp[:, :, -1, vs.tau], vs.forc_temp_surface, vs.forc_salt_surface, vs.dzt[-1], settings.dt_tracer)').body
    node.body[index:index+3]=replacement
    restored=copy.deepcopy(node);restored.body[index:index+len(replacement)]=old
    check(ast.dump(restored,include_attributes=False)==ast.dump(original,include_attributes=False),'only ice source mask replaced')
    helper=checked(SPEC['source_candidate']);definition=next(n for n in ast.parse(helper.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='capped_flux')
    variant=ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(definition),node],type_ignores=[]));path=OUT/'heat_capped_forcing_kernel.py';path.write_text(ast.unparse(variant)+'\n')
    namespace=dict(module.__dict__,np=np,LD=LD);exec(compile(variant,str(path),'exec'),namespace);module.set_forcing_kernel=namespace['set_forcing_kernel']
    return ref(path)

save()
try:
    report.update(producer=ref(__file__),specification=ref(SPEC_PATH),helper=SPEC['helper']);checked(SPEC['helper'])
    crossing=json.loads(checked(SPEC['crossing_verification']).read_text());check(crossing['status']=='verified','independent crossing states')
    candidate=json.loads(checked(SPEC['candidate_verification']).read_text());check(candidate['status']=='verified_frozen_source','independent frozen source candidate')
    original=json.loads(checked(SPEC['annual_parent']).read_text());local=json.loads(checked(SPEC['localization']).read_text());recovery=json.loads(checked(SPEC['GPU_operator_verification']).read_text());check(recovery['status']=='verified_saved_operator' and recovery['complete_original_GPU_operator']==SPEC['GPU_operator'],'exact original pressure operator')
    for name,digest in original['provenance']['source_sha256'].items():
        if name.startswith('veros/'):check(ref(REPO/name)['sha256']==digest,'unchanged source '+name)
    versions={n:metadata.version(n) for n in ('jax','jaxlib','numpy','scipy')};check(all(versions[n]==original['provenance']['versions'][n] for n in versions),'same numerical versions')
    frame=next(row for row in local['snapshots'] if row['input_step']==1);check(frame==SPEC['original_day_one_frame'],'same setup frame')
    settings,config=original['settings'],original['config'];check(not settings['enable_partial_cells'] and not settings['enable_tempsalt_sources'],'candidate physical scope')
    from veros import runtime_settings
    runtime_settings.update(backend='numpy',device='cpu',float_type='float64',linear_solver='scipy',diskless_mode=True,mpi_comm=None)
    report['source_variant']=install_cap();scope=pure_saved_functions();report['cases']=[]
    with np.load(checked(candidate['arrays']),allow_pickle=False) as saved:expected={n:saved[n].copy() for n in saved.files}
    for case in SPEC['cases']:
        report['stage']=case['label'];save();origin=json.loads(checked(case['source_report']).read_text());started=time.perf_counter();solvers=ReferenceSolvers(checked(SPEC['GPU_operator']));source=install_extended_solvers(solvers)
        solverpath=OUT/(case['label']+'-island-kernel.py');solverpath.write_text(source+'\n');check(ref(solverpath)['sha256']==origin['island_variant']['sha256'],'same numerical solver source')
        model,observation,source=restore_model(checked(frame['arrays']),'baseline',frame,settings,config,solvers,LD);callback=OUT/(case['label']+'-callbacks.py');callback.write_text(source+'\n');check(ref(callback)['sha256']==origin['callback_variant']['sha256'],'same outer callbacks')
        state=model.state;check(full_schema(state)==origin['schema'],'same172field schema')
        with np.load(checked(case['initial']),allow_pickle=False) as saved:
            check(set(saved.files)==set(payload(state)) and len(saved.files)==172,'full172restoration')
            with state.variables.unlock():state.variables.update({n:saved[n].copy() for n in state.variables.fields()})
            for name,fields in origin['schema']['diagnostics'].items():
                with state.diagnostics[name].variables.unlock():state.diagnostics[name].variables.update({n:saved['diagnostic_'+name+'_'+n].copy() for n in fields})
            for n in origin['schema']['flags']:setattr(state,'_reference_'+n,saved['carry_'+n].copy())
            for n,value in payload(state).items():check(np.asarray(value).dtype==saved[n].dtype and np.array_equal(value,saved[n]),'lossless incoming carry '+n)
            before={n:saved[n].copy() for n in saved.files if n in ('tau','taum1','taup1','time','itt','temp','salt','dtemp','dsalt','area_t','dzt','maskT')}
        with np.load(checked(case['parameters']),allow_pickle=False) as saved:
            check(set(saved.files)==set(state.settings._parameter_names),'parameter schema');state._settings=state.settings._with_parameters({n:saved[n].copy() for n in saved.files})
        for n in ('research_heat_mean','research_heat_seasonal','research_salt_mean','research_salt_seasonal'):check(np.all(getattr(state.variables,n)==0),'zero researchheat/salt')
        numerical_runtime=dict(versions=versions,backend=runtime_settings.backend,device=runtime_settings.device,float_type=runtime_settings.float_type,mpi_comm=None,num_proc=list(runtime_settings.num_proc),helper=SPEC['helper'],operator=SPEC['GPU_operator'],original_settings=settings,longdouble_mantissa_bits=np.finfo(LD).nmant,longdouble_itemsize=np.dtype(LD).itemsize,source_sha256={n:ref(REPO/n)['sha256'] for n in original['provenance']['source_sha256'] if n.startswith('veros/')})
        check(numerical_runtime==origin['source_runtime'],'same numerical runtime with explicit changed forcing policy');report['timing']['setup_seconds']+=time.perf_counter()-started
        report['native_calls_requested']+=1;check(report['native_calls_requested']<=2,'two-call pilot cap');started=time.perf_counter();model.step(state);report['timing']['native_seconds']+=time.perf_counter()-started;report['native_calls_completed']+=1
        after=payload(state);check(full_schema(state)==origin['schema'],'unchanged output schema')
        for n,value in after.items():
            value=np.asarray(value);check(np.isfinite(value).all(),'finite '+n)
            if value.dtype.kind=='f':check(value.dtype==np.dtype(LD),'no output floating downcast '+n)
        check(state._solver_residual_ok and int(state._reference_failure_code)==0 and int(state._reference_failed_iteration)==-1,'native solver/status')
        check(after['time']-before['time']==settings['dt_tracer'] and int(after['itt'])==int(before['itt'])+1,'one-day clock');check((int(after['taum1']),int(after['tau']),int(after['taup1']))==(int(before['tau']),int(before['taup1']),int(before['taum1'])),'history rotation')
        for n in ('heat','salt'):
            actual=after['forc_'+('temp' if n=='heat' else 'salt')+'_surface'];check(np.allclose(actual,expected[case['label']+'_'+n],rtol=128*np.finfo(LD).eps,atol=1e-30),'same frozen capped source '+n)
        inventory=scope['inventory'](before,after,settings)
        for record in solvers.records:
            if record['kind']=='TDMA':check(record['minimum_pivot']>0 and record['componentwise_backward_error']<=128*np.finfo(LD).eps,'TDMA monitor')
        endpoint=arrays(case['label']+'-after-full-carry',after);observation_ref=arrays(case['label']+'-observation',dict(values=np.asarray(observation.observe(SimpleNamespace(variables=state.variables)))))
        samples=[dict(kind=sample['kind'],arrays=arrays(case['label']+'-linear-'+str(k),{n:v for n,v in sample.items() if n!='kind'})) for k,sample in enumerate(solvers.samples)]
        report['cases'].append(dict(**case,endpoint=endpoint,observation=observation_ref,schema=origin['schema'],numerical_runtime=numerical_runtime,island_variant=ref(solverpath),callback_variant=ref(callback),physical_inventory=inventory,solver_monitors=solvers.records,selected_linear_samples=samples));save()
        solvers.records.clear();solvers.samples.clear()
    check(report['native_calls_completed']==2,'exact two coupled pilot steps');report.update(status='measured',stage='coupled_pilot_complete',decision='Only changedpolicy coupled one-step pilot measured on two frozenincoming states. Original negative path not executed. Independent complete carry/source/inventory/localthermal/solver and pairresponse audit required. No annualresponse, originalTaylor/branch clearance or physicalice adoption.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
    if model is not None:
        try:report['failed_current_carry']=arrays('failed-current-carry',payload(model.state))
        except Exception as e:report['failed_archive_error']=str(e)
finally:save()
print(json.dumps({n:report.get(n) for n in ('status','stage','seconds','native_calls_completed','error')},default=scalar),flush=True)
if report['status']!='measured':raise SystemExit(1)
