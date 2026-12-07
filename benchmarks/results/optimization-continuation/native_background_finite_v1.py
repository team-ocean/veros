"""Native V6 finite-shear response at the original three hour resolutions."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
os.environ['JAX_PLATFORMS']='cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq
from benchmarks.ad_demos.provenance import collect
from native_background_simulation_v1 import simulation
from native_midpoint_background_policy_v6 import install
from native_wbank_spectral_audit_v1 import spectral_reference

B=Path(__file__).resolve().parent
SP=B/'native-background-finite-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-finite-v1-cpu'
OUT.mkdir(exist_ok=False);START=time.perf_counter();LD=np.longdouble
report=dict(status='running',stage='admission',levels=[],new_native_steps=0,reused_native_steps=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),physical_checks=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def scalar(v):
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)


def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2,default=scalar)+'\n')


def check(value,name):
    report['physical_checks']+=1;assert bool(value),name


def functions(item,names,scope):
    p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


report.update(producer=ref(__file__),specification=ref(SP));save()
try:
    checked(SPEC['producer'])
    for n in ('policy','primitive','simulation_helper'):checked(SPEC[n])
    for item in SPEC['native_sources']:checked(item)
    proof=json.loads(checked(SPEC['local_verification']).read_text());assert proof['status']=='verified' and proof['full_native_products_admitted']
    local=json.loads(checked(proof['parent']).read_text());first=dict(initial=local['baseline_input'],endpoint=local['baseline_endpoint'],settings=local['settings'],schema=local['carry_schema'])
    original=read(first['initial'])
    calibration=json.loads(checked(SPEC['spectral_verification']).read_text());cal=json.loads(checked(calibration['specification']).read_text());checked(calibration['oracle'])
    solver=dict(np=np,LD=LD);functions(cal['solver_helper'],{'matrix','solve','shear_source'},solver);functions(cal['column_helper'],{'bank_flux'},solver)
    constants={}
    for node in ast.parse(checked(cal['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),cal['eos']['path'],'eval'),{},constants)
    scope=dict(np=np,LD=LD,check=check,brentq=brentq,spectral_reference=spectral_reference);functions(SPEC['physical_helper'],{'audit_pair'},scope);audit=scope['audit_pair']
    functions(SPEC['carry_helper'],{'snapshot','restore'},globals());functions(SPEC['accounting_helper'],{'allocation','background_gates'},globals())
    functions(SPEC['gate_helper'],{'gates'},globals());functions(SPEC['source_gate_helper'],{'source_gates'},globals())
    report['policy']={n:v for n,v in install().items() if not callable(v)}
    baseline_proof=json.loads(checked(SPEC['baseline_verification']).read_text());assert baseline_proof['status']=='verified' and baseline_proof['native_hour_accuracy_admitted']
    reference=json.loads(checked(SPEC['precision_verification']).read_text());assert reference['status']=='verified' and reference['independent_highprecision_reference_passes'] and not reference['native_binary64_original_FD_gate_passes']
    derivatives=json.loads(checked(SPEC['sensitivity_verification']).read_text());assert derivatives['status']=='verified' and not derivatives['complete_hour_derivative_gate_passes']
    trial=dict(label='finite-shear',surface_temperature_flux=SPEC['surface_temperature_flux'])
    for level_index,level_spec in enumerate(SPEC['levels']):
        count,dt=level_spec['steps'],level_spec['dt_seconds'];report['stage']='level-'+str(count);save()
        setup_start=time.perf_counter();model=simulation(dt_seconds=dt);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
        carry=restore(first['initial'],prepared.pack(model.state),first['schema']);carry=prepared.replace_variables(carry,u=carry.variables.u*jnp.exp(jnp.asarray(SPEC['log_shear_change'])));settings=dict(model.state.settings.items())
        for n,v in settings.items():
            if n not in ('dt_mom','dt_tracer','runlen'):check(v==first['settings'][n],'same physical setting '+n)
        directory=OUT/f'steps-{count}';directory.mkdir();provenance=collect(dict(setup='native_background_depletion_v1',device='cpu'),source_directory=directory/'sources')
        for n in ('runtime','versions','native_extensions','cpu_affinity'):check(provenance[n]==local['provenance'][n],'same runtime '+n)
        level_initial,schema=snapshot(directory/'initial.npz',carry);assert schema==first['schema']
        initial_arrays=read(level_initial)
        assert initial_arrays.keys()==original.keys() and len(initial_arrays)==150
        for name in initial_arrays:
            if name=='u':assert np.allclose(initial_arrays[name],original[name].astype(LD)*np.exp(LD(SPEC['log_shear_change'])),rtol=5e-16,atol=1e-16)
            else:assert np.array_equal(initial_arrays[name],original[name]),name
        rows=[];last=level_initial;start=0
        parameters,inputs=prepared.validate_parameters(None),prepared.validate_step_inputs(None);executable=prepared._compiled_step.lower(carry,parameters,inputs).compile()
        level=dict(**level_spec,settings=settings,provenance=provenance,initial=level_initial,carry_schema=first['schema'],completed_steps=start,setup_compile_seconds=time.perf_counter()-setup_start)
        report['levels'].append(level);journal=directory/'steps.jsonl'
        with journal.open('x') as stream:
            for row in rows:stream.write(json.dumps(row,default=scalar)+'\n')
            stream.flush()
            for index in range(start,count):
                carry,_=executable(carry,parameters,inputs);jax.block_until_ready(carry);prepared.check_status(carry);report['new_native_steps']+=1;assert report['new_native_steps']<=SPEC['budget']['maximum_new_native_steps']
                endpoint,schema=snapshot(directory/f'step-{index+1:04d}.npz',carry);assert schema==first['schema'];a,b=read(last),read(endpoint)
                check(float(b['time'])==(index+1)*dt and int(b['itt'])==index+1,'exact requested clock')
                metric=audit(a,b,settings,trial,SPEC['physical_criteria'],solver,constants)
                row=dict(step=index+1,input=last,endpoint=endpoint,physical=metric,reused=False);rows.append(row);stream.write(json.dumps(row,default=scalar)+'\n');stream.flush();last=endpoint;level['completed_steps']=index+1;save()
        metrics=[r['physical'] for r in rows]
        bg_bound=float(500*np.finfo(float).eps*sum(abs(LD(m[n])) for m in metrics for n in ('initial_background_J','remaining_background_J','background_work_J')))
        initial_bg=float(np.max(original['research_background_energy'][2:4,2:4,:-1]));depleted=[r['step'] for r in rows if r['physical']['minimum_interior_background_energy']<=500*np.finfo(float).eps*initial_bg]
        level.update(journal=ref(journal),final=last,allocation=allocation(metrics),background_recovery_bound_J=bg_bound,first_roundoff_depleted_step=min(depleted) if depleted else None,zero_flux_steps=[r['step'] for r in rows if all(x=='zero_flux' for x in r['physical']['background_branches'])],post_depletion_physical_work_J=float(sum(LD(r['physical']['physical_work_J']) for r in rows if depleted and r['step']>min(depleted))),maximum_internal_cap_fraction=max(m['maximum_internal_cap_fraction'] for m in metrics))
        save()
    assert report['new_native_steps']==1792 and report['reused_native_steps']==0
    allocations=[l['allocation'] for l in report['levels']];temporal=gates(allocations,allocations[-1]);temporal.pop('hourly_comparison');temporal['scope']='Original physical-bank gates on the native one-hour depletion continuation.'
    report.update(status='measured',stage='complete',temporal_gates=temporal,source_gates=source_gates(allocations),background_gates=background_gates(allocations,[l['background_recovery_bound_J'] for l in report['levels']]),decision='All1792new finite-shear native steps measured. First coarse step independently audited before further steps. Independent fullphysical, originalrefinement, finiteprediction, numericaleffect and cachedTaylor checks required. Native binary64 weak-background FDfailures and all earlier failures remain; no useful update admitted by producer.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','new_native_steps','reused_native_steps','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
