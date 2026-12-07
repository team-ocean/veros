"""Continue the interrupted statistical case on its frozen physical sources."""

from pathlib import Path
import hashlib,json,sys,time,traceback,zipfile

root=Path(__file__).parent/'statistics-perturbation-forward-resume'
root.mkdir(exist_ok=True)
frozen_root=Path(__file__).parent/'statistics-perturbation-resume'
manifest_path=frozen_root/'physics-manifest.json'
checkpoint_path=frozen_root/'result.json'
checkpoint_bytes=checkpoint_path.read_bytes()
checkpoint=json.loads(checkpoint_bytes)
assert checkpoint['status'] in ('resource_stop','error')
assert checkpoint['parent_report']==json.loads(manifest_path.read_text())['parent_report']
assert all(row['passed'] for row in checkpoint['checks'])
handoff_path=Path(__file__).parent/'statistics-gradient-handoff.json'
handoff=json.loads(handoff_path.read_text())
assert handoff['checkpoint_report']['sha256']==hashlib.sha256(checkpoint_bytes).hexdigest()
pilot_path=Path(__file__).parent/'statistical-forward-gradient/result.json'
pilot=json.loads(pilot_path.read_text())
assert pilot['status']=='passed' and pilot['gradient_matches_parent_vjp']
verification_path=Path(__file__).parent/'forward-gradient-targeted-verification.json'
assert json.loads(verification_path.read_text())['status']=='passed' 
manifest=json.loads(manifest_path.read_text())
parent=Path(manifest['parent_report']['path'])
assert hashlib.sha256(parent.read_bytes()).hexdigest()==manifest['parent_report']['sha256']
prior=json.loads(parent.read_text())
assert prior['status']=='resource_stop' and all(check['passed'] for check in prior['checks'])
physics=(frozen_root/'physics').resolve()
for name,digest in {**manifest['physics_source_sha256'],**manifest['native_extensions']}.items():
    assert hashlib.sha256((physics/name).read_bytes()).hexdigest()==digest
sys.path.insert(0,str(physics))
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
import veros
from veros.adjustment import ImplicitResponse
from benchmarks.ad_demos import research
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.finite_response import forward_value_and_grad
from benchmarks.ad_demos.provenance import collect,ROOT
from benchmarks.ad_demos.__main__ import write_result

assert Path(veros.__file__).resolve().is_relative_to(physics)
path=root/'result.json'
assert not path.exists()
config=dict(prior['config'],artifact_directory=str(root))
started=time.perf_counter()
provenance=collect(config)
assert provenance['versions']==prior['provenance']['versions']
assert provenance['runtime']==prior['provenance']['runtime']
assert provenance['native_extensions']==manifest['native_extensions']
contents={name:(physics/name if name.startswith('veros/') else ROOT/name).read_bytes() for name in provenance['source_sha256']}
sources={name:hashlib.sha256(raw).hexdigest() for name,raw in contents.items()}
def numerical(p):
    return {name:digest for name,digest in p.items() if name.startswith('veros/') or name in
            ('benchmarks/ad_demos/research_ocean.py','benchmarks/ad_demos/adjusted_basin.py','benchmarks/ad_demos/responses.py')}
assert numerical(sources)==numerical(prior['provenance']['source_sha256'])
provenance['source_sha256']=sources
source_root=root/'sources'
source_root.mkdir(exist_ok=True)
archive=source_root/(hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()+'.zip')
if not archive.exists():
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as target:
        for name,raw in sorted(contents.items()):target.writestr(name,raw)
provenance['source_snapshot']=str(archive)
report=dict(status='running',demo='perturbation_statistics',config=config,provenance=provenance,
            probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            parent_report=manifest['parent_report'],physics_manifest=dict(path=str(manifest_path),sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest()),
            numerical_sources_match_parent=True,root_reuses=[],warm_starts=[],forward_reuses=[],forward_evaluations=[],root_snapshots={},jvp_reuses=[])
report.update(handoff_report=dict(path=str(handoff_path),sha256=hashlib.sha256(handoff_path.read_bytes()).hexdigest()),
              checkpoint_report=dict(path=str(checkpoint_path),sha256=hashlib.sha256(checkpoint_bytes).hexdigest()),
              derivative_pilot=dict(path=str(pilot_path),sha256=hashlib.sha256(pilot_path.read_bytes()).hexdigest()),
              derivative_verification=dict(path=str(verification_path),sha256=hashlib.sha256(verification_path.read_bytes()).hexdigest()),
              reused_check_indices=[],derivative_backend='sequential coordinate JVPs for optimization; original VJP audits retained')
checks=Checks()
engines=[]
def save():
    report.update(seconds=time.perf_counter()-started,checks=checks.items,metrics=checks.metrics)
    write_result(path,report)
checks.on_update=save
save()
candidates=[]
for identifier,reference in {**prior['root_snapshots'],**checkpoint['root_snapshots']}.items():
    snapshot=Path(reference['path'])
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==reference['sha256']
    with np.load(snapshot) as data:arrays={name:data[name] for name in data.files}
    candidates.append((identifier,arrays,reference))

def persist(result):
    key=hashlib.sha256(result['inputs'].tobytes()).hexdigest()
    arrays={name:result[name] for name in ('state','inputs','initial_state','observations')}
    digest=hashlib.sha256(b''.join(np.asarray(arrays[name]).tobytes() for name in arrays)).hexdigest()
    target=root/f'root-{key[:16]}-{digest[:16]}.npz'
    if not target.exists():np.savez_compressed(target,**arrays)
    report['root_snapshots'][key]=dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                                      metadata={name:value for name,value in result.items() if name not in arrays})

original_solve=ImplicitResponse.solve
control_points={}
def controls(adapter,inputs):
    key=adapter,hashlib.sha256(np.asarray(inputs).tobytes()).digest()
    if key in control_points:return control_points[key]
    carry,_=adapter.inputs.unpack(inputs)
    ocean=adapter.prepared.simulation._research_ocean
    result=[]
    for name,scale,index in [('heat_mean',20,0),('heat_seasonal',20,1),('salt_mean',3.5e-6,2),('salt_seasonal',3.5e-6,1)]:
        pattern=np.asarray(ocean.patterns[index])
        field=np.asarray(getattr(carry.variables,'research_'+name))[2:-2,2:-2]
        result.append(float(np.sum(field*pattern)/(scale*np.sum(pattern**2))))
    control_points[key]=np.asarray(result)
    return control_points[key]

def solve(self,inputs):
    inputs=np.asarray(inputs)
    key=hashlib.sha256(inputs.tobytes()).digest()
    if self not in engines:engines.append(self)
    if key not in self.cache:
        adapter=self.mapping.__self__
        assert not adapter.prepared._template.settings.enable_partial_cells and adapter.prepared._tracer_closure is None
        assert adapter.period_steps==1440 and len(adapter.phases)==6
        initial=np.asarray(self.initial(inputs))
        eligible=[row for row in candidates if np.array_equal(initial,row[1]['initial_state'])]
        exact=next((row for row in eligible if np.array_equal(inputs,row[1]['inputs'])),None)
        if exact is None and eligible:
            z=controls(adapter,inputs)
            exact=min(eligible,key=lambda row:np.linalg.norm(controls(adapter,row[1]['inputs'])-z))
        if exact is not None:
            identifier,old,reference=exact
            same_inputs=np.array_equal(inputs,old['inputs'])
            residual=self.norm(old['state']-np.asarray(self.mapping(old['state'],inputs)))
            if residual<self.tolerance*.1:
                observations=np.asarray(self.observe(old['state'],inputs))
                if same_inputs:np.testing.assert_allclose(observations,old['observations'],rtol=1e-11,atol=1e-11)
                metadata=dict(reference['metadata']) if same_inputs else {}
                self.cache[key]=dict(metadata,state=old['state'].copy(),inputs=inputs.copy(),initial_state=initial.copy(),
                                     observations=observations,residual=residual,converged=True,warm_start=True,
                                     stopping='verified_saved_state',iterations=0,residual_history=[residual],newton_solves=[])
                if 'stability_solver' in metadata:self.last_stability=metadata['stability_solver']
                report['root_reuses'].append(dict(parent_snapshot=reference,current_residual=residual,
                                                  same_inputs=bool(same_inputs),same_initial_coordinates=True,
                                                  diagnostics_reused=bool('spectral_radius' in metadata)))
                save()
            else:
                old_key=hashlib.sha256(old['inputs'].tobytes()).digest()
                if old_key not in self.cache:
                    if len(self.cache)>=3:self.cache.pop(next(iter(self.cache)))
                    self.cache[old_key]=dict(reference['metadata'],**old)
                report['warm_starts'].append(dict(parent_snapshot=reference,current_residual=residual,requested_controls=controls(adapter,inputs).tolist()))
                save()
    result=original_solve(self,inputs)
    if result['converged']:persist(result)
    save()
    return result
ImplicitResponse.solve=solve

original_jvp=ImplicitResponse.jvp
products={}
def fingerprint(value):
    value=np.asarray(value)
    return value.shape,value.dtype.str,hashlib.sha256(value.tobytes()).hexdigest()
def jvp(self,inputs,direction):
    state=self._state(inputs)
    key=self,fingerprint(inputs),fingerprint(state),fingerprint(direction)
    if key in products:
        report['jvp_reuses'].append(dict(inputs_sha256=key[1][2],state_sha256=key[2][2],direction_sha256=key[3][2]))
        save()
        return products[key].copy()
    value=original_jvp(self,inputs,direction)
    products[key]=np.asarray(value).copy()
    return value
ImplicitResponse.jvp=jvp

original_forward=Response.forward_statistics
frozen_thresholds=np.asarray(prior['metrics']['climate_event_thresholds'])
def forward(self,z,*,seed=0,doubled=False,realized=False):
    # A continuation retains the parent's declared event thresholds.
    np.testing.assert_allclose(self.thresholds,frozen_thresholds,rtol=0,atol=1e-10)
    self.thresholds=jnp.asarray(frozen_thresholds)
    checks.metrics['climate_event_thresholds']=frozen_thresholds.tolist()
    assert checks.metrics['model_settings']==prior['metrics']['model_settings']
    request=dict(full_controls=np.asarray(self.full(z)).tolist(),seed=seed,doubled=doubled,realized=realized,
                 thresholds=frozen_thresholds.tolist(),window_steps=self.window_steps,burnin_steps=self.burnin_steps,
                 n_windows=self.windows*(2 if doubled else 1))
    for label,records in [('parent',prior['forward_evaluations']),('current',report['forward_evaluations'])]:
        for index,old in enumerate(records):
            if all(old[name]==value for name,value in request.items()):
                report['forward_reuses'].append(dict(source=label,row=index,request=request))
                save()
                return np.asarray(old['statistics'])
    begin=time.perf_counter()
    value=np.asarray(original_forward(self,z,seed=seed,doubled=doubled,realized=realized))
    report['forward_evaluations'].append(dict(**request,statistics=value.tolist(),seconds=time.perf_counter()-begin))
    save()
    return value
Response.forward_statistics=forward

assert checkpoint['config']==dict(prior['config'],artifact_directory=str(frozen_root))
assert checkpoint['metrics']['model_settings']==prior['metrics']['model_settings']
np.testing.assert_array_equal(checkpoint['metrics']['climate_event_thresholds'],frozen_thresholds)
from benchmarks.ad_demos.triage import _statistical_program
with zipfile.ZipFile(prior['provenance']['source_snapshot']) as old_archive:
    old_contents={name:old_archive.read(name) for name in old_archive.namelist()}
assert _statistical_program(contents)==_statistical_program(old_contents)

def reuse_checks(indices):
    for index in indices:
        row=prior['checks'][index]
        checks.require(row['name'],row['passed'],row['detail'])
        report['reused_check_indices'].append(index)
    save()

def validate(self,point,checks_arg):
    assert checks_arg is checks
    np.testing.assert_array_equal(point,np.zeros(4))
    self.thresholds=jnp.asarray(frozen_thresholds)
    values=np.asarray(self.values(point))
    np.testing.assert_allclose(values,prior['checks'][9]['detail']['provider'],rtol=1e-11,atol=1e-11)
    checks.metrics.update(prior['metrics'])
    reuse_checks(range(11))
Response.validate=validate
original_audit=Response.audit
audit_calls=0
def audit(self,loss,point,checks_arg,forward_loss=None):
    global audit_calls
    audit_calls+=1
    if audit_calls>2:return original_audit(self,loss,point,checks_arg,forward_loss)
    assert checks_arg is checks
    np.testing.assert_array_equal(point,np.zeros(4))
    indices=range(11,17) if audit_calls==1 else range(26,32)
    value=float(loss(point))
    gradient=jnp.asarray(prior['checks'][12 if audit_calls==1 else 27]['detail'])
    reuse_checks(indices)
    return value,gradient
Response.audit=audit

old_heat=next(row for row in prior['checks'] if row['name']=='admissible forcing norm')['detail']
old_history=next(row for row in prior['checks'] if row['name']=='bounded heat redistribution improves')['detail']
assert np.all(np.diff(old_history)<0)
original_descend=research.descend
descent_calls=0
def descend(function,point,**kwargs):
    global descent_calls
    descent_calls+=1
    if descent_calls!=1:
        assert descent_calls==2
        saved=checkpoint['metrics']['perturbation_checkpoints']['event']
        assert saved['stage'] in ('accepted','gradient','complete')
        iteration=saved['iteration']
        assert 0<=iteration<=8
        prefix=saved['history'] if saved['stage']=='accepted' else saved['history'][:-1]
        assert len(prefix)==iteration
        on_iteration=kwargs.pop('on_iteration')
        def continued(measurement):
            item=dict(measurement,iteration=measurement['iteration']+iteration,
                      history=prefix+measurement['history'],
                      accepted_steps=saved.get('accepted_steps',[])+measurement['accepted_steps'])
            on_iteration(item)
        kwargs.update(iterations=8-iteration,on_iteration=continued,value_and_grad_fn=forward_value_and_grad(function))
        report['event_checkpoint_reuse']=dict(checkpoint=saved,remaining_iterations=8-iteration)
        np.testing.assert_allclose(float(function(jnp.asarray(saved['controls']))),saved['loss'],rtol=1e-11,atol=1e-13)
        save()
        fit,history=original_descend(function,jnp.asarray(saved['controls']),**kwargs)
        save()
        return fit,prefix+history
    fit=jnp.asarray(old_heat)
    current=float(function(fit))
    np.testing.assert_allclose(current,old_history[-1],rtol=1e-8,atol=1e-11)
    kwargs['diagnostics'].update(method='recorded parent optimization',stopping='completed_parent_stage',
                                  accepted_iterations=len(old_history)-1,parent_stage_reused=True)
    report['completed_heat_stage_reuse']=dict(controls=old_heat,history=old_history,current_loss=current,
                                             parent_check_names=['bounded heat redistribution improves','admissible forcing norm'])
    kwargs['on_iteration'](dict(stage='complete',iteration=len(old_history)-1,controls=old_heat,
                                history=old_history,loss=current,parent_stage_reused=True))
    save()
    return fit,list(old_history)
research.descend=descend
original_constrained=research.constrained_minimum
def constrained(function,point,**kwargs):
    return original_constrained(function,point,value_and_grad_fn=forward_value_and_grad(function),**kwargs)
research.constrained_minimum=constrained

try:
    research.run('perturbation_statistics',config,checks)
    report.update(status='passed' if all(check['passed'] for check in checks.items) else 'failed',completed_case=True)
except Exception as error:
    report.update(status='error',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
for engine in engines:
    for result in engine.cache.values():
        if result['converged']:persist(result)
report['scope']='Continuation of the same forced dissipative basin statistical perturbation case on frozen parent Veros sources and native extensions. The original budgets, thresholds, derivative checks, targets, and selected-branch gates remain. Current host drivers add stage progress and sequential coordinate JVP optimization gradients; original VJP audits are retained from the source-matched parent or freshly evaluated. Parent baseline checks, saved roots, the completed heat search, an accepted event checkpoint, and matching forward records are verified and reused. Changed-start results retain their independently solved parent origins. No new independent samples are claimed for reused records.'
save()
