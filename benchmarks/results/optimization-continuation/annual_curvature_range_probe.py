"""Test the annual amplitudes selected by independently verified local curvature."""
import hashlib,json,os
from pathlib import Path
import time,traceback
os.environ.update(JAX_PLATFORMS='cuda,cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='0.65',XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1')
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_triangular
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
root=Path(__file__).resolve().parent;sp=root/'annual-curvature-range-specification.json';spec=json.loads(sp.read_text());directory=root/'annual-curvature-range-gpu';directory.mkdir(exist_ok=False);started=time.perf_counter()
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
parent=json.loads(checked(spec['parent']).read_text());local=json.loads(checked(spec['localization']).read_text());compat=json.loads(checked(spec['source_compatibility']).read_text());assert json.loads(checked(spec['curvature_verification']).read_text())['status']=='passed'
for name,digest in parent['provenance']['source_sha256'].items():
 actual=ref(name)['sha256']
 if actual!=digest:
  assert name=='benchmarks/ad_demos/triage.py' and actual==compat['current_allowed_sources'][name]
  assert any(x['archived_sha256']==digest and x['restored_AST_identical'] for x in compat['comparisons'])
config=dict(parent['config'],artifact_directory=str(directory));provenance=collect(config,source_directory=directory/'sources')
for name in ('jax','jaxlib','numpy','scipy'):assert provenance['versions'][name]==parent['provenance']['versions'][name]
for name,digest in parent['provenance']['native_extensions'].items():assert ref(name)['sha256']==digest
r=dict(status='running',stage='setup',producer=ref(__file__),specification=ref(sp),parent=spec['parent'],provenance=provenance,checks=[],samples=[],evaluations=[],new_forward_steps=0,new_AD_calls=0,old_baseline_reused=True,original_scales_promoted=False,noisy_fit_performed=False)
def save():
 r['seconds']=time.perf_counter()-started;(directory/'result.json').write_text(json.dumps(r,indent=2)+'\n')
def check(name,passed,detail):
 r['checks'].append(dict(name=name,passed=bool(passed),detail=detail));save();assert passed,name
save()
try:
 ocean=ResearchOcean(dict(config,spinup_steps=0),CASES['calibration_trajectory'])
 with np.load(checked(parent['prepared_state'])) as a:ocean.initial=ocean.prepared.replace_variables(ocean.initial,**{name:jnp.asarray(a[name]) for name in a.files})
 provider=Response(ocean,jnp.array([8,9,4]),config).finite_provider();initial,parameters=provider.controls(jnp.zeros(3),0,0);reference=next(x for x in local['snapshots'] if x['input_step']==1);matches=[]
 with np.load(checked(reference['arrays'])) as a:
  for name,value in initial.variables.items():matches.append(bool(np.array_equal(np.asarray(value),a['baseline_'+name])))
  for diagnostic,variables in initial.diagnostics.items():
   for name,value in variables.items():matches.append(bool(np.array_equal(np.asarray(value),a['baseline_diagnostic_'+diagnostic+'_'+name])))
  assert int(initial.failure_code)==int(a['baseline_carry_failure_code']) and int(initial.failed_iteration)==int(a['baseline_carry_failed_iteration'])
  for name,value in parameters.items():matches.append(bool(np.array_equal(np.asarray(value),a['baseline_parameter_'+name])))
 check('exact full original input including diagnostics and parameters',all(matches),dict(compared_fields=len(matches),model_fields=len(initial.variables.fields())))
 with np.load(checked(parent['linearization'])) as a:baseline,columns,chol=a['values'],a['columns'],a['cholesky']
 def whiten(v):return solve_triangular(chol,np.asarray(v)[:,:60].reshape(-1),lower=True)
 def values(epsilon,label):
  r['stage']=label;r['new_forward_steps']+=360;assert r['new_forward_steps']<=1440;v=np.asarray(provider.values(jnp.asarray([0.,epsilon,0.])));assert np.isfinite(v).all();path=directory/(label+'.npz');np.savez_compressed(path,values=v,controls=np.asarray([0.,epsilon,0.]));r['evaluations'].append(dict(label=label,controls=[0.,epsilon,0.],arrays=ref(path)));save();return v
 previous=None;target=whiten(columns[1])
 for epsilon in spec['scales']:
  plus=values(epsilon,f'plus-{epsilon}');minus=values(-epsilon,f'minus-{epsilon}');central=whiten((plus-minus)/(2*epsilon));errors=np.linalg.norm((central-target).reshape(12,15),axis=1);norms=np.linalg.norm(target.reshape(12,15),axis=1);passes=errors<=1e-8+2e-3*norms
  positive=whiten(plus-baseline)-epsilon*target;negative=whiten(minus-baseline)+epsilon*target;remainder=float(max(np.linalg.norm(positive),np.linalg.norm(negative)));order=None if previous is None or min(remainder,previous[1])<=1e-10 else float(np.log(previous[1]/remainder)/np.log(previous[0]/epsilon));previous=(epsilon,remainder)
  r['samples'].append(dict(epsilon=epsilon,groups_pass=passes.tolist(),group_errors=errors.tolist(),group_norms=norms.tolist(),remainder_norm=remainder,previous_scale_order=order,even_norm=float(np.linalg.norm((positive+negative)/2)),odd_norm=float(np.linalg.norm((positive-negative)/2))));save()
 sample=r['samples'];resolved=all(all(x['groups_pass']) for x in sample) and ((sample[-1]['previous_scale_order'] is not None and sample[-1]['previous_scale_order']>=1.7) or max(x['remainder_norm'] for x in sample)<=1e-10)
 r.update(status='measured',stage='complete',vertical_gate_at_new_scales=bool(resolved),decision='Evaluate the explicit local-curvature range hypothesis on the full annual control curve. Preserve every old/new failed scale. If negative, stop smaller-amplitude testing under this hypothesis and investigate conditioning/error attribution. If positive, remaining wind and fitted-point/withheld gates are still required before noisy inference.')
except Exception as error:r.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:r['device_memory']=jax.devices('gpu')[0].memory_stats();save()
print(json.dumps(dict(status=r['status'],stage=r['stage'],seconds=r['seconds'])),flush=True)
