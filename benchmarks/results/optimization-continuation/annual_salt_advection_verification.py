"""Reconstruct salinity-centered annual wind gates from saved responses."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
root=Path(__file__).resolve().parent

def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
path=root/'annual-salt-advection-gpu/result.json';r=json.loads(path.read_text());assert r['status']=='measured' and r['stage']=='complete';checked(r['producer']);spec=json.loads(checked(r['specification']).read_text());checked(spec['override']);parent=json.loads(checked(r['parent']).read_text());assert all(x['passed'] for x in r['checks']);assert json.loads(checked(spec['preflight']).read_text())['precision_admission'];checked(r['increment_override']['helper']);assert len(r['increment_override']['candidates'])==2
for item in r['increment_override']['candidates']:checked(item['original']);checked(item['variant']);assert item['restoring_changed_statements_matches_original_AST']
checked(spec['salt_override']);checked(spec['salt_generator']);checked(spec['advection_preflight'])
checked(r['salinity_override']['installer']);checked(r['salinity_override']['generator']);checked(r['salinity_override']['candidate']['original']);checked(r['salinity_override']['candidate']['variant']);assert r['salinity_override']['candidate']['restored_AST_identical'];assert r['salinity_override']['temperature_and_direct_enthalpy_operators_identical']
with np.load(checked(r['linearization'])) as a:base=a['values'];tangent=a['tangent'];oldbase=a['old_values'];oldtangent=a['old_tangent'];chol=a['cholesky']
def white(value):return solve_triangular(chol,np.asarray(value)[:,:60].reshape(-1),lower=True)
with np.load(checked(parent['linearization'])) as a:assert np.array_equal(oldbase,a['values']) and np.array_equal(oldtangent,a['columns'][2]) and np.array_equal(chol,a['cholesky'])
assert np.allclose(base,oldbase,rtol=1e-10,atol=1e-9);assert np.allclose(tangent,oldtangent,rtol=1e-5,atol=1e-9)
lookup={x['label']:x for x in r['evaluations']}
with np.load(checked(lookup['increment-baseline']['arrays'])) as a:
 assert np.array_equal(base,a['values']);baseline_convection=a['packed_convection_masks'];baseline_ice=a['packed_ice_masks'];wet=a['maskW'].copy();wet[:2]=wet[-2:]=False;wet[:,:2]=wet[:,-2:]=False;surface_wet=wet[...,-1].copy();wet[...,-1]=False
rows=[];target=white(tangent);norm=np.linalg.norm(target.reshape(12,15),axis=1);previous=None
for sample in r['FD']:
 epsilon=sample['epsilon'];pair=[];activity=[]
 for sign in ('plus','minus'):
  with np.load(checked(lookup[f'increment-{sign}-{epsilon}']['arrays'])) as a:
   pair.append(a['values']);changed_conv=np.unpackbits(a['packed_convection_masks']^baseline_convection,axis=1,count=wet.size).reshape((360,)+wet.shape)&wet;changed_ice=np.unpackbits(a['packed_ice_masks']^baseline_ice,axis=1,count=surface_wet.size).reshape((360,)+surface_wet.shape)&surface_wet;activity.append(dict(sign=sign,convection_cell_steps=int(changed_conv.sum()),ice_cell_steps=int(changed_ice.sum())))
 plus,minus=pair;errors=np.linalg.norm((white((plus-minus)/(2*epsilon))-target).reshape(12,15),axis=1);passes=errors<=1e-8+2e-3*norm
 rp=white(plus-base)-epsilon*target;rm=white(minus-base)+epsilon*target;rem=float(max(np.linalg.norm(rp),np.linalg.norm(rm)));order=None if previous is None or min(rem,previous[1])<=1e-10 else float(np.log(previous[1]/rem)/np.log(previous[0]/epsilon));previous=(epsilon,rem)
 assert np.array_equal(passes,sample['groups_pass']);assert rem==sample['remainder_norm'] and order==sample['previous_scale_order'];np.testing.assert_allclose(errors,sample['group_errors'],rtol=1e-14,atol=1e-17)
 rows.append(dict(epsilon=epsilon,activity=activity,group_errors=errors.tolist(),group_norms=norm.tolist(),all12_groups_pass=bool(passes.all()),remainder_norm=rem,order=order,even_norm=float(np.linalg.norm((rp+rm)/2)),odd_norm=float(np.linalg.norm((rp-rm)/2))))
gate=all(x['all12_groups_pass'] for x in rows) and ((rows[-1]['order'] is not None and rows[-1]['order']>=1.7) or max(x['remainder_norm'] for x in rows)<=1e-10);assert gate==r['wind_original_criterion_resolved'];assert r['new_tangent_steps']==360 and r['new_forward_steps']==2160
result=dict(status='passed',producer=ref(__file__),parent=ref(path),guard=ref(root/'annual-salt-advection-gpu-guard.json'),preflight=spec['preflight'],checks=r['checks'],samples=rows,baseline_whitened_change=float(np.linalg.norm(white(base-oldbase))),tangent_whitened_change=float(np.linalg.norm(white(tangent-oldtangent))),annual_Taylor_gate_passed=bool(gate),production_sources_changed=False,noisy_fit_performed=False,new_ocean_steps=0,decision=('The salinity-advection/increment candidate passes the unchanged annual wind gate. Fresh other-control, native transpose and unchanged-prior gates remain before adoption or inference.' if gate else 'Salinity-advection centering is insufficient for the unchanged annual wind gate. Preserve all source/annual and prior failures and stop this stand-alone candidate without new scale/prior/noise tuning. No production adoption, noisy fit or matrix promotion follows.'))
(root/'annual-salt-advection-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
