"""Select verified exact-hour products and preserve their weak-response failure."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent
OUT=B/'native-background-ad-hour-decision-v1.json'
assert not OUT.exists()
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def read(name):return json.loads((B/name).read_text())
a=read('native-background-ad-hour-saved-v1.json');d=read('native-background-weak-response-saved-v3.json')
assert a['status']==d['status']=='verified' and a['complete_hour_derivative_gate_passes'] is False and d['original_gate_passes'] is False
assert a['physical_pairs_checked']==4096 and d['physical_pairs_checked']==512 and d['diagnostic_supports_precision_limitation']
raw=read('native-background-ad-hour-v1-cpu/result.json');assert raw['status']=='measured' and raw['timestep_or_product_evaluations']==6527
failed=[];aux=[]
for sample in a['FD']:
 for i,passed in enumerate(sample['final']['groups_pass']):
  if not passed:
   error=sample['final']['errors'][i];norm=sample['final']['norms'][i];budget=1e-8+.002*norm
   failed.append(dict(control=sample['control'],epsilon=sample['epsilon'],feature_group=i,error=error,norm=norm,budget=budget,error_over_budget=error/budget,relative_error=error/norm))
 bad=[row for row in sample['daily'] if not all(row['groups_pass'])]
 if bad:aux.append(dict(control=sample['control'],epsilon=sample['epsilon'],first_step=bad[0]['step'],last_step=bad[-1]['step'],failed_steps=len(bad),worst_error_over_budget=max(max(e/(1e-8+.002*n) for e,n in zip(row['errors'],row['norms'])) for row in bad)))
assert len(failed)==2 and all(r['control']==3 and r['feature_group']==2 for r in failed)
assert all(all(r['allocation_pass']) for r in a['FD'])
counts=dict(canonical_native_steps=256,timestep_JVP_products=1024,ordinary_original_FD_steps=4096,original_FD_responses=16,checkpoint_sweeps=2,original_timestep_or_product_evaluations=6527,diagnostic_native_steps=512,diagnostic_FD_responses=2,total_timestep_or_product_evaluations=7039,independently_audited_ordinary_pairs=4608,original_terminal_groups_passed=118,original_terminal_groups=120,original_cumulative_allocation_checks_passed=56)
names=['native-background-ad-hour-v1-guard.json','native-background-ad-hour-saved-v1-guard.json','native-background-weak-response-v1-guard.json']+[f'native-background-weak-response-saved-v{i}-guard.json' for i in (1,2,3)]
guards={n:read(n) for n in names}
for n,g in guards.items():
 if n in names[-3:-1]:assert g['status']=='error' and g['returncode']==1
 else:assert 'status' not in g and 'stop_reason' not in g
cost=dict(guarded_seconds=sum(g['resource_budget']['seconds'] for g in guards.values()),maximum_sampled_process_tree_mib=max(g['resource_budget']['sampled_peak_process_tree_mib'] for g in guards.values()),stages={n:g['resource_budget'] for n,g in guards.items()})
items=['native-background-ad-hour-v1-specification.json','native-background-ad-hour-v1-cpu/result.json','native-background-ad-hour-saved-v1.json','native-background-weak-response-v1-specification.json','native-background-weak-response-v1-cpu/result.json']+[f'native-background-weak-response-saved-v{i}.json' for i in (1,2,3)]+names
result=dict(status='verified',producer=ref(__file__),four_control_hour_derivative_gate_passes=False,scientific_decision='Full four-control native V6 hour derivative gate remains failed: two original-scale background-to-physicalTKE comparisons fail despite118other terminal groups, both fullcarry checkpoint contractions and all56cumulative allocation checks passing. The separately declared1percent diagnostic supports precision-limited ordinary differences without replacing the failed scales or proving the exact error source.',scope='Stable linearEOS, fixedgeometry2x2x4tile, exact256step hour, prescribed heating, finite unrecharged background funds, same four initial logcontrols and208terminal features. No useful finite change, all-input/depletion-boundary derivative or global/nonlinear adoption admitted.',counts=counts,failed_terminal_groups=failed,auxiliary_intermediate_failures=aux,diagnostic=dict(epsilon=.01,physical_TKE_error=d['diagnostic_TKE_error'],physical_TKE_relative_error=d['diagnostic_TKE_relative_error'],error_ratios_to_original_scales=d['error_ratio_to_originals'],groups_passed=sum(d['groups_pass']),allocation_checks_passed=sum(d['allocation_pass']),original_gate_unchanged=True),cost=cost,evidence=[ref(B/n) for n in items],preserved_audit_failures='Diagnostic saved verifierV1 compared experiment archive paths;V2 compared zipbytes including metadata. V3compares all142archive member names/content hashes and all other provenance entries exactly. Both failed audits checked0physical pairs; native diagnostic ran once.',next_action='Use saved step93(first smaller-scale TKE failure) and step256pairs for highprecision independent frozen-moment reconstruction at the exact original perturbations. Test terminal arithmetic versus inherited incoming/coefficient/source error before any complete-hour rerun. If correction removes at least90percent of FD discrepancy, repair the identified moment arithmetic; otherwise localize the coupled tracer/source/root error upstream. Keep original criteria and failures. Bound saved-only diagnostic at60s/1000MiB with0native orADcalls.',goal_state='active and incomplete')
OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(status=result['status'],failed_terminal_groups=failed,cost=cost['guarded_seconds'],peak_mib=cost['maximum_sampled_process_tree_mib'])))
