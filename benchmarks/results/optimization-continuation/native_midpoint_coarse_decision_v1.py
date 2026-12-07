"""Preserve coarse nonlinear failure, verified repair and next native batch."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'native-midpoint-coarse-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    p=B/name;data=json.loads(p.read_text())
    for key in ('producer','specification'):
        if key in data:assert ref(data[key]['path'])==data[key]
    return data,ref(p)


diagnosis,diagnosis_ref=read('native-midpoint-coarse-solver-v1.json')
verified,verified_ref=read('native-midpoint-solver-saved-v3.json')
primal,primal_ref=read('native-midpoint-production-solver-v2-cpu/result.json')
previous,previous_ref=read('native-midpoint-production-decision-v1.json')
assert diagnosis['status']=='verified_failure' and verified['status']=='verified' and verified['fine_carry_bitwise_preserved']
assert primal['status']=='measured' and primal['native_steps']==2
coarse=next(r for r in verified['cases'] if r['label']=='hourly_shear')
fine=next(r for r in verified['cases'] if r['label']=='predicted_shear')
costs={}
for stage,name in [('coarse_native_attempt','native-midpoint-production-hourly-v1-guard.json'),
                   ('independent_failure_attribution','native-midpoint-coarse-solver-v1-guard.json'),
                   ('native_iteration_repair','native-midpoint-production-solver-v2-guard.json'),
                   ('preserved_verifier_loader_failure','native-midpoint-solver-saved-v2-guard.json'),
                   ('independent_repair_verification','native-midpoint-solver-saved-v3-guard.json')]:
    data,item=read(name);assert 'status' not in data and 'stop_reason' not in data
    costs[stage]=dict(report=item,**data)
decision=dict(version=1,status='verified',producer=ref(__file__),previous_native_mechanism=previous_ref,
    coarse_failure_attribution=diagnosis_ref,repaired_native_primal=primal_ref,verification=verified_ref,
    policy=primal['policy']['helper'],coarse_summary=coarse['summary'],fine_summary=fine['summary'],
    finding='The coarse native discrepancy was nonlinear iteration truncation. Independent equations/source and energy moments were faithful at the supplied coefficient, while the coupled root/bank identity failed. An evidence-selected coarse-only512iteration budget repairs the native root without changing the fine map or scientific criteria.',
    failure=dict(root_relative_error=diagnosis['native_root_relative_error'],bank_relative_error=diagnosis['native_bank_relative_error'],
                 local_iteration_spectral_radius=diagnosis['local_iteration_spectral_radius'],
                 first_iteration_residual_below_1e_14=diagnosis['first_iteration_residual_below_1e_14'],selected_coarse_iterations=512),
    repair='PolicyV2 keeps32iterations for original fine levels and uses512for the coarse comparison. This count follows the predeclared saved-replay selection rule. All145fine endpoint fields replay bitwise; the coarse step matches the independently verified column and passes original dense/source/root/PE/energy criteria.',
    scope='Same process-local homogeneous positive-bank uncapped linear-EOS2x2x4tile. Solver repair establishes discrete mechanics, not3600stime accuracy. The coarse PE/heat still differ36.23%/126.81%bank versus the finest column. No new native full-hour, derivative or default/global support.',
    next_action='Run native common-hour validation with policyV2 at original256/512/1024levels. Reuse the verified first fine pair and verified coarse pair from solverV2, so at most1791new native steps are needed. Preserve all145fields every step; use frozen native midpoint audit and original temporal/source gates, plus parity with saved column trajectories. Admit no native AD until the full native hour passes independent physics and unchanged accuracy checks.',
    preserved='Keep V1coarse32iteration root failure, V2verifier loader failure and all earlier temporal, signed/hourly/grid/annual failures. V3verification only adds ast to loader globals. Old native fine and zero-source mechanism evidence retains scope.',
    costs=costs,total_guarded_seconds=sum(r['resource_budget']['seconds'] for r in costs.values()),
    maximum_sampled_process_tree_mib=max(r['resource_budget']['sampled_peak_process_tree_mib'] for r in costs.values()),
    new_native_steps=3,AD_calls=0,independent_column_map_calls=diagnosis['column_map_calls'],
    decision='Coarse solver implementation failure is independently diagnosed and repaired; original coarse time failure remains. Proceed to admitted native refined-hour batch. Goal remains active and incomplete.')
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({n:decision[n] for n in ('status','total_guarded_seconds','maximum_sampled_process_tree_mib','decision')}))
