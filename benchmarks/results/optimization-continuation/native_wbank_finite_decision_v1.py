"""Record the admitted smaller trial alongside the unchanged larger-trial failure."""
import hashlib
import json
from pathlib import Path

B = Path(__file__).resolve().parent
OUT = B / 'native-wbank-finite-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    path = B / name
    data = json.loads(path.read_text())
    for key in ('producer', 'specification', 'parent'):
        if key in data:
            assert ref(data[key]['path']) == data[key]
    return data, ref(path)


joint, joint_ref = read('native-wbank-finite-shear-saved-v1.json')
small, small_ref = read('native-wbank-finite-refinement-saved-v1.json')
assert joint['status'] == small['status'] == 'verified'
assert not joint['finite_trial_passes'] and small['smaller_radius_admitted']
assert small['original_joint_trial_still_failed']
assert joint['physical_pairs_checked'] == 2048 and small['physical_pairs_checked'] == 1536
assert small['reused_verified_pairs'] == 256
assert small['prediction'][0] == joint['prediction'][0]
assert small['larger_radius_prediction_failure'] == joint['prediction'][1]
assert not joint['prediction'][1]['finite_budget_passes']
assert all(p['direction_passes'] for p in joint['prediction'])
assert joint['original_temporal_source_gates_pass'] and small['original_temporal_source_gates_pass']
assert joint['numerical_effect_budget_passes'] and small['numerical_effect_budget_passes']
costs = {}
for name in ('native-wbank-finite-shear-v1', 'native-wbank-finite-shear-saved-v1',
             'native-wbank-finite-refinement-v1', 'native-wbank-finite-refinement-saved-v1'):
    guard, guard_ref = read(name + '-guard.json')
    assert 'status' not in guard and 'stop_reason' not in guard
    costs[name] = dict(report=guard_ref, **guard['resource_budget'])
decision = dict(
    version=1, status='verified', producer=ref(__file__),
    original_joint_trial=joint_ref, smaller_radius_refinement=small_ref,
    baseline=ref(B/'native-wbank-hour-saved-v2.json'),
    sensitivity=ref(B/'native-wbank-ad-hour-saved-v1.json'),
    prediction=joint['prediction'], Taylor_order=joint['Taylor_order'],
    original_joint_trial_still_failed=True, larger_radius_prediction_still_failed=True,
    smaller_radius_admitted=True,
    numerical_effect_error_fraction_of_prediction=dict(
        smaller=small['numerical_effect_error_per_initial_bank']/small['prediction'][0]['predicted_change_per_initial_bank'],
        larger=joint['numerical_effect_error_per_initial_bank']/joint['prediction'][1]['predicted_change_per_initial_bank']),
    finding='The +0.005 initial log-shear trial predicts hour mixing work within 5.86% and passes its own 256/512/1024 numerical refinement. The +0.01 trial misses by 11.25% and fails the declared 10% prediction budget despite passing physical, temporal and numerical-effect checks. The original joint trial remains failed.',
    scope='One admitted finite change in the homogeneous stable uncapped linear-EOS V4 mixed-empty transported-bank fixture. The 10% prediction, 1% numerical-effect and Taylor-order 1.8 criteria were separately specified for this trial; original physical and 1% bank/order 0.8 temporal/source gates are unchanged. No interval of validity, intermediate-time import prediction, nonlinear-EOS or global adoption follows.',
    new_native_steps=3584, AD_calls=0, independently_reconstructed_new_pairs=3584,
    reused_verified_pairs=256, costs=costs,
    total_guarded_seconds=sum(c['seconds'] for c in costs.values()),
    maximum_sampled_process_tree_mib=max(c['sampled_peak_process_tree_mib'] for c in costs.values()),
    next_action='Use the saved day-one matched global zero-TKE states to reconstruct the prescribed-diffusivity share of consuming buoyancy work and the frozen implicit TKE response with that work externally funded. Distinguish interior background work from surface and nonlinear-EOS terms using the archived source. If funding interior work removes all first-step deficits, admit a native finite background-work-bank pilot; if deficits remain, identify the residual source requirement before a new formulation. No global integration or unchanged positivity audit is admitted.',
    preserved='Implementation plan, original scientific criteria and all 35 matrix outcomes unchanged. Preserve +0.01 and original joint-trial failures, transient import failures, all historical failures and prior policy scopes. Native core sources unchanged. Goal active and incomplete.')
OUT.write_text(json.dumps(decision, indent=2)+'\n')
print(json.dumps({k: decision[k] for k in ('status','smaller_radius_admitted','original_joint_trial_still_failed','total_guarded_seconds','maximum_sampled_process_tree_mib')}))
