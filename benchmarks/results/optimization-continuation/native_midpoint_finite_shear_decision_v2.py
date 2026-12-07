"""Record the independently reconstructed finite-shear prediction decision."""
import hashlib
import json
from pathlib import Path

B = Path(__file__).resolve().parent
OUT = B/'native-midpoint-finite-shear-decision-v2.json'
assert not OUT.exists()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    path = B/name
    data = json.loads(path.read_text())
    for key in ('producer','specification'):
        if key in data: assert ref(data[key]['path']) == data[key]
    return data,ref(path)


raw,raw_ref = read('native-midpoint-finite-shear-v2-cpu/result.json')
proof,proof_ref = read('native-midpoint-finite-shear-saved-v2.json')
derivative,derivative_ref = read('native-midpoint-ad-hour-decision-v1.json')
failed,failed_ref = read('native-midpoint-finite-shear-v1-cpu/result.json')
assert raw['status'] == 'measured' and raw['new_native_steps'] == 2048
assert proof['status'] == 'verified' and proof['physical_pairs_checked'] == 2048
assert failed['status'] == 'failed' and failed['new_native_steps'] == 0 and 'cpu_affinity' in failed['error']
costs = {}
for stage,name in [('runtime_admission_failure','native-midpoint-finite-shear-v1-guard.json'),
                   ('ordinary_trials','native-midpoint-finite-shear-v2-guard.json'),
                   ('independent_reconstruction','native-midpoint-finite-shear-saved-v2-guard.json')]:
    data,item = read(name)
    assert 'stop_reason' not in data and 'status' not in data
    costs[stage] = dict(report=item,**data)
decision = dict(version=2,status='verified',producer=ref(__file__),ordinary_trials=raw_ref,verification=proof_ref,
    sensitivity_decision=derivative_ref,prior_zero_step_runtime_failure=failed_ref,
    finite_trial_passes=proof['finite_trial_passes'],prediction=proof['prediction'],Taylor_order=proof['Taylor_order'],
    original_temporal_source_gates_pass=proof['original_temporal_source_gates_pass'],
    numerical_effect_error_per_initial_bank=proof['numerical_effect_error_per_initial_bank'],
    finite_trial_criteria=proof['finite_trial_criteria'],
    finding='The independently reconstructed ordinary trials resolve the accuracy of the full-hour mixing-work derivative for +0.005/+0.01 log initial shear, with original-resolution refinement of the larger trial. Read finite_trial_passes for the separately declared10% finite-effect budget.',
    scope=proof['scope'],
    next_action='Test the nonnegative-bank boundary before expanding physical scope. Derive the small-bank feedback gain from saved initial N/shear and distinguish a removable division by incoming nominal viscosity from loss of an admissible mean-energy root. Use one native14.0625s zero-bank/strict-positive-side preflight and an independent scalar/column limit, with original physical/root/source criteria and bounded costs. An absolute-coefficient root is a candidate only if that limit is admissible; preserve the current positive-bank policy and all evidence. No longer integration, global preparation or fitting follows this finite trial alone.',
    preserved='Original implementation plan, scientific criteria and35matrix outcomes unchanged. This finite-trial budget is new and local; no uncertainty-scale inference or optimizer success follows. Original signed/coarse-hour/grid/annual/BE/source-order/solver/loader/counter failures and scoped unsheared evidence remain. The zero-step CPU-affinity admission failure is preserved separately.',
    costs=costs,total_guarded_seconds=sum(r['resource_budget']['seconds'] for r in costs.values()),
    maximum_sampled_process_tree_mib=max(r['resource_budget']['sampled_peak_process_tree_mib'] for r in costs.values()),
    ordinary_native_steps=2048,AD_calls=0,independently_reconstructed_physical_pairs=2048,
    decision='Finite shear prediction passes its explicitly scoped budget; proceed to a nonnegative-bank boundary discriminator.' if proof['finite_trial_passes'] else 'Finite shear prediction fails its explicitly scoped budget; separate curvature and time error before another trial.')
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({k:decision[k] for k in ('status','finite_trial_passes','total_guarded_seconds','decision')}))
