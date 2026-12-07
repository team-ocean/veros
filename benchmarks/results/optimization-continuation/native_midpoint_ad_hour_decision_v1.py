"""Record independently verified full-hour midpoint sensitivities and costs."""
import hashlib
import json
from pathlib import Path

B = Path(__file__).resolve().parent
OUT = B / 'native-midpoint-ad-hour-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    path = B / name
    data = json.loads(path.read_text())
    for key in ('producer', 'specification'):
        if key in data:
            assert ref(data[key]['path']) == data[key]
    return data, ref(path)


raw, raw_ref = read('native-midpoint-ad-hour-v1-cpu/result.json')
proof, proof_ref = read('native-midpoint-ad-hour-saved-v1.json')
local, local_ref = read('native-midpoint-ad-preflight-decision-v1.json')
primal, primal_ref = read('native-midpoint-hour-decision-v1.json')
assert raw['status'] == 'measured' and proof['status'] == 'verified'
assert proof['complete_hour_derivative_gate_passes'] and proof['physical_pairs_checked'] == 3072
assert proof['first_intermediate_group_failure'] is None
assert all(all(row['final']['groups_pass']) for row in proof['FD'])
allocation = proof['allocation_derivatives_per_initial_bank']
production = allocation[1][2]
partition = dict(mixing=allocation[0][2]/production, heat=allocation[2][2]/production,
                 remaining_TKE=allocation[3][2]/production)
assert abs(sum(partition.values())-1) < 1e-12
costs = {}
for stage, name in [('native_products', 'native-midpoint-ad-hour-v1-guard.json'),
                    ('independent_reconstruction', 'native-midpoint-ad-hour-saved-v1-guard.json')]:
    data, item = read(name)
    assert 'status' not in data and 'stop_reason' not in data
    costs[stage] = dict(report=item, **data)
decision = dict(version=1, status='verified', producer=ref(__file__), full_hour_products=raw_ref,
    verification=proof_ref, local_decision=local_ref, native_primal_decision=primal_ref,
    policy=raw['policy']['helper'], primitive=raw['policy']['primitive'],
    finding='Complete 256-step native midpoint JVPs and full-carry checkpoint adjoint verify for three initial log controls and 92 physical features. All 36 original-scale final feature groups and 24 derived allocation comparisons pass. Independent reconstruction checks every one of 3072 ordinary perturbed transitions.',
    product_summary=dict(steps=256, controls=3, features=92, original_FD_scales=[1e-3, 3e-4],
        final_feature_group_checks=36, derived_allocation_checks=24, full_carry_fields=145,
        first_intermediate_group_failure=None, checkpoint_schedule='binomial 16 RAM',
        authoritative_hour_counts={k:raw['hour_reverse']['statistics'][k] for k in ('forward_steps','recomputed_steps','reverse_steps')},
        reverse_compiler_options=raw['hour_reverse']['statistics']['reverse_compiler_options']),
    allocation_derivative_rows=proof['allocation_derivative_rows'],
    allocation_derivative_columns=local['allocation_derivative_columns'],
    allocation_derivatives_per_initial_bank=allocation, marginal_extra_shear_production_partition=partition,
    stratification_mixing_derivative=dict(first_step=local['allocation_derivatives_per_initial_bank'][0][1], hour=allocation[0][1]),
    interpretation='In this fixture, the stratification sensitivity of cumulative mixing work changes sign between the first step and the hour. Marginal extra initial shear funds about 22.12% mixing, 77.43% heat and 0.45% remaining TKE over the hour, compared with about 94% retained TKE over the first step. These local derivatives do not yet establish accurate finite-update prediction.',
    scope='Homogeneous stable uncapped positive-bank linear-EOS 2x2x4 tile at Pr=1. Full 145-field carry retained; incoming nominal tracer coefficient normalization and original tolerances unchanged. Scoped reverse-only backend optimization workaround retained.',
    next_action='Separately specify ordinary +0.005/+0.01 log initial shear trials against the verified full-hour mixing-work derivative. Measure finite prediction error, Taylor curvature and numerical refinement of the +0.01 trial at original 256/512/1024 resolutions before interpreting a useful finite change. Retain original physical/temporal/derivative criteria; any finite-effect budget is explicitly scoped to this new trial.',
    preserved='No default/global physical adoption, transported-bank, active-boundary or nonlinear-EOS support. Original 35 matrix outcomes, signed/coarse-hour/grid/annual and source-order/BE/solver/loader/counter failures remain. Other scoped unsheared results retain their own support.',
    costs=costs, total_guarded_seconds=sum(r['resource_budget']['seconds'] for r in costs.values()),
    maximum_sampled_process_tree_mib=max(r['resource_budget']['sampled_peak_process_tree_mib'] for r in costs.values()),
    timestep_or_product_evaluations=raw['timestep_or_product_evaluations'],
    snapshot_bytes=raw['snapshot_bytes'], independently_reconstructed_physical_pairs=3072,
    decision='Full-hour native midpoint sensitivities verified in the stated physical scope; proceed to a bounded ordinary finite-change prediction test. Goal remains active and incomplete.')
OUT.write_text(json.dumps(decision, indent=2)+'\n')
print(json.dumps({k:decision[k] for k in ('status','total_guarded_seconds','decision')}))
