"""Record exact-hour transported-bank products and transient FD limitations."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'native-wbank-ad-hour-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    p=B/name;data=json.loads(p.read_text())
    for key in ('producer','specification'):
        if key in data:assert ref(data[key]['path'])==data[key]
    return data,ref(p)


raw,raw_ref=read('native-wbank-ad-hour-v1-cpu/result.json')
proof,proof_ref=read('native-wbank-ad-hour-saved-v1.json')
curvature,curvature_ref=read('native-wbank-import-curvature-v1.json')
local,local_ref=read('native-wbank-ad-preflight-decision-v1.json')
primal,primal_ref=read('native-wbank-hour-decision-v1.json')
assert raw['status']=='measured' and proof['status']=='verified' and proof['complete_hour_derivative_gate_passes']
assert proof['physical_pairs_checked']==3072 and proof['derived_allocation_checks']==24 and all(all(r['final']['groups_pass']) for r in proof['FD'])
assert curvature['status']=='verified' and curvature['finite_difference_curvature_supported']
failures=[]
for row in proof['FD']:
    for clock in row['daily']:
        for group,passed in enumerate(clock['groups_pass']):
            if not passed:failures.append(dict(control=row['control'],epsilon=row['epsilon'],step=clock['step'],group=group,error=clock['errors'][group],norm=clock['norms'][group]))
assert len(failures)==8 and all(f['control']==2 and f['epsilon']==.001 and f['group']==9 and 101<=f['step']<=108 for f in failures)
costs={}
for stage,name in [('native_complete_hour_products','native-wbank-ad-hour-v1-guard.json'),
                   ('independent_hour_reconstruction','native-wbank-ad-hour-saved-v1-guard.json'),
                   ('saved_transient_discriminator','native-wbank-import-curvature-v1-guard.json')]:
    data,item=read(name);assert 'status' not in data and 'stop_reason' not in data
    costs[stage]=dict(report=item,**data)
allocation=proof['allocation_derivatives_per_initial_bank']
source=allocation[1][2]
partition=dict(mixing=allocation[0][2]/source,heat=allocation[2][2]/source,remaining_TKE=allocation[3][2]/source)
assert abs(sum(partition.values())-1)<1e-12
decision=dict(version=1,status='verified',producer=ref(__file__),native_hour_products=raw_ref,verification=proof_ref,
    transient_curvature=curvature_ref,local_product_decision=local_ref,native_primal_decision=primal_ref,
    policy=raw['policy']['helper'],primitive=raw['policy']['primitive'],
    finding='Exact256step native transported-bank sensitivities verify for three initial logcontrols and156terminal physical features. Complete-carry checkpoint contractions, all60original-scale final feature groups and24cumulative global allocation comparisons pass; all3072ordinary perturbed native transitions independently reconstruct.',
    checkpoint=dict(schedule='binomial16RAM',full_carry_fields=145,counts={n:raw['hour_reverse']['statistics'][n] for n in ('forward_steps','recomputed_steps','reverse_steps')},reverse_compiler_options=raw['hour_reverse']['statistics']['reverse_compiler_options']),
    allocation_derivative_rows=proof['allocation_derivative_rows'],allocation_derivative_columns=local['allocation_derivative_columns'],
    allocation_derivatives_per_initial_bank=allocation,marginal_extra_shear_production_partition=partition,
    stratification_mixing_derivative_per_initial_bank=dict(first_step=local['allocation_derivatives_per_initial_bank'][0][1],hour=allocation[0][1]),
    auxiliary_transient_limit=dict(failures=failures,time_minutes=[101*14.0625/60,108*14.0625/60],
        original_coarse_scale_still_failed=True,finer_scale_passes=True,
        maximum_quadratic_vector_residual_fraction=max(c['epsilon_squared_vector_residual_fraction'] for c in curvature['clocks']),
        maximum_Richardson_original_budget_fraction=max(c['Richardson_error_norm']/c['original_group_budget'] for c in curvature['clocks']),
        interpretation='Only auxiliary imported-energy groups for logshear at0.001fail at steps101-108. Saved vector errors follow epsilon squared and Richardson agrees with the tangent, supporting finite-step truncation near a small transient sensitivity. No original failure is replaced or relabeled; exact-hour final gates are distinct and passed.'),
    interpretation='The stratification sensitivity of cumulative mixing work changes sign between the first step and the hour. Marginal extra shear production over the hour funds about20.90%mixing,73.15%heat and5.95%remaining TKE in this fixture. Correct final sensitivities coexist with a limited transient linearization range.',
    scope='Homogeneous stable uncapped linear-EOS native V4mixed-empty tile atalpha_tke1; full145carry and fixed positive-reference physical observer. Source/work/heat/import blocks describe the terminal step. Cumulative global allocations use endpoint energy budgets; no cumulative per-interface import derivative or every-clock coarse-scale pass is claimed. No signed/nonlinear/global adoption.',
    next_action='Separately specify ordinary+0.005/+0.01log initial shear trials against the verified one-hour mixing-work derivative, preserving the exact mixed-empty input and V4policy. Use the prior finite-shear trial10%prediction/1%numerical-effect budgets only as explicitly declared new V4trial criteria; original derivative and1%bank/order0.8temporal/source gates remain unchanged. Refine the larger trial at original256/512/1024levels and compare both radii/Taylor remainder. Reuse baseline physics and AD evidence, require independent native imported-bank/source/PE/heat recovery, and preserve every failed radius. This targets exact-hour mixing usefulness, not the failed transient import windows.',
    preserved='Original implementation plan, scientific acceptance criteria,35matrix outcomes and all earlier work/failures unchanged. Keep transient0.001import failures, original coarse/signed/BE/source-order/grid/annual/solver/loader/counter/reporting failures and V2/V3scopes. No core native source changes or default/global adoption.',
    costs=costs,total_guarded_seconds=sum(v['resource_budget']['seconds'] for v in costs.values()),
    maximum_sampled_process_tree_mib=max(v['resource_budget']['sampled_peak_process_tree_mib'] for v in costs.values()),
    timestep_or_product_evaluations=raw['timestep_or_product_evaluations'],snapshot_bytes=raw['snapshot_bytes'],independently_reconstructed_physical_pairs=3072,
    decision='Exact-hour native transported-bank derivatives verified; auxiliary transient coarse-scale limitations retained and explained by saved-data curvature evidence. Proceed to a separately specified useful finite-hour change. Goal remains active and incomplete.')
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({k:decision[k] for k in ('status','total_guarded_seconds','maximum_sampled_process_tree_mib','decision')}))
