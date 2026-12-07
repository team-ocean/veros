"""Record independently verified local midpoint sensitivities and admission."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'native-midpoint-ad-preflight-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    path=B/name;data=json.loads(path.read_text())
    for key in ('producer','specification'):
        if key in data:assert ref(data[key]['path'])==data[key]
    return data,ref(path)


parent,parent_ref=read('native-midpoint-ad-preflight-v1-cpu/result.json')
verified,verified_ref=read('native-midpoint-ad-preflight-saved-v1.json')
hour,hour_ref=read('native-midpoint-hour-decision-v1.json')
assert parent['status']=='measured' and parent['native_evaluations']==17 and parent['AD_calls']==4
assert verified['status']=='verified' and verified['physical_endpoints']==13 and verified['FD_groups_checked']==36 and verified['derived_allocation_checks']==18
costs={}
for stage,name in [('native_local_products','native-midpoint-ad-preflight-v1-guard.json'),
                   ('independent_reconstruction','native-midpoint-ad-preflight-saved-v1-guard.json')]:
    data,item=read(name);assert 'status' not in data and 'stop_reason' not in data
    costs[stage]=dict(report=item,**data)
allocation=verified['allocation_derivatives_per_initial_bank']
production=allocation[1][2]
retained=(production-allocation[0][2]-allocation[2][2])/production
decision=dict(version=1,status='verified',producer=ref(__file__),local_products=parent_ref,verification=verified_ref,native_hour_decision=hour_ref,
    policy=parent['policy']['helper'],primitive=parent['policy']['primitive'],
    finding='Native midpoint local JVP/VJP and original-scale finite differences agree for initial logenergy, logstratification and logshear across92physical output features. All13saved physical endpoints pass independent control/EOS/native-equation/source/energy checks; all145baseline fields replay exactly.',
    product_summary=dict(JVPs=3,VJPs=1,original_FD_scales=[1e-3,3e-4],feature_group_checks=36,
        derived_allocation_checks=18,maximum_transpose_absolute_error=verified['maximum_transpose_absolute_error'],
        maximum_feature_group_criterion_fraction=max(max(r['group_criterion_fractions']) for r in verified['FD_results']),
        maximum_allocation_FD_error_per_initial_bank=max(max(r['allocation_absolute_errors_per_initial_bank']) for r in verified['FD_results'])),
    allocation_derivative_rows=verified['allocation_derivative_rows'],allocation_derivative_columns=['log_initial_TKE','log_initial_stratification','log_initial_zonal_shear'],
    allocation_derivatives_per_initial_bank=allocation,marginal_shear_production_retained_in_TKE_fraction=retained,
    interpretation='At the tested small perturbations, more initial shear increases physical production and mixing work. About94%of marginal extra production remains in TKE over the first14.0625sstep, so a local derivative cannot establish its later allocation. Native source/root differentiation is locally coherent, enabling a complete-hour sensitivity test.',
    scope='One14.0625snative midpoint step in the same homogeneous stable uncapped positive-bank linear-EOS fixture, with original E/N controls and added shear plus U/Vresponses. Original first60response semantics and derivative tolerances retained. Incoming nominal viscosity normalizes tracer coefficients; bounded sink-only factor semantics remain separate.',
    next_action='Specify exact256step one-hour response derivatives for the same three controls and92features. Reuse native_finite_energy_coupled_feedback_ad_hour_v2.py checkpoint/control machinery, full145field carry, binomial16RAM schedule and authoritative forward/recompute/reverse counters. Require three JVPs, complete checkpoint VJP, original1e-3/3e-4FDgroups and independent physical reconstruction of3072ordinary perturbed native transitions. Reuse existing scoped reverse compiler workaround only with its original provenance/validation; no matrix/physics criterion relaxation.',
    preserved='Local derivative success establishes no native midpoint full-hour derivative, useful optimizer-scale update or default/global physical adoption. Original coarse temporal and32iteration/loader failures, BE/source-order/signed/hourly/grid/annual failures,35matrix outcomes and scoped unsheared AD remain unchanged.',
    costs=costs,total_guarded_seconds=sum(r['resource_budget']['seconds'] for r in costs.values()),
    maximum_sampled_process_tree_mib=max(r['resource_budget']['sampled_peak_process_tree_mib'] for r in costs.values()),
    native_evaluations=17,ordinary_primal_or_FD_steps=13,AD_calls=4,independently_reconstructed_physical_pairs=13,
    decision='Local native energy/stratification/shear sensitivities verified; proceed to separately specified complete-hour checkpoint products. Goal remains active and incomplete.')
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({n:decision[n] for n in ('status','total_guarded_seconds','maximum_sampled_process_tree_mib','decision')}))
