"""Retain the V5 derivative failure and admit the separate implicit limiter."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'background-limiter-products-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    p=B/name;d=json.loads(p.read_text())
    for n in ('producer','specification','parent'):
        if n in d:assert ref(d[n]['path'])==d[n]
    return d,ref(p)


failure,failure_ref=read('background-limiter-products-saved-v1.json')
fixed,fixed_ref=read('background-limiter-products-saved-v2.json')
parity,parity_ref=read('native-background-implicit-primal-saved-v1.json')
loader,loader_ref=read('background-limiter-products-v1-cpu/result.json')
assert loader['status']=='failed' and loader['operator_evaluations']==loader['AD_calls']==0
assert failure['status']==fixed['status']==parity['status']=='verified'
assert not failure['limiter_products_admitted'] and fixed['limiter_products_admitted'] and parity['V5_primal_parity_passes']
assert all(c['bitwise'] for c in parity['V5_bitwise_primal_cases'])
costs={}
for n in ('background-limiter-products-v1','background-limiter-products-v2','background-limiter-products-saved-v1','background-limiter-products-v3','background-limiter-products-saved-v2','native-background-implicit-primal-v1','native-background-implicit-primal-saved-v1'):
    guard,item=read(n+'-guard.json');assert 'status' not in guard and 'stop_reason' not in guard
    costs[n]=dict(report=item,**guard['resource_budget'])
ratio=lambda rows:max(e/(1e-8+.002*n) for c in rows for row in c['FD'] for e,n in zip(row['errors'],row['norms']))
decision=dict(version=1,status='verified',producer=ref(__file__),
    V5_negative_product_verification=failure_ref,V6_product_verification=fixed_ref,V6_native_primal_verification=parity_ref,
    retained_loader_failure=loader_ref,
    V5_policy=ref(B/'native_midpoint_background_policy_v5.py'),V6_policy=ref(B/'native_midpoint_background_policy_v6.py'),
    finding='V5feasible bisection erases active background-budget sensitivity: selected-factor log-budget derivative is0 versus independent0.144875. Ample branches pass but limited branches fail analytic/FD and independent reverse gates. Separate V6scalar implicit differentiation passes all144original-scale feature FDgroups,72analytic groups and independent reverse contractions on four saved cases. All150native endpoint fields are bitwise identical to V5in four replayed cases, and complete original physical audits pass.',
    V5_failures=dict(analytic_groups=sum(not p for c in failure['cases'] for row in c['analytic'] for p in row['groups_pass']),FD_groups=sum(not p for c in failure['cases'] for row in c['FD'] for p in row['groups_pass']),independent_reverse_cases=sum(not c['independent_transpose_passes'] for c in failure['cases'])),
    V6_maximum_FD_budget_fraction=ratio(fixed['cases']),
    V6_maximum_independent_transpose_error=max(c['independent_transpose_absolute_error'] for c in fixed['cases']),
    active_factor_log_bank_derivatives=[dict(label=c['label'],V5_actual=c['actual_factor_log_bank_derivative'][0],independent=c['independent_factor_log_bank_derivative'][0],V6_actual=next(x for x in fixed['cases'] if x['label']==c['label'])['actual_factor_log_bank_derivative'][0]) for c in failure['cases'] if c['label'].startswith('limited')],
    native_primal_bitwise_cases=parity['V5_bitwise_primal_cases'],
    interpretation='A converged feasible search is insufficient as a differentiation rule. The scalar active constraint supplies the missing response of mixing flux to available work; the unchanged bisection still selects primal values. The repair makes the background suboperator differentiable on the tested smooth branches without changing recorded native primal physics.',
    scope='Four saved concurrent states,3log controls of available background work/frozen physical diffusivity/signed surface heat-flux amplitude and84features. Strictly active and ample branches only. Physical diffusivity is an input here; full coupled physical-root/native products remain unverified. No empty-bank/branch-boundary or transition derivative, temporal accuracy, nonlinear/global adoption or background source interpretation.',
    next_action='Freeze a V6full-native one14.0625sproduct preflight at the exact limited-heating concurrent input. Use four fixed-pattern logcontrols: initial physical TKE, stratification, zonal shear and background funds. Retain original1e-3/3e-4FD scales,1e-8+.002norm groups and transpose budgets, fixed positive-reference observers, full150carry, complete primal replay and independent physics for17ordinary baseline/perturbed pairs. Start with the log-background JVP as mechanism admission before remaining products. Reuse the established native-product procedure and composition-scoped compiler checks. Do not infer full-native or boundary derivatives from the suboperator pass; no longer run before local admission.',
    preserved='Original plan, scientific criteria,35matrix outcomes and all prior evidence unchanged. V5active product failures and initial module-loader failure retained. Original signed/global, transient-import, finite+0.01/joint and historical failures remain. Native core/V4/V5sources unchanged; V6is separate. Goal active and incomplete.',
    costs=costs,total_guarded_seconds=sum(c['seconds'] for c in costs.values()),
    maximum_sampled_process_tree_mib=max(c['sampled_peak_process_tree_mib'] for c in costs.values()),
    new_native_steps=4,operator_evaluations=136,operator_AD_calls=32,independent_ordinary_evaluations=104,
    full_native_AD_calls=0)
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({n:decision[n] for n in ('status','V5_failures','V6_maximum_FD_budget_fraction','total_guarded_seconds','maximum_sampled_process_tree_mib')}))
