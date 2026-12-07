"""Admit resolved native one-hour finite-bank physics after verified depletion."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'native-background-hour-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    p=B/name;d=json.loads(p.read_text())
    for n in ('producer','specification','parent'):
        if n in d:assert ref(d[n]['path'])==d[n]
    return d,ref(p)


failed,failed_ref=read('native-background-depletion-v1-cpu/result.json')
prefix,prefix_ref=read('native-background-depletion-saved-v1.json')
hour,hour_ref=read('native-background-hour-saved-v1.json')
assert failed['status']=='failed' and failed['new_native_steps']==0
assert prefix['status']==hour['status']=='verified' and prefix['depletion_prefix_admitted'] and hour['native_hour_accuracy_admitted']
assert hour['pairs_checked']==1792 and hour['new_pairs_audited']==1764 and hour['reused_verified_pairs']==28
costs={}
for n in ('native-background-depletion-v1','native-background-depletion-v2','native-background-depletion-saved-v1','native-background-hour-v1','native-background-hour-saved-v1'):
    guard,item=read(n+'-guard.json')
    if n=='native-background-depletion-v1':assert guard['status']=='error' and guard['returncode']==1
    else:assert 'status' not in guard and 'stop_reason' not in guard
    costs[n]=dict(report=item,**guard['resource_budget'])
decision=dict(version=1,status='verified',producer=ref(__file__),prefix_verification=prefix_ref,hour_verification=hour_ref,
    retained_restore_import_failure=failed_ref,local_native_product_decision=ref(B/'native-background-ad-preflight-decision-v1.json'),
    policy=ref(B/'native_midpoint_background_policy_v6.py'),physical_audit=ref(B/'native_background_pair_audit_v2.py'),
    finding='Exact one-hour native V6limited-heating physics passes original256/512/1024physical allocation/source gates after finite-background exhaustion. All1792transitions have independent150field coverage, with28verified prefix pairs reused and1764new hour-continuation pairs reconstructed. Both reservoirs remain nonnegative without clipping; background flux is zero after the first step at each resolution while physical turbulence continues.',
    temporal_gates=hour['temporal_gates'],source_gates=hour['source_gates'],background_gates=hour['background_gates'],
    finest_allocation=hour['levels'][-1]['allocation'],
    depletion=[dict(steps=l['steps'],first_roundoff_depleted_step=l['first_roundoff_depleted_step'],subsequent_zero_background_flux_steps=len(l['zero_flux_steps']),post_depletion_physical_work_J=l['post_depletion_physical_work_J']) for l in hour['levels']],
    maximum_internal_cap_fraction=max(l['maximum_internal_cap_fraction'] for l in hour['levels']),
    interpretation='Physical mixing/heat/source refinement is near second order and comfortably below original1%initial-physical-bank gates. Background allocation is about0.973order and separately resolves to0.0176%of its own initial funds against the predeclared1%screen. These are distinct accuracy statements. A column-wide limiter exhausts one interface while leaving funds elsewhere unused; physical TKEcontinues funding mixing for the remaining hour. No recharge, clipping or unlimited supply is introduced.',
    scope='Exact3600snative V6homogeneous stable uncapped linear-EOS limited-heating fixture. Actual centered work, source/transport/heat, signed boundary input, both bank balances, energy and inventories independently checked. Original physical gates unchanged; the additional background screen is separately scoped. No hour derivatives, useful finite-hour update, arbitrary-state/active-transition derivative, nonlinear/global adoption or physical background source claim.',
    next_action='Freeze exact256step one-hour V6checkpoint products for the same four initial logcontrols and208terminal physical/background features. Reuse verified local full150carry contractions and the canonical hour primal. Retain original FDscales/group/transpose budgets, complete150carry/binomial16RAM replay, and composition-scoped reverse compiler option0. Independently reconstruct all4096ordinary hour FDtransitions plus cumulative global energy allocations from endpoint budgets. Keep terminal source/work/heat/import observers distinct from cumulative allocations, and retain any auxiliary intermediate-time failures. Use measured local ADand hour-step costs to bound the full batch before launch; do not infer composed products from local admission. No global run or default adoption.',
    preserved='Original plan, acceptance criteria,35matrix outcomes and prior evidence unchanged. V5product, original syntax/loader and current zero-step restore-import failures retained, alongside original signed/global/transient/finite-trial failures. Core/V4/V5/V6sources unchanged. Goal active and incomplete.',
    costs=costs,total_guarded_seconds=sum(c['seconds'] for c in costs.values()),
    maximum_sampled_process_tree_mib=max(c['sampled_peak_process_tree_mib'] for c in costs.values()),
    new_native_steps=1791,reused_prior_native_steps=1,unique_hour_transition_coverage=1792,AD_calls=0)
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({n:decision[n] for n in ('status','total_guarded_seconds','maximum_sampled_process_tree_mib','new_native_steps','maximum_internal_cap_fraction')}))
