"""Admit concurrent native energy funding and select active-limiter products."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'native-background-concurrent-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    p=B/name;d=json.loads(p.read_text())
    for n in ('producer','specification','parent'):
        if n in d:assert ref(d[n]['path'])==d[n]
    return d,ref(p)


raw,raw_ref=read('native-background-concurrent-v1-cpu/result.json')
proof,proof_ref=read('native-background-concurrent-saved-v1.json')
assert raw['status']=='measured' and proof['status']=='verified' and proof['concurrent_bank_primal_admitted'] and proof['native_pairs_checked']==4
primary=json.loads(Path(raw['specification']['path']).read_text())
costs={}
for n in ('native-background-concurrent-v1','native-background-concurrent-saved-v1'):
    guard,item=read(n+'-guard.json');assert 'status' not in guard and 'stop_reason' not in guard
    costs[n]=dict(report=item,**guard['resource_budget'])
decision=dict(version=1,status='verified',producer=ref(__file__),native_result=raw_ref,verification=proof_ref,
    prior_zero_TKE_pilot=primary['prerequisite'],policy=primary['policy'],physical_primitive=primary['primitive'],
    finding='All four14.0625snative concurrent-bank cases independently verify on the exact mixed-empty sheared input with signed surface forcing. Actual centered PE work splits into physical-TKE and background-bank contributions, plus separate boundary input. Midpoint shear, transported physical-bank endpoint/mean, heat, both per-interface bank identities, maximal feasible background flux and complete energy/inventories pass original criteria. No negative reservoir or clipping occurs.',
    cases=proof['cases'],
    maximum_PE_work_residual_J=max(abs(c['PE_work_residual_J']) for c in proof['cases']),
    maximum_total_energy_residual_J=max(abs(c['energy_residual_J']) for c in proof['cases']),
    minimum_total_energy_recovery_bound_J=min(c['recovery_bound_J'] for c in proof['cases']),
    maximum_physical_bank_relative_error=max(c['maximum_physical_bank_relative_error'] for c in proof['cases']),
    maximum_background_bank_relative_error=max(c['maximum_background_bank_relative_error'] for c in proof['cases']),
    maximum_root_residual=max(c['maximum_root_residual'] for c in proof['cases']),
    interpretation='The finite background bank coexists with the native physical shear/source/transport model without duplicating mixing-work charges in this short stable linear-EOS composition. Background mixing remains separately funded; signed surface PE input is not charged to either internal bank. Ample funds admit full flux; limited funds select about14.487% and exhaust interface2 while preserving nonnegative remaining funds elsewhere. The initial background reservoir still has no inferred physical source or recharge.',
    scope='Four short primal steps only. No repeated depletion/active-set transition, temporal accuracy, active-limiter or full-native derivatives, nonlinear/convective physics or global adoption. Existing V4and V5policy sources unchanged.',
    next_action='Use the saved active limited-bank columns for a bounded product preflight of the background limiter. Specify log background funds and physical-coefficient/forcing controls and original finite-difference scales/budgets. Compare JVP/VJP with independently linearized dense CN and finite differences on strictly active and ample branches. The existing feasible bisection supplies no validated implicit derivative. If its branch iteration suppresses budget sensitivity, introduce a separate version with scalar implicit differentiation, preserve all primal values within original tolerances, and repeat the preflight before full-native products. No boundary derivative, unchanged failed rerun or longer integration is admitted.',
    preserved='Original implementation plan, scientific acceptance criteria and all35matrix outcomes unchanged. Preserve original signed/global, transient-import, finite+0.01/joint and all historical failures and prior evidence. Core/V4/V5sources unchanged. Goal active and incomplete.',
    costs=costs,total_guarded_seconds=sum(c['seconds'] for c in costs.values()),
    maximum_sampled_process_tree_mib=max(c['sampled_peak_process_tree_mib'] for c in costs.values()),
    native_steps=4,AD_calls=0,independently_reconstructed_pairs=4,snapshot_bytes=raw['snapshot_bytes'])
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({n:decision[n] for n in ('status','total_guarded_seconds','maximum_sampled_process_tree_mib','maximum_PE_work_residual_J','maximum_total_energy_residual_J')}))
