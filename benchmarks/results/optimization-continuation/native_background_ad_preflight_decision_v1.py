"""Admit local full-native V6 products and select a matched depletion prefix."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'native-background-ad-preflight-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    p=B/name;d=json.loads(p.read_text())
    for n in ('producer','specification','parent'):
        if n in d:assert ref(d[n]['path'])==d[n]
    return d,ref(p)


raw,raw_ref=read('native-background-ad-preflight-v1-cpu/result.json')
proof,proof_ref=read('native-background-ad-preflight-saved-v2.json')
assert raw['status']=='measured' and proof['status']=='verified' and proof['full_native_products_admitted']
assert proof['physical_pairs']==17 and proof['feature_group_checks']==120 and proof['derived_allocation_checks']==64
assert all(all(c['groups_pass']) and all(c['allocation_pass']) for c in proof['FD'])
costs={}
for n in ('native-background-ad-preflight-v1','native-background-ad-preflight-saved-v1','native-background-ad-preflight-saved-v2'):
    guard,item=read(n+'-guard.json')
    if n=='native-background-ad-preflight-saved-v1':assert guard['status']=='error' and guard['returncode']==1
    else:assert 'status' not in guard and 'stop_reason' not in guard
    costs[n]=dict(report=item,**guard['resource_budget'])
decision=dict(version=1,status='verified',producer=ref(__file__),native_products=raw_ref,verification=proof_ref,
    limiter_decision=ref(B/'background-limiter-products-decision-v1.json'),policy=ref(B/'native_midpoint_background_policy_v6.py'),
    retained_verifier_syntax_failure=costs['native-background-ad-preflight-saved-v1']['report'],
    finding='Full-native V6one14.0625slimited-heating products verify for initial log physical energy, stratification, zonal shear and background funds. All120original-scale208feature-group checks and64derived allocation checks pass, with independent concurrent energy/source/transport/heat/boundary/inventory reconstruction of all17ordinary physical pairs. The full150carry checkpoint reverse and independent four-control cotangent composition agree with the forward products.',
    background_factor_log_background_sensitivity=proof['background_factor_log_background_sensitivity'],
    maximum_transpose_absolute_error=proof['maximum_transpose_absolute_error'],
    maximum_control_composition_error=proof['maximum_control_composition_error'],
    maximum_FD_budget_fraction=max(e/(1e-8+.002*n) for c in proof['FD'] for e,n in zip(c['errors'],c['norms'])),
    baseline_physics=proof['baseline_physics'],checkpoint_statistics=proof['checkpoint_statistics'],
    allocation_rows=proof['allocation_rows'],control_columns=proof['control_columns'],allocation_derivatives_per_initial_physical_bank=proof['allocation_derivatives_per_initial_physical_bank'],
    interpretation='The repaired background-budget response survives the full physical moment-root, midpoint shear, transported TKE and native stage composition. The selected-factor log-budget derivative is about0.144875. This clears the local derivative gate for the declared smooth fixed-pattern control family; it does not establish a composed response through subsequent background depletion or a useful finite-hour change.',
    scope='One14.0625snative limited-heating map with208physical/background features and150carry fields. Original1e-3/3e-4scales and1e-8+.002norm/transpose/physical criteria unchanged. Scoped reverse-only compiler option0 validated by full replay and contraction. Derived allocations retain original initial-physical-bank normalization. No all-input Frechet, empty-bank/active-transition, time-accuracy, complete-hour, nonlinear/global or background supply claim.',
    next_action='Freeze a56.25s matched-resolution depletion prefix at the existing14.0625/7.03125/3.515625ssteps:4/8/16transitions, reusing the verified first coarse pair. Keep the exact limited-heating input and V6policy; capture full150carry at every step. Independently reconstruct both bank debits, signed boundary PE input, physical source/transport/heat, total energy, inventories and actual flux as the limiting background interface exhausts and physical turbulence continues. Generalize only the audit assumptions that currently require equal initial background funds and positive import at the initially empty interface; keep all physical thresholds. Compare matched-window allocation/source refinement before admitting the existing one-hour horizon. No longer ADor global run follows from local products.',
    preserved='Implementation plan, original acceptance criteria,35matrix outcomes and prior evidence unchanged. Preserve V5active product failures, original loader and verifier syntax launch failures, signed/global, transient-import, finite+0.01/joint and all historical failures. Core/V4/V5/V6sources unchanged. Goal active and incomplete.',
    costs=costs,total_guarded_seconds=sum(c['seconds'] for c in costs.values()),
    maximum_sampled_process_tree_mib=max(c['sampled_peak_process_tree_mib'] for c in costs.values()),
    requested_native_evaluations=22,native_AD_requests=5,ordinary_physical_pairs=17,
    checkpoint_counts={n:proof['checkpoint_statistics'][n] for n in ('forward_steps','recomputed_steps','reverse_steps')},snapshot_bytes=raw['snapshot_bytes'])
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({n:decision[n] for n in ('status','maximum_FD_budget_fraction','total_guarded_seconds','maximum_sampled_process_tree_mib')}))
