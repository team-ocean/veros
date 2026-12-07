"""Admit the zero-TKE finite-background mechanism with its V4 control."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'native-background-bank-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    p=B/name;d=json.loads(p.read_text())
    for n in ('producer','specification','parent'):
        if n in d:assert ref(d[n]['path'])==d[n]
    return d,ref(p)


raw,raw_ref=read('native-background-bank-v1-cpu/result.json')
proof,proof_ref=read('native-background-bank-saved-v1.json')
assert raw['status']=='measured' and proof['status']=='verified' and proof['native_pairs_checked']==7
assert proof['finite_background_bank_admitted'] and proof['physical_TKE_remains_absorbing_in_six_cases'] and proof['V4_control_preserved']
primary=json.loads(Path(raw['specification']['path']).read_text())
costs={}
for n in ('native-background-bank-v1','native-background-bank-saved-v1'):
    guard,item=read(n+'-guard.json');assert 'status' not in guard and 'stop_reason' not in guard
    costs[n]=dict(report=item,**guard['resource_budget'])
mechanisms=proof['cases'][:-1]
decision=dict(version=1,status='verified',producer=ref(__file__),native_result=raw_ref,verification=proof_ref,
    policy=primary['policy'],simulation=primary['simulation_helper'],physical_primitive=primary['primitive'],
    V4_policy=primary['V4_policy'],boundary_decision=primary['boundary_decision'],
    finding='A carried finite background-work bank funds actual centered native tracer mixing while physical TKE stays exactly zero in six signed surface-forcing cases. The empty bank selects zero background flux, ample banks select full flux, and limiting banks select about14.47% and exhaust interface2 within roundoff without negative reservoirs or clipping. All seven full native steps independently verify, including the original mixed-empty sheared V4control.',
    cases=proof['cases'],maximum_background_energy_residual_J=max(abs(c['energy_residual_J']) for c in mechanisms),
    maximum_bank_relative_error=max(c['maximum_bank_relative_error'] for c in mechanisms),
    maximum_independent_factor_error=max(c['maximum_factor_error'] for c in mechanisms),
    interpretation='This supplies a native short-step consuming-flux convention for prescribed background mixing, alongside explicit signed boundary PE input. Finite initial background funds are depleted by actual internal mixing work; no recharge, unlimited supply or reservoir clipping is introduced. One common factor limits a column, so exhausting one interface can leave unused bank elsewhere. The physical origin of the background reservoir is not established.',
    scope='Separate V5research policy, seven14.0625ssteps and150captured fields. Six zero-physical-TKE unsheared background cases plus a zero-background V4mixed-empty sheared control. No concurrent positive physical-TKE/background validation, longer horizon, temporal accuracy, active-limiter AD, nonlinear/convective or global adoption. V4and native core sources unchanged.',
    next_action='Freeze a small native concurrent-bank primal test on the exact mixed-empty sheared V4input with signed surface forcing and ample/limiting background banks. Independently reconstruct centered tracer work split into physical and background contributions, the original midpoint shear source and transported physical bank, background depletion, separate boundary PE input, heat, full energy and inventories. Use independent dense tracer/friction equations and forced-linear/spectral physical-bank moments. If both reservoirs and original criteria pass, select the smallest depletion/active-branch continuation or product preflight; if they fail, repair the actual coupling before any longer run. Do not infer active-limiter derivatives from bisection.',
    preserved='Implementation plan, original scientific acceptance criteria, all35matrix outcomes and existing source evidence unchanged. Keep original signed/global, transient-import, +0.01/joint finite-trial and historical failures. No production/core/V4change. Goal active and incomplete.',
    costs=costs,total_guarded_seconds=sum(c['seconds'] for c in costs.values()),
    maximum_sampled_process_tree_mib=max(c['sampled_peak_process_tree_mib'] for c in costs.values()),
    native_steps=7,AD_calls=0,independently_reconstructed_pairs=7,snapshot_bytes=raw['snapshot_bytes'])
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({n:decision[n] for n in ('status','total_guarded_seconds','maximum_sampled_process_tree_mib','maximum_background_energy_residual_J','maximum_bank_relative_error')}))
