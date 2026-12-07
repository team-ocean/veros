"""Record independently verified transported-bank common-hour accuracy."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'native-wbank-hour-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    p=B/name;data=json.loads(p.read_text())
    for k in ('producer','specification'):
        if k in data:assert ref(data[k]['path'])==data[k]
    return data,ref(p)


raw,raw_ref=read('native-wbank-hour-v1-cpu/result.json')
proof,proof_ref=read('native-wbank-hour-saved-v2.json')
pilot,pilot_ref=read('native-wbank-hour-pilot-saved-v1.json')
oracle,oracle_ref=read('native-wbank-spectral-saved-v1.json')
previous,previous_ref=read('native-wbank-transport-decision-v1.json')
assert raw['status']=='measured' and proof['status']=='verified' and proof['common_hour_accuracy_passes']
assert proof['new_pairs_audited']==1775 and proof['reused_verified_pairs']==17
assert pilot['status']=='verified' and pilot['whole_batch_admitted'] and oracle['status']=='verified'
costs={}
for stage,name in [('spectral_calibration','native-wbank-spectral-saved-v1-guard.json'),
                   ('native_timing_prefix','native-wbank-hour-pilot-v1-guard.json'),
                   ('independent_prefix','native-wbank-hour-pilot-saved-v1-guard.json'),
                   ('native_hour_batch','native-wbank-hour-v1-guard.json'),
                   ('report_serialization_failure','native-wbank-hour-saved-v1-guard.json'),
                   ('independent_hour','native-wbank-hour-saved-v2-guard.json')]:
    data,item=read(name)
    if stage=='report_serialization_failure':assert data['status']=='error' and data['returncode']==1 and data['stop_reason'] is None
    else:assert 'status' not in data and 'stop_reason' not in data
    costs[stage]=dict(report=item,**data)
fine=proof['levels'][-1];bank=fine['allocation']['initial_bank_J']
decision=dict(version=1,status='verified',producer=ref(__file__),native_hour=raw_ref,verification=proof_ref,
    timing_admission=pilot_ref,spectral_oracle_calibration=oracle_ref,prior_mechanism_decision=previous_ref,
    candidate_policy=raw['policy']['helper'],coupled_energy_primitive=raw['policy']['primitive'],
    finding='The exact mixed-empty native V4transported-bank hour passes original256/512/1024step temporal and physical-source gates. All1792transitions have independent full-carry physics coverage, reusing17already verified prefix pairs. Mixing/heat/source errors converge at resolved order near2 while stratification changes14.97% and all internal caps remain inactive.',
    temporal_gates=proof['temporal_gates'],source_transfer_gates=proof['source_transfer_gates'],
    finest_allocation=fine['allocation'],finest_allocation_per_initial_bank={k:fine['allocation'][k]/bank for k in ('PE_gain_J','TKE_heat_J','physical_shear_J','remaining_TKE_J')},
    maximum_relative_stratification_change=fine['stratification_change'],
    maximum_internal_cap_fraction=max(v['maximum_internal_cap_fraction'] for v in proof['levels']),
    previously_empty_interface_net_transport_J=fine['allocation']['per_interface_import_J'][1],
    interpretation='Transport supplies the initially empty interface early in the response; by the end of this hour its integrated net transport is outward, illustrating evolving redistribution rather than a permanently prescribed donor. The complete actual source/work/heat/bank ledger closes. This fact is scoped to the tested trajectory.',
    scope='One-hour native V4homogeneous stable uncapped linear-EOS mixed-empty tile at native alpha_tke1. All4mean Wviscosities and full145field carry retained. Original physical,1%initial-bank/order0.8 temporal and source criteria unchanged. No transported-bank derivatives, horizontal bank transport/advection, signed-deficit repair, nonlinear EOS, coarse-hour or global adoption claim.',
    next_action='Specify one14.0625snative transported-bank physical JVP/VJP/ordinary-FD preflight for initial logenergy, logstratification and logshear, reusing native_midpoint_ad_preflight_v1.py controls and native_midpoint_boundary_products_v1.py physical observers. Use fixed positive-reference normalization for all absolute coefficients/source/work/heat and append per-interface transported-energy observations so the initially empty interface is defined. Keep original1e-3/3e-4scales, group/replay/transpose tolerances, full145carry captures and independent coupled source/transport/PE/bank checks for all13physical pairs. Admit complete-hour checkpoint products only after this changed coupled-matrix/root preflight passes; do not inherit old policy derivatives.',
    preserved='Original implementation plan, scientific criteria,35case outcomes, earlier V2/V3/V4mechanism evidence and every coarse/source-order/BE/signed/grid/annual/solver/loader/counter failure remain. JSON-serialization V1failure is preserved; V2changes reporting only and reuses all native data. No core native source files changed.',
    reporting_failure=dict(guard=ref(B/'native-wbank-hour-saved-v1-guard.json'),log=ref(B/'native-wbank-hour-saved-v1-guard.log'),correction='NumPy scalar JSON conversion only; no physics/gate change and no native rerun.'),
    costs=costs,total_incremental_guarded_seconds=sum(v['resource_budget']['seconds'] for v in costs.values()),
    prior_mechanism_guarded_seconds=previous['total_guarded_seconds'],
    maximum_sampled_process_tree_mib=max(v['resource_budget']['sampled_peak_process_tree_mib'] for v in costs.values()),
    native_steps_this_cycle=1791,reused_native_steps_from_prior_cycle=1,AD_calls=0,independent_transition_coverage=1792,
    decision='Native transported-bank common-hour accuracy verified under original criteria. Proceed to a separately specified physical-product preflight. Goal remains active and incomplete.')
decision['total_with_prior_mechanism_guarded_seconds']=decision['total_incremental_guarded_seconds']+decision['prior_mechanism_guarded_seconds']
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({k:decision[k] for k in ('status','total_incremental_guarded_seconds','maximum_sampled_process_tree_mib','decision')}))
