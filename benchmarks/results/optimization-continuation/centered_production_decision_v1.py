"""Record the midpoint column decision with frozen scientific evidence."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'centered-production-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    path=B/name
    data=json.loads(path.read_text())
    if 'producer' in data:assert ref(data['producer']['path'])==data['producer']
    if 'specification' in data:assert ref(data['specification']['path'])==data['specification']
    return data,ref(path)


local,local_ref=read('continuous-production-local-defect-v1.json')
pilot,pilot_ref=read('centered-production-column-saved-v1.json')
hour,hour_ref=read('centered-production-hour-saved-v1.json')
previous,previous_ref=read('continuous-production-decision-v1.json')
assert local['status']==pilot['status']==hour['status']=='verified'
assert hour['pairs_checked']==1793 and hour['temporal_gates']['passed'] and hour['source_transfer_gates']['passed']
costs={}
for stage,name in [('local_attribution','continuous-production-local-defect-v1-guard.json'),
                   ('midpoint_pilots','centered-production-column-v1-guard.json'),
                   ('pilot_verification','centered-production-column-saved-v1-guard.json'),
                   ('column_hour','centered-production-hour-v1-guard.json'),
                   ('hour_verification','centered-production-hour-saved-v1-guard.json')]:
    data,reference=read(name)
    assert 'status' not in data and 'stop_reason' not in data
    costs[stage]=dict(report=reference,**data)
ratios=[r['backward_Euler_to_rate_bank_defect_norm_ratio'] for r in local['cases']]
pilot_ratios=[r['fraction_of_previous_local_bank_defect'] for r in pilot['cases'] if r['label']=='sheared']
decision=dict(version=1,status='verified',producer=ref(__file__),local_attribution=local_ref,pilot_verification=pilot_ref,
    hour_verification=hour_ref,previous_failed_column=previous_ref,
    finding='A separately versioned midpoint column passes the original full-hour temporal and added shear/KE transfer criteria at unchanged256/512/1024resolutions. Both frozen-rate and backward-Euler gradient timing defects were resolved locally before the time-centering fix.',
    mechanism=dict(saved_anchor_seconds=[0,1800,3600],backward_Euler_to_rate_defect_norm_ratio_range=[min(ratios),max(ratios)],
                   maximum_leading_prediction_relative_error_at_smaller_step=max(r['leading_prediction_relative_error'] for r in local['cases'] if r['dt_seconds']==7.03125),
                   midpoint_fraction_of_previous_local_defect_range=[min(pilot_ratios),max(pilot_ratios)]),
    formulation='Crank-Nicolson tracer/momentum diffusion uses one common mean-energy coefficient atPr=1. Midpoint buoyancy sets constitutive rates and mixing work. Squared midpoint velocity gradients fund production. Exact constant-production energy moments determine mean/endpoint banks in the coupled root. CN kinetic work has zero backward-Euler numerical heat; this is a different separately specified integrator.',
    temporal_gates=hour['temporal_gates'],source_transfer_gates=hour['source_transfer_gates'],
    physical_summary=dict(maximum_internal_cap_fraction=max(r['maximum_internal_cap_fraction'] for r in hour['levels']),
                          maximum_bank_relative_error=max(r['maximum_bank_relative_error'] for r in hour['levels']),
                          maximum_PE_work_error_J=max(r['maximum_PE_work_error_J'] for r in hour['levels']),
                          maximum_relative_buoyancy_change=max(r['maximum_relative_buoyancy_change'] for r in hour['levels'])),
    scope='Homogeneous stable four-layer linear-EOS positive-bank shear column only. No native model sources/defaults changed. No native full145field carry, native momentum/source composition, transported bank, nonlinear EOS or derivative support follows.',
    interpretation='Local attribution supports centering both rate and gradient clocks. The concrete midpoint formulation then removes the full-hour column failures without finer resolutions or looser scientific criteria. This demonstrates sufficient numerical accuracy in the column screen, not native integration or global physical adoption.',
    next_action='Bind a separately versioned process-local midpoint policy to the native2x2tile at14.0625s, first zero velocity/source and declared sheared input. Preserve full145field carries and native clocks. Independently reconstruct CN tracer/momentum equations, midpoint source, exact energy moments and complete budgets, and compare physical endpoints with verified column pilots. Use the native tridiagonal solver and explicitly resolve provisional momentum/friction ordering. Admit a native full-hour experiment only after this mechanism check passes.',
    preserved='Original BE source-funded and joint-clock failures remain, as do all original signed/hourly/grid/annual gates and35matrix outcomes. The separate midpoint3600sstep still differs by36.23%bank in PE and126.81%bank in heat versus finest; passing refined-hour criteria does not establish that coarse step. Unsheared native full-hour AD retains its original scope.',
    costs=costs,total_guarded_seconds=sum(r['resource_budget']['seconds'] for r in costs.values()),
    maximum_sampled_process_tree_mib=max(r['resource_budget']['sampled_peak_process_tree_mib'] for r in costs.values()),
    new_native_steps=0,AD_calls=0,new_local_column_steps=13,new_hour_column_steps=1792,reused_hour_prefix_steps=1,continuous_reference_solves=18,
    decision='Retain midpoint column temporal/source gate success. Proceed to smallest native midpoint binding with independent full-carry physics checks. Goal remains active and incomplete; no global/default adoption or new native AD is admitted.')
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({n:decision[n] for n in ('status','total_guarded_seconds','maximum_sampled_process_tree_mib','decision')}))
