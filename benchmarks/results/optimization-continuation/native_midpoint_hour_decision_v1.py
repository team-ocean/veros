"""Record independently verified native midpoint-hour accuracy and costs."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'native-midpoint-hour-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    path=B/name;data=json.loads(path.read_text())
    for key in ('producer','specification'):
        if key in data:assert ref(data[key]['path'])==data[key]
    return data,ref(path)


native,native_ref=read('native-midpoint-production-hour-v1-cpu/result.json')
verified,verified_ref=read('native-midpoint-production-hour-saved-v1.json')
previous,previous_ref=read('native-midpoint-coarse-decision-v1.json')
assert native['status']=='measured' and native['new_native_steps']==1791 and native['reused_native_steps']==2
assert verified['status']=='verified' and verified['physical_pairs_checked']==1792 and verified['hourly_pairs_checked']==1
assert verified['temporal_gates']['passed'] and verified['source_transfer_gates']['passed']
costs={}
for stage,name in [('native_hour','native-midpoint-production-hour-v1-guard.json'),
                   ('independent_saved_reconstruction','native-midpoint-production-hour-saved-v1-guard.json')]:
    data,item=read(name);assert 'status' not in data and 'stop_reason' not in data
    costs[stage]=dict(report=item,**data)
decision=dict(version=1,status='verified',producer=ref(__file__),native_hour=native_ref,verification=verified_ref,
    previous_coarse_solver_decision=previous_ref,policy=native['policy']['helper'],primitive=native['policy']['primitive'],
    finding='The native midpoint formulation passes unchanged original-resolution common-hour temporal and added shear/KE transfer gates. Independent reconstruction verifies all1792fine pairs and the reused coarse pair, complete145field captures, equations/source/energy recovery and every physical column trajectory.',
    temporal_gates=verified['temporal_gates'],source_transfer_gates=verified['source_transfer_gates'],
    physical_summary=dict(maximum_relative_buoyancy_change=max(r['maximum_trajectory_relative_buoyancy_change'] for r in verified['levels']),
        maximum_internal_cap_fraction=max(r['maximum_internal_length_cap_fraction'] for r in verified['levels']),
        internal_cap_steps=sum(r['internal_cap_steps'] for r in verified['levels']),
        maximum_root_residual=max(r['maximum_root_residual'] for r in verified['levels']),
        maximum_bank_relative_error=max(r['maximum_bank_relative_error'] for r in verified['levels']),
        maximum_PE_work_error_J=max(r['maximum_PE_work_error_J'] for r in verified['levels'])),
    maximum_column_trajectory_absolute_errors={n:max(r['column_maximum_absolute_errors'][n] for r in verified['levels']) for n in verified['levels'][0]['column_maximum_absolute_errors']},
    interpretation='The column screen carries into native staging over an appreciable20.59%stratification change. Resolved allocation/source orders are near two, and no internal mixing-length cap engages. Conservative source timing and native complete-carry evolution are now supported at the prescribed refined hour; this does not establish native derivatives or calibrated/global physical adequacy.',
    scope='Separate process-local homogeneous flat uncapped stable linear-EOS2x2x4positive-bank tile atPr1. Native masked CN solves, midpoint rates/work/source and exact constant-production moments. All original parameters/resolutions/physical tolerances and scientific gates retained. CN kinetic work has zero BE numerical heat. No default native source files changed.',
    next_action='Run a separately specified one-step native JVP/VJP and finite-difference preflight at14.0625s. Retain original initial logTKE/logstratification controls and1e-3/3e-4scales, extend to log initial shear and momentum outputs to exercise source coupling. Preserve T/S/TKE and the tracer coefficient normalized by incoming nominal viscosity; current kappaM is a time-mean coefficient and is not the incoming denominator. Save all145fields for independent FD physics before complete-hour checkpoint sensitivity admission. Reuse existing native coupled derivative/preflight helpers and original group/transpose criteria.',
    preserved='Native3600scomparison is converged but still differs36.23%/126.81%bank in PE/heat versus finest. Preserve earlier coarse32iteration/loader failures, original BE/source-order/signed/hourly/grid/annual failures, original bounded sink-only semantics and all35matrix outcomes. Existing unsheared full-hour AD retains scope.',
    costs=costs,total_guarded_seconds=sum(r['resource_budget']['seconds'] for r in costs.values()),
    maximum_sampled_process_tree_mib=max(r['resource_budget']['sampled_peak_process_tree_mib'] for r in costs.values()),
    new_native_steps=1791,reused_native_steps=2,AD_calls=0,saved_native_fields_per_carry=145,snapshot_bytes=native['snapshot_bytes'],
    decision='Native refined-hour temporal/source gate success verified. Proceed to smallest scoped sensitivity preflight; no native shear-policy derivative, default/global adoption or goal-completion claim. Goal remains active and incomplete.')
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({n:decision[n] for n in ('status','total_guarded_seconds','maximum_sampled_process_tree_mib','decision')}))
