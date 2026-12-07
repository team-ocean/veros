"""Decide boundary PE bookkeeping for the native linear-EOS column candidate."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'native-surface-boundary-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    p=B/name;d=json.loads(p.read_text())
    for n in ('producer','specification','parent'):
        if n in d:assert ref(d[n]['path'])==d[n]
    return d,ref(p)


raw,raw_ref=read('native-surface-boundary-v1-cpu/result.json')
proof,proof_ref=read('native-surface-boundary-saved-v1.json')
assert raw['status']=='measured' and proof['status']=='verified'
assert proof['surface_term_is_boundary_PE_input'] and proof['interior_only_candidate_pure_forcing_absorbing'] and proof['background_deficits_retained']
assert raw['native_operator_calls']==37 and raw['full_model_steps']==raw['AD_calls']==0
costs={}
for n in ('native-surface-boundary-v1','native-surface-boundary-saved-v1'):
    guard,item=read(n+'-guard.json');assert 'status' not in guard and 'stop_reason' not in guard
    costs[n]=dict(report=item,**guard['resource_budget'])
decision=dict(version=1,status='verified',producer=ref(__file__),native_result=raw_ref,verification=proof_ref,
    global_source_decision=ref(B/'global-work-funding-decision-v1.json'),
    finding='For all six isolated native stable linear-EOS column compositions, exact finite PE change separates into internal mixing work plus prescribed tracer boundary PE input. The native surface buoyancy-work term equals that boundary input. A separate source-accounting candidate charges only interior work to TKE and records signed surface input explicitly. With zero interior mixing, candidate TKE and clipping are exactly zero for heating, cooling and zero forcing. Background deficits remain visible.',
    cases=proof['cases'],
    maximum_candidate_boundary_budget_defect_J=max(abs(c['candidate_explicit_boundary_budget_defect_J']) for c in proof['cases']),
    maximum_native_dense_tracer_error=max(c['maximum_tracer_error'] for c in proof['cases']),
    maximum_native_dense_TKE_error=max(c['maximum_TKE_error'] for c in proof['cases']),
    interpretation='In this stable fixed-volume linear-EOS discretization, prescribed boundary PE input is accounted as external tracer energy input rather than additionally charged to physical TKE. Pure stable cooling otherwise creates TKE without internal mixing, and pure heating drains/clips TKE. The separate candidate removes this boundary-only source artifact, but a finite background work supply or coupled flux limit is still required for prescribed interior mixing.',
    scope='Six isolated native BE tracer/EOS/work/TKE compositions on a flat homogeneous2x2x4tile at1800s, starting from zero velocities and TKE. Native source files unchanged; only a versioned research source classification is compared. No complete integrator/replay, temporal accuracy, AD, nonlinear-EOS, convective or global physical acceptance follows. Existing V4remains unchanged.',
    next_action='Specify a new research extension of the existing V4native centered-flux policy with an explicit finite background-work bank and prescribed surface tracer forcing. Keep V4source, transported physical TKE and centered internal-work accounting; separate signed boundary PE input. Start with one14.0625szero-TKE native pilot covering zero, ample and limiting background banks and opposite forcing signs. Limit actual tracer flux when background work is exhausted. Independently reconstruct native equations, finite PE and boundary input, both energy reservoirs, heat and tracer inventories. Preserve unchanged physical criteria, original failures and the existing V4implementation; do not start a global run or add ADbefore primal admission.',
    preserved='Original implementation plan, scientific acceptance criteria,35matrix outcomes and historical source/energy failures unchanged. Finite+0.01/joint and transient-import failures remain failed. All prior source-funding evidence and its V1mask failure retained. Goal active and incomplete.',
    costs=costs,total_guarded_seconds=sum(c['seconds'] for c in costs.values()),
    maximum_sampled_process_tree_mib=max(c['sampled_peak_process_tree_mib'] for c in costs.values()),
    native_operator_calls=37,full_model_steps=0,AD_calls=0,snapshot_bytes=raw['snapshot_bytes'])
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({k:decision[k] for k in ('status','total_guarded_seconds','maximum_sampled_process_tree_mib','maximum_candidate_boundary_budget_defect_J')}))
