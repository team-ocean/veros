"""Record verified transported-bank funding and native mechanism admission."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'native-wbank-transport-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    p=B/name;data=json.loads(p.read_text())
    for k in ('producer','specification'):
        if k in data:assert ref(data[k]['path'])==data[k]
    return data,ref(p)


column,column_ref=read('native-wbank-transport-column-v1.json')
column_proof,column_proof_ref=read('native-wbank-transport-column-saved-v1.json')
native,native_ref=read('native-wbank-transport-v1-cpu/result.json')
proof,proof_ref=read('native-wbank-transport-saved-v1.json')
previous,previous_ref=read('native-midpoint-boundary-decision-v1.json')
assert column['status']==native['status']=='measured' and column_proof['status']==proof['status']=='verified'
assert column_proof['native_binding_admitted'] and native['native_steps']==proof['native_pairs_checked']==3 and proof['column_checks']==12
empty=next(c for c in proof['cases'] if c['label']=='empty-coupled')
bank=empty['summary']['initial_bank_J']
costs={}
for stage,name in [('column_mechanism','native-wbank-transport-column-v1-guard.json'),
                   ('independent_column','native-wbank-transport-column-saved-v1-guard.json'),
                   ('native_binding','native-wbank-transport-v1-guard.json'),
                   ('independent_native','native-wbank-transport-saved-v1-guard.json')]:
    data,item=read(name);assert 'status' not in data and 'stop_reason' not in data
    costs[stage]=dict(report=item,**data)
decision=dict(version=1,status='verified',producer=ref(__file__),column=column_ref,column_verification=column_proof_ref,
    native_binding=native_ref,native_verification=proof_ref,prior_boundary_decision=previous_ref,
    candidate_policy=native['policy']['helper'],coupled_energy_primitive=native['policy']['primitive'],
    finding='Native-stencil vertical TKE transport imports energy into an initially empty interface and funds its actual concurrent mixing while all banks remain nonnegative. A coupled four-bank matrix mean preserves the original no-transport physical control and exact all-zero state. Applying transport only at the endpoint conserves the total bank but misses the within-step flux and has the lower local order.',
    imported_energy_J=empty['empty_interface_import_J'],empty_interface_mixing_work_J=empty['empty_interface_work_J'],
    imported_initial_bank_fraction=empty['empty_interface_import_J']/bank,
    empty_interface_mixing_initial_bank_fraction=empty['empty_interface_work_J']/bank,
    full_native_energy=empty['summary'],
    coupled_local_order=column_proof['coupled_local_order'],delayed_transport_local_order=column_proof['delayed_transport_local_order'],
    independent_continuous_reference_discrepancy_J=column_proof['independent_reference_bank_discrepancy_J'],
    native_column_maximum_errors={k:max(c['maximum_column_errors'][k] for c in proof['cases']) for k in empty['maximum_column_errors']},
    coefficient_convention='All four Wviscosities use A(Nmid)*mean TKE because native vertical diffusion uses the surface coefficient in its final neighbor link. The earlier no-transport unused surface diagnostic keeps its historical incoming convention; physical fields and active interfaces match.',
    scope='Six native-stencil column pilots and three14.0625snative mechanism cases in the homogeneous stable uncapped linear-EOS tile. Native default alpha_tke1 with a fixed-total-energy empty-bank redistribution. Native TDMA/pressure/source/history/diagnostics and all145carry fields retained. No transported-bank full-hour accuracy or AD, horizontal transport/advection, signed-deficit repair, nonlinear EOS or global adoption is established.',
    next_action='Freeze the original256/512/1024step one-hour transported-bank primal test with the exact mixed-empty initial native carry and V4policy. First measure16compiled steps with full-carry source/budget monitoring to admit a measured whole-batch time/memory cap. Reuse the verified first native pair and complete-carry restart; retain32fine fixed-point iterations and all4mean Wcoefficients. Require unchanged1%initial-bank fine allocation/source differences, resolved order0.8, root/source/PE/bank checks and independent reconstruction of every transition. A weighted-symmetric4x4spectral energy oracle may reduce verification cost only after matching the current saved Radau pilots. No AD or larger/global horizon before original native-hour accuracy passes; preserve all coarse failures.',
    preserved='Original implementation plan, scientific criteria,35case outcomes and all previous work/failures unchanged. Earlier V2full-hour/finite and V3zero-boundary evidence retain policy scope. No default core source changes, numerical floors, artificial work source, coarse-hour or physical-adoption claim.',
    costs=costs,total_guarded_seconds=sum(r['resource_budget']['seconds'] for r in costs.values()),
    maximum_sampled_process_tree_mib=max(r['resource_budget']['sampled_peak_process_tree_mib'] for r in costs.values()),
    column_steps=6,native_steps=3,AD_calls=0,
    decision='Local native transported-bank funding verified; proceed to separately specified original-resolution common-hour accuracy with short measured timing admission. Goal remains active and incomplete.')
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({k:decision[k] for k in ('status','total_guarded_seconds','maximum_sampled_process_tree_mib','decision')}))
