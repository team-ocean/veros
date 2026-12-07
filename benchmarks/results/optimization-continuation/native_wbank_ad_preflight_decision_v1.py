"""Record independently verified local transported-bank physical products."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'native-wbank-ad-preflight-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    p=B/name;data=json.loads(p.read_text())
    for key in ('producer','specification'):
        if key in data:assert ref(data[key]['path'])==data[key]
    return data,ref(p)


raw,raw_ref=read('native-wbank-ad-preflight-v1-cpu/result.json')
proof,proof_ref=read('native-wbank-ad-preflight-saved-v1.json')
hour,hour_ref=read('native-wbank-hour-decision-v1.json')
assert raw['status']=='measured' and raw['native_evaluations']==17 and raw['AD_calls']==4
assert proof['status']=='verified' and proof['physical_pairs']==13 and proof['feature_group_checks']==60 and proof['derived_allocation_checks']==36
assert all(all(row['groups_pass']) for row in proof['FD'])
costs={}
for stage,name in [('native_local_products','native-wbank-ad-preflight-v1-guard.json'),
                   ('independent_reconstruction','native-wbank-ad-preflight-saved-v1-guard.json')]:
    data,item=read(name);assert 'status' not in data and 'stop_reason' not in data
    costs[stage]=dict(report=item,**data)
decision=dict(version=1,status='verified',producer=ref(__file__),local_products=raw_ref,verification=proof_ref,
    native_hour_decision=hour_ref,policy=raw['policy']['helper'],primitive=raw['policy']['primitive'],
    finding='Native coupled-bank local JVPs and a complete seeded VJP verify for three initial logcontrols and156physical features, including imported energy. All60original-scale groups and36derived allocation/import comparisons pass, with13independently reconstructed native physical pairs and exact145field baseline replay.',
    product_summary=dict(JVPs=3,VJPs=1,controls=3,features=156,FD_scales=[1e-3,3e-4],feature_group_checks=60,
        derived_allocation_checks=36,maximum_transpose_absolute_error=proof['maximum_transpose_absolute_error'],
        maximum_group_budget_fraction=max(e/(1e-8+.002*n) for row in proof['FD'] for e,n in zip(row['errors'],row['norms'])),
        maximum_allocation_FD_error_per_initial_bank=max(max(row['allocation_absolute_errors_per_initial_bank']) for row in proof['FD'])),
    allocation_derivative_rows=proof['allocation_derivative_rows'],allocation_derivative_columns=proof['allocation_derivative_columns'],
    allocation_derivatives_per_initial_bank=proof['allocation_derivatives_per_initial_bank'],
    empty_interface_import_J=proof['empty_interface_import_J'],empty_interface_import_log_sensitivities=proof['empty_interface_import_log_sensitivities'],
    interpretation='Along this fixed-pattern initial family, the local fractional sensitivity of imported energy is1.9994to initial TKE, -0.6211to stratification and0.2073to zonal shear. Ordinary differences confirm the response of both transported energy and its mean-coefficient feedback. These are local derivatives, with no useful finite-step or full-hour sensitivity inference.',
    scope='One14.0625snative V4step, homogeneous stable uncapped linear-EOS mixed-empty tile atalpha_tke1. Fixed positive-reference scales keep coefficient/source/work/heat/import observations defined at the empty interface. Original T/S/TKE/U/V units and original numeric budgets retained; incoming-nominal factor semantics remain separate. Full145field captures preserved. No arbitrary-boundary Frechet or global adoption claim.',
    next_action='Specify exact256step one-hour products for the same three initial logcontrols and156terminal physical features, retaining fixed positive-reference normalization. Reuse native_midpoint_ad_hour_v1.py full145carry/binomial16RAM/counter machinery and the new preflight control/observer. Keep source/work/heat/import blocks as terminal-step quantities; derive cumulative global PE/source/heat/remaining-bank sensitivities through the exact endpoint budgets, without claiming cumulative per-interface import products. Stage firststep complete checkpoint contraction before the hour; use original1e-3/3e-4groups and independent physics for3072ordinary perturbed native transitions. Authoritative counts include all reverse-primal recomputations. Existing scoped reverse-only compiler workaround needs validation in this changed composition. Admit by measured resource caps; no inheritance of V2products.',
    preserved='Original implementation plan, all scientific criteria,35matrix classifications and all prior work/failures unchanged. Native V4hour primal accuracy remains verified in its own scope; complete-hour transported-bank AD and finite-step usefulness remain open. Keep V2/V3support, signed/coarse/BE/source-order/grid/annual/solver/loader/counter/reporting failures and no default/global adoption.',
    costs=costs,total_guarded_seconds=sum(v['resource_budget']['seconds'] for v in costs.values()),
    maximum_sampled_process_tree_mib=max(v['resource_budget']['sampled_peak_process_tree_mib'] for v in costs.values()),
    native_or_product_evaluations=17,ordinary_native_physical_pairs=13,AD_calls=4,
    decision='Local native transported-bank physical sensitivities verified; proceed to separately specified complete-hour checkpoint products. Goal remains active and incomplete.')
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({k:decision[k] for k in ('status','total_guarded_seconds','maximum_sampled_process_tree_mib','decision')}))
