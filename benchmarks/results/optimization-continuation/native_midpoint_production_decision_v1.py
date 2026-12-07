"""Native midpoint mechanism decision, provenance and bounded costs."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'native-midpoint-production-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    path=B/name;data=json.loads(path.read_text())
    for key in ('producer','specification'):
        if key in data:assert ref(data[key]['path'])==data[key]
    return data,ref(path)


primal,primal_ref=read('native-midpoint-production-primal-v1-cpu/result.json')
verified,verified_ref=read('native-midpoint-production-saved-v1.json')
column,column_ref=read('centered-production-decision-v1.json')
assert primal['status']=='measured' and primal['native_steps']==2
assert verified['status']=='verified' and verified['native_pairs_checked']==2
costs={}
for stage,name in [('native_mechanism','native-midpoint-production-primal-v1-guard.json'),
                   ('independent_reconstruction','native-midpoint-production-saved-v1-guard.json')]:
    data,reference=read(name)
    assert 'status' not in data and 'stop_reason' not in data
    costs[stage]=dict(report=reference,**data)
positive=next(r['summary'] for r in verified['cases'] if r['label']=='predicted_shear')
zero=next(r['summary'] for r in verified['cases'] if r['label']=='zero_shear')
decision=dict(version=1,status='verified',producer=ref(__file__),native_primal=primal_ref,verification=verified_ref,
    policy=primal['policy']['helper'],primitive=primal['policy']['primitive'],column_decision=column_ref,
    finding='Two native14.0625ssteps reproduce the verified midpoint column and pass independent full-carry CN momentum/tracer equations, midpoint source/interpolation, bank moments and KE/PE/TKE/heat recovery. Native stage ordering introduces no extra pressure/advection work in this homogeneous fixture.',
    positive_summary=positive,zero_summary=zero,
    maximum_column_endpoint_absolute_errors={n:max(r['column_endpoint_maximum_absolute_errors'][n] for r in primal['cases']) for n in primal['cases'][0]['column_endpoint_maximum_absolute_errors']},
    formulation='Native friction selects common midpoint mean-energy coefficients using masked native tridiagonal CN momentum/tracer solves. Its mixing tendency passes through the unchanged native pressure stage. Native tracer mixing uses the selected coefficients. Midpoint work/source diagnostics and exact constant-production bank moments are process-local replacements; full native carry, clocks, pressure, advection and continuity remain active.',
    interpretation='The verified column rule has a conservative native mechanism binding. Squared midpoint gradients credit physical production once; an endpoint-only gradient clock would undercredit20.759billionJ in the sheared step, over3million recovery bounds. Zero-source replay targets the separately versioned CN column, preserving the original BE control and its distinct semantics.',
    scope='Homogeneous flat uncapped stable linear-EOS2x2x4positive-bank tile, Prandtl1, no forcing or advective contribution, energy multiplier1e4, shear amplitude2.823689614268343. This is a process-local research policy; no native default source files changed. Full-hour native accuracy, general flow and native derivatives remain unverified.',
    next_action='Specify native common-hour continuation at original256/512/1024levels with all145fields saved and the verified first sheared step reused. Before a large batch, check the32-iteration primal solver at the separate3600scomparison against saved column mechanics; treat any coarse root failure separately from already known coarse time inaccuracy. Require independent native equations/source/budgets, column endpoint parity and unchanged temporal/source gates before native AD.',
    preserved='Column refined-hour success does not establish native-hour success. The separately versioned CN3600sstep remains temporally inaccurate. Original source-funded BE/joint-clock failures, bounded sink-only semantics, old signed/hourly/grid/annual failures and35matrix outcomes remain intact. Existing unsheared full-hour AD retains scope.',
    boundary_check='The inactive surface coefficient uses the existing native constitutive rtol1e-12 for different floating-point product ordering. Active coefficients, physical budgets, original PE bound, source, temporal criteria and dense-equation tolerances remain unchanged.',
    costs=costs,total_guarded_seconds=sum(r['resource_budget']['seconds'] for r in costs.values()),
    maximum_sampled_process_tree_mib=max(r['resource_budget']['sampled_peak_process_tree_mib'] for r in costs.values()),
    new_native_steps=2,AD_calls=0,saved_native_fields_per_carry=145,
    decision='Native midpoint mechanism verified in zero/sheared cases. Continue with bounded native-hour preparation and original temporal/source gates; goal remains active and incomplete. No derivative/global/default adoption claim.')
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({n:decision[n] for n in ('status','total_guarded_seconds','maximum_sampled_process_tree_mib','decision')}))
