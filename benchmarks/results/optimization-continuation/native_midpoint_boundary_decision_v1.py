"""Record the verified local all-zero-bank repair and physical right products."""
import hashlib
import json
from pathlib import Path

B = Path(__file__).resolve().parent
OUT = B/'native-midpoint-boundary-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    path = B/name
    data = json.loads(path.read_text())
    for key in ('producer','specification'):
        if key in data:assert ref(data[key]['path']) == data[key]
    return data,ref(path)


raw,raw_ref = read('native-midpoint-zero-bank-v1-cpu/result.json')
zero,zero_ref = read('native-midpoint-zero-bank-saved-v1.json')
products,products_ref = read('native-midpoint-boundary-products-v1-cpu/result.json')
derivatives,derivatives_ref = read('native-midpoint-boundary-products-saved-v1.json')
previous,previous_ref = read('native-midpoint-finite-shear-decision-v2.json')
assert raw['status'] == products['status'] == 'measured'
assert zero['status'] == derivatives['status'] == 'verified'
assert raw['native_steps'] == 7 and products['evaluations'] == 5 and products['AD_calls'] == 2
assert zero['positive_pairs'] == 5 and zero['exact_zero_pairs'] == zero['retained_invalid_pairs'] == 1
assert derivatives['physical_FD_pairs'] == 2 and derivatives['one_sided_group_checks'] == 18
costs = {}
for stage,name in [('native_zero_and_positive_cases','native-midpoint-zero-bank-v1-guard.json'),
                   ('independent_limit','native-midpoint-zero-bank-saved-v1-guard.json'),
                   ('native_physical_products','native-midpoint-boundary-products-v1-guard.json'),
                   ('independent_physical_products','native-midpoint-boundary-products-saved-v1-guard.json')]:
    data,item = read(name)
    assert 'stop_reason' not in data and 'status' not in data
    costs[stage] = dict(report=item,**data)
decision = dict(version=1,status='verified',producer=ref(__file__),zero_bank_batch=raw_ref,
    zero_bank_verification=zero_ref,physical_products=products_ref,physical_product_verification=derivatives_ref,
    prior_finite_shear_decision=previous_ref,candidate_policy=products['policy']['helper'],
    finding='The current normalized midpoint root has0/0 at all-zero incoming TKE. A separately versioned absolute mean-viscosity root preserves the original positive-bank step and has an exact finite absorbing all-zero-bank state. Its physical right derivative agrees with the independent scalar-moment/dense-CN limit and both declared ordinary positive perturbations.',
    fine_step_feedback_gain=zero['fine_step_feedback_gain'],
    strict_side_limit_checks=zero['strict_side_limit_checks'],full_carry_positive_parity=zero['full_carry_parity'],
    coarse_limit=dict(dt_seconds=3600.,feedback_gain=zero['coarse_3600s_feedback_gain'],critical_dt_seconds=zero['critical_dt_seconds'],interpretation='At the saved initial N/shear, the frozen infinitesimal mean-energy equation loses an admissible positive-side solution near1628.67s at two interfaces. This discrete-clock obstruction does not uniquely attribute the earlier finite-bank coarse-hour failure or invalidate its separately verified root.'),
    physical_products_summary=dict(features=140,controls=1,one_sided_scales=[1e-3,3e-4],group_checks=18,
        maximum_absolute_analytic_JVP_error=derivatives['maximum_absolute_analytic_JVP_error'],
        transpose_absolute_error=derivatives['transpose_absolute_error'],
        allocation_derivatives_per_original_bank=derivatives['allocation_derivatives_per_original_bank']),
    scope='One14.0625sstep of the homogeneous stable uncapped linear-EOS tile, simultaneous all-zero TKE and its fixed-profile positive ray. Native physical right products use absolute coefficients with fixed positive-reference normalization. This is not a full-carry Frechet derivative of square-root diagnostics or support for arbitrary mixed zero patterns, signed deficits, transported banks, nonlinear EOS, V3full-hour products or global adoption. Existing V2full-hour evidence remains scoped to V2.',
    next_action='Test the missing native vertical TKE transport coupling before further homogeneous horizons. Start with the actual W-grid diffusion stencil: link conductance alpha_tke*(kappaM_i+kappaM_i+1)/(2*dzt_i+1), W widths including the half surface cell, and a saved stratified/sheared column with one empty interior bank and conserved initial total energy. First construct an independent frozen-coefficient four-bank generator with source/loss and quantify imported energy, positivity and complete budget. Use it to decide whether coupled mean-energy matrix moments can fund the consuming native flux; preserve the scalar no-transport control. Freeze the new physics/specification and a discriminating prediction before any native transport run. Original temporal/source and derivative gates still apply before horizon expansion.',
    preserved='Implementation plan, original scientific criteria,35case classifications and all historical failures unchanged. Normalized-root nonfinite endpoint saved as a negative control. No default native source file changed. Coarse/BE/source-order/signed/grid/annual/solver/loader/counter failures and earlier positive-bank finite/AD evidence remain.',
    costs=costs,total_guarded_seconds=sum(r['resource_budget']['seconds'] for r in costs.values()),
    maximum_sampled_process_tree_mib=max(r['resource_budget']['sampled_peak_process_tree_mib'] for r in costs.values()),
    total_timestep_or_product_evaluations=12,ordinary_native_steps=10,AD_calls=2,
    independently_audited_positive_pairs=7,independently_verified_exact_zero_pairs=1,retained_invalid_pairs=1,
    decision='Local simultaneous-zero-bank physical repair and right products verified. Proceed to a separately specified native-stencil bank-transport discriminator. Goal remains active and incomplete.')
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({k:decision[k] for k in ('status','total_guarded_seconds','maximum_sampled_process_tree_mib','decision')}))
