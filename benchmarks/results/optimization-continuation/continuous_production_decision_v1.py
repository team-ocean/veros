"""Record the bounded continuous-production formulation decision and costs."""
import hashlib
import json
from pathlib import Path

B = Path(__file__).resolve().parent
OUT = B/'continuous-production-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def report(name):
    path = B/name
    return json.loads(path.read_text()), ref(path)


scalar, scalar_ref = report('continuous-production-scalar-v1.json')
column, column_ref = report('continuous-production-column-v1.json')
verified, verified_ref = report('continuous-production-column-saved-v2.json')
previous, previous_ref = report('native-finite-energy-coupled-shear-time-decision-v1.json')
assert scalar['status']=='verified' and verified['status']=='verified' and column['status']=='measured'
assert scalar['scalar_AD_transforms']==28 and verified['pairs_checked']==1793
assert not verified['temporal_gates']['passed'] and not verified['source_transfer_gates']['passed']
for data in (scalar,column,verified):
    for name in ('producer','specification'):
        assert ref(data[name]['path'])==data[name]
costs = {}
for stage, name in [('scalar','continuous-production-scalar-v1-guard.json'),
                    ('column','continuous-production-column-v1-guard.json'),
                    ('preserved_report_writer_failure','continuous-production-column-saved-v1-guard.json'),
                    ('independent_reconstruction','continuous-production-column-saved-v2-guard.json')]:
    data, reference = report(name)
    costs[stage] = dict(report=reference, **data)
assert costs['preserved_report_writer_failure']['status']=='error'
for name in ('scalar','column','independent_reconstruction'):
    assert 'status' not in costs[name] and 'stop_reason' not in costs[name]
decision = dict(version=1,status='verified',producer=ref(__file__),scalar=scalar_ref,column=column_ref,
    verification=verified_ref,previous_native_failure=previous_ref,
    finding='The exact constant-production endpoint/mean and scalar products pass independent oracles. A joint mean-energy viscosity/diffusivity column closely reproduces the native source-ordered trajectory in its control and greatly reduces refinement differences, but original heat and added source accuracy gates still fail.',
    formulation='On active interfaces, mean viscosity and diffusivity both equal incoming nominal coefficient times meanE/Eold at Pr=1. The root couples new-gradient shear and updated buoyancy to the exact constant-production energy equation. Last inactive coefficient retains its nominal convention. Mean factor may exceed1; the original bounded sink-only policy and criteria remain distinct.',
    physical_scope='Separate homogeneous four-layer linear-EOS positive-bank column screen, same native initial fields and256/512/1024step hour. No native model sources or default policy changed. Scalar products do not establish column or native derivatives.',
    scalar_cases=len(scalar['cases']),shadow_steps=column['shadow_steps'],shadow_maximum_absolute_errors=column['shadow_maximum_absolute_errors'],
    zero_source_maximum_absolute_error=column['zero_source_maximum_absolute_error'],
    temporal_gates=verified['temporal_gates'],source_transfer_gates=verified['source_transfer_gates'],
    mechanism_summary=dict(maximum_internal_cap_fraction=max(r['maximum_internal_cap_fraction'] for r in verified['levels']),
                           internal_cap_steps=sum(r['internal_cap_steps'] for r in verified['levels']),
                           maximum_active_mean_factor=max(r['maximum_active_mean_factor'] for r in verified['levels']),
                           maximum_bank_relative_error=max(r['maximum_bank_relative_error'] for r in verified['levels']),
                           maximum_relative_buoyancy_change=max(r['maximum_relative_buoyancy_change'] for r in verified['levels'])),
    interpretation='Joint timing/normalization strongly reduces the full-hour discrepancy in a faithful column screen. It is insufficient at the unchanged resolutions. Resolved near-first-order errors remain with no internal cap switches. Their leading contributions from incoming constitutive rates versus backward-Euler updated gradients are not yet separated.',
    next_action='Use three saved column anchors at0/1800/3600s for an isolated local-error calculation against a tightly resolved continuous uncapped-column ODE. At the original14.0625/7.03125s local steps, compare independent O(dt^2) defects from incoming buoyancy-dependent rates and updated-gradient backward-Euler work. Prefer a quantitatively supported time-centering fix; do not run another full-hour ladder merely to halve the error.',
    reopening_condition='Native binding requires a separately versioned conservative formulation that passes independent column equations and the unchanged full-hour temporal/source gates at the original levels, then a smallest native momentum/source mechanism check. A changed time integrator needs its own specification and independent energy/source oracle.',
    preserved='All previous native failures, bounded-factor semantics, unsheared temporal/derivative support, signed/hourly/grid/annual failures and35matrix classifications remain unchanged. V1 report serialization failure retained; V2 changes only NumPy scalar serialization.',
    costs=costs,total_guarded_seconds=sum(v['resource_budget']['seconds'] for v in costs.values()),
    new_native_steps=0,native_AD_calls=0,scalar_AD_transforms=28,
    shadow_column_steps=256,candidate_column_steps=1794,
    decision='Retain the validated scalar primitive and joint column evidence. Reject temporal adequacy and defer native binding. Continue with local time-error attribution; goal remains active and incomplete.')
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({n:decision[n] for n in ('status','total_guarded_seconds','decision')}))
