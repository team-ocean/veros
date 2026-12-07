"""Record the independently checked grid-radius decision without fitting."""
import hashlib
import json
from pathlib import Path

repo = Path('/home/dion/codes/veros')
b = repo/'benchmarks/results/optimization-continuation'

def ref(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

prior_path = b/'fixed-grid-candidate-derivative-diagnostic-v2-gpu/result.json'
prior = json.loads(prior_path.read_text())
verified_path = b/'fixed-grid-candidate-radius-v1-verification-v2.json'
verified = json.loads(verified_path.read_text())
assert verified['status']=='passed' and verified['local_radius_gate_passes']
assert not verified['original_scale_gate_passes'] and not verified['fitting_admitted']
value, derivative = (prior['candidate_native'][key] for key in ('value','scalar_JVP'))
finite = []
for row in prior['FD']:
    response=row['responses']['plus']
    delta=response['coordinate']-prior['candidate_native']['coordinate']
    predicted=derivative*delta
    achieved=response['value']-value
    finite.append(dict(coordinate_change=delta,predicted_score_change=predicted,achieved_score_change=achieved,
                       same_direction=bool(predicted*achieved>0),relative_prediction_error=abs(achieved-predicted)/abs(predicted)))
assert finite[0]['same_direction'] is False
assert finite[0]['relative_prediction_error'] > 1
spec = json.loads((b/'fixed-grid-candidate-radius-v1-specification.json').read_text())
result=dict(version=1,status='measured',producer=ref(Path(__file__)),
            specification=ref(b/'fixed-grid-candidate-radius-v1-specification.json'),
            independent_verification=ref(verified_path),
            preserved_negative_verifier=ref(b/'fixed-grid-candidate-radius-v1-verification.json'),
            original_candidate=ref(prior_path),original_candidate_verification=spec['study_verification'],
            finding='Complete 30-day scalar and all four profile products satisfy unchanged tolerances at two conditioning-predicted local scales. Original scales remain failed.',
            interpretation='A large propagated derivative error is unnecessary to explain the original mismatch. The full response has a verified small local radius; saved finite responses show that this local derivative can predict the wrong direction at a larger feasible change. A unique global causal decomposition into curvature, branches and floating-point effects is not established.',
            final_local_checks=verified['final'],
            all_daily_profile_checks_pass=True,
            independent_daily_scalar_failures=[dict(day=row['day'],epsilon=s['epsilon']) for row in verified['daily'] for s in row['FD'] if not s['scalar_pass']],
            original_finite_predictions=finite,
            convection_sign_changes={k:sum(v) for k,v in verified['convective_sign_changes'].items()},
            ice_changes={k:sum(v) for k,v in verified['ice_changes'].items()},
            verifier_repair='V1 demanded parity for every auxiliary daily scalar decision. On day7 the producer and independent quadrature straddled the unchanged tolerance near a small scalar sensitivity. V2 retains both decisions, verifies parity for every daily profile and for the declared first-day and full30day scalar gates, and uses a stable long-double difference of squared scores. V1 remains preserved. No model rerun or scientific criterion changed.',
            finite_target_improvement_percent=5.6228,original_scale_gate_passes=False,fitting_admitted=False,
            decision='Park grid optimization at its unchanged useful-update/original-scale gate. Retain separate local derivative support and verified finite target improvement. No more grid scales or model calls admitted.',
            reopening_condition='A quantitative response formulation or update rule that predicts useful feasible changes under the unchanged original criteria, with an independently testable error budget.',
            next_commitment='D4: independently validate the saved32step coupled-energy temporal pilot before any refinement.',
            costs=dict(ordinary_steps=120,new_ocean_AD_calls=0,observation_JVP_calls=29,optimizer_calls=0,
                       producer_guard=json.loads((b/'fixed-grid-candidate-radius-v1-gpu-guard.json').read_text()),
                       verifier_v2_guard=json.loads((b/'fixed-grid-candidate-radius-v1-verification-v2-guard.json').read_text()),
                       preserved_verifier_v1_seconds=json.loads((b/'fixed-grid-candidate-radius-v1-verification.json').read_text())['seconds']))
path=b/'fixed-grid-candidate-radius-v1-decision.json'
assert not path.exists();path.write_text(json.dumps(result,indent=2)+'\n')

p=repo/'doc/design/optimization-goal-ledger.md';text=p.read_text()
old='The grid bound meets the finite score target, while original derivative admission and candidate-point checks remain open.'
new='The grid bound meets the finite score target. A separately verified candidate local radius passes, while original derivative admission and useful-step prediction remain failed.'
assert old in text;text=text.replace(old,new)
old='[Saved candidate conditioning](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-conditioning-diagnosis.json) reproduces selected local K33 products and measures branch margins, but does not isolate the global cause or justify additional scales. The original stop-before-fit rule remains in force. No continuum or original-matrix promotion.'
new='[Saved candidate conditioning](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-conditioning-diagnosis.json) motivated a separate local-radius test. [Independent full-response reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-radius-v1-verification-v2.json) verifies scalar and all four profile groups at `3e-7` and `1e-7`, with no convection-sign or ice-mask changes. Every daily profile passes, but the smaller scale retains scalar misses on days 6–8. The [saved useful-change comparison](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-radius-v1-decision.json) finds that a feasible `+0.01` change lowers the score by `0.000253` while the derivative predicts a `0.000470` increase. Park grid optimization at the original useful-update gate; reopen only with a quantitative method that predicts useful feasible changes under unchanged criteria. The stop-before-fit rule remains in force. No continuum or original-matrix promotion.'
assert old in text;p.write_text(text.replace(old,new))

p=repo/'doc/design/optimization-completion-gates.md';text=p.read_text()
anchor='causally isolate the global profile discrepancy or establish a global\ndifferentiability radius. No additional finite-difference scales are admitted.\n'
replacement='causally isolate the global profile discrepancy or establish a global\ndifferentiability radius. That diagnosis alone admitted no additional scales.\n\nThe separately specified [candidate local-radius test](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-radius-v1-specification.json)\nuses `3e-7` and `1e-7`, below one tenth of its smallest sampled neutral-taper\nscale. [Independent reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-radius-v1-verification-v2.json)\npasses the unchanged scalar and all four profile tolerances at day 30, with\nmaximum scalar relative error `0.0661%` against the `0.2%` tolerance. All daily\nprofile checks pass and convection signs/ice masks match the saved baseline.\nThe smaller scale retains auxiliary scalar misses on days 6–8, so uniform\nscalar accuracy throughout the trajectory is not established.\nThe [finite-change comparison and decision](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-radius-v1-decision.json)\nretains a wrong-direction prediction for the feasible `+0.01` change: predicted\nscore increase `0.000470`, achieved decrease `0.000253`. This verifies a small\nlocal derivative radius while useful-step prediction remains failed. Grid\noptimization is parked until a quantitatively justified method can predict\nuseful feasible changes under the original criteria. The original failures,\n5.62% finite target improvement and stop-before-fit rule remain unchanged.\nThe batch used 120 ordinary steps, 107.12 guarded seconds and 1466.65 MiB peak\nhost memory. Independent V2 verification used 11.45 guarded seconds and\n157.39 MiB; the preserved V1 verifier took another 8.84 seconds.\n'
assert anchor in text;p.write_text(text.replace(anchor,replacement))

p=repo/'doc/design/optimization-agent-loop.md';text=p.read_text();head=text[:text.index('## Resume block')]
resume='''## Resume block — November 7, 2026

**Goal state:** Active and incomplete. Original acceptance criteria are unchanged.

**Decision:** Candidate grid sensitivities pass the complete 30-day scalar and
four-profile checks at separately specified `3e-7` and `1e-7` scales. All daily
profiles pass; the smaller scale has auxiliary scalar misses on days 6–8.
No convection-sign or ice-mask changes occur. Large propagated derivative error
is unnecessary to explain the original-scale discrepancy, but a unique global
curvature/branch attribution is unproven. The feasible `+0.01` change improves
the score while the local derivative predicts worsening. Keep the original
failed scales, verified 5.62% target improvement and stop-before-fit rule.
[Independent evidence](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-radius-v1-verification-v2.json),
[decision/costs](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-radius-v1-decision.json).
Grid optimization is parked. Reopen only with a quantitative method that predicts
useful feasible changes under unchanged criteria, not another scale sweep.

**Next question:** Does coupled energy-limited mixing remain physically accurate
over time (D4)? Independently reconstruct all saved states, roots and budgets
from the [32-step temporal pilot](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-pilot-v1-cpu/result.json).
Use its frozen specification and original common-hour comparison. No new
integration or refinement is admitted before that saved-data check. Preserve
the original hourly temporal failure and unverified broader physics.

**Fallback:** Resolve annual wind-response numerical error versus ice-threshold
effects before inference (I2).

**Resumption:** No worker remains from the grid test. Check live processes before
numerical work. Standard runtime: `PYTHONPATH=. env/veros-verification/bin/python`.
'''
assert len(resume.split())<250;p.write_text(head+resume)
print(json.dumps(dict(decision=str(path),resume_words=len(resume.split()),status=verified['status'])))
