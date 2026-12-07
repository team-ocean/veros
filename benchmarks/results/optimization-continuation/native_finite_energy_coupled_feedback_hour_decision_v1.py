"""Record verified temporal accuracy with appreciable buoyancy feedback."""
import hashlib
import json
from pathlib import Path

repo=Path('/home/dion/codes/veros')
b=repo/'benchmarks/results/optimization-continuation'

def ref(path):
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

p=b/'native-finite-energy-coupled-feedback-hour-saved-v1.json'
v=json.loads(p.read_text())
assert v['status']=='verified' and v['physical_pairs_checked']==1792 and v['hourly_pairs_checked']==1
assert v['temporal_gates']['passed'] and v['appreciable_feedback_target_passes']
orders=[r['observed_order'] for r in v['temporal_gates']['comparisons'] if r['order_resolved']]
assert len(orders)==2 and all(r>=.8 for r in orders)
decision=dict(version=1,status='measured',producer=ref(Path(__file__)),
             independent_verification=ref(p),preflight_verification=ref(b/'native-finite-energy-coupled-feedback-preflight-saved-v1.json'),
             specification=ref(b/'native-finite-energy-coupled-feedback-hour-v1-specification.json'),
             weak_case_decision=ref(b/'native-finite-energy-coupled-temporal-decision-v1.json'),
             relative_buoyancy_changes=[dict(steps=r['steps'],value=r['maximum_relative_buoyancy_change']) for r in v['levels']],
             maximum_internal_length_cap_fraction=max(r['maximum_internal_length_cap_fraction'] for r in v['levels']),
             temporal_gates=v['temporal_gates'],original_hourly_failure_preserved=v['original_hourly_failure_preserved'],
             finding='The1e4positive-energy homogeneous linear-EOS case realizes1.130%stratification change, passes unchanged root/physical/common-hour allocation gates and resolves first-order PE/heat allocation at order0.996. Every fine pair and the separate hourly response are independently reconstructed.',
             meaning='Numerical temporal allocation is verified with appreciable buoyancy feedback in this specific unsheared tile. This clears the weak-feedback limitation of the earlier temporal test without establishing shear, transported-bank, nonlinear-EOS, active-boundary, multi-step derivative, global uniqueness or production support.',
             next_question='Do sensitivities remain correct through the complete256step one-hour response with appreciable buoyancy feedback?',
             next_action='Reuse the existing two-log-control energy/stratification transform and original product/finite-scale criteria. Test native JVP/VJP/ordinary-primal parity at the amplified firststep, then freeze a measured-cost full256step sensitivity experiment with complete canonical replay, separate JVP primal advances, transpose, original two FDscales and independent physical endpoint reconstruction. Do not infer a full-hour derivative from the existing weak one-step result.',
             preserved='Original hourly62.16%excess mixing, signed-energy failures, grid useful-update failures, old driver failures and all35matrix classifications remain unchanged.',
             costs={name:json.loads((b/file).read_text()) for name,file in (
                 ('preflight','native-finite-energy-coupled-feedback-preflight-v1-cpu-guard.json'),
                 ('preflight_verification','native-finite-energy-coupled-feedback-preflight-saved-v1-guard.json'),
                 ('full_hour','native-finite-energy-coupled-feedback-hour-v1-cpu-guard.json'),
                 ('full_hour_verification','native-finite-energy-coupled-feedback-hour-saved-v1-guard.json'))},
             native_steps_new=1793,AD_calls=0,
             decision='Proceed to the exact full-hour derivative-composition prerequisite after a smallest-case product test and separate frozen cost cap. Broader physical adoption and decadal optimization remain gated.')
output=b/'native-finite-energy-coupled-feedback-hour-decision-v1.json';assert not output.exists();output.write_text(json.dumps(decision,indent=2)+'\n')

p=repo/'doc/design/optimization-goal-ledger.md';text=p.read_text()
old='Stratification changes only `1.13e-6` relative. The [next physical discriminator](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-decision-v1.json) predicts a positive energy multiplier of `1e4` will produce about 1.13% stratification change, below the initial internal mixing-length cap threshold. Freeze that separate case and test its smallest first step before a new hour or derivative study. Broader physics, multi-step products and adoption remain open; no unchanged decadal optimization.'
new='A separate `1e4` positive-energy case now changes stratification by 1.130%. [Independent reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-hour-saved-v1.json) verifies 1792 fine pairs plus one hourly pair, passes the unchanged physical/allocation gates and resolves PE/heat convergence at order 0.996. Internal lengths remain below 39.1% of caps. The hourly allocation differs from the finest by 0.0758% of initial bank, reported separately. [Next](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-hour-decision-v1.json): verify the exact 256-step one-hour derivative composition at this nonlinear background, starting with a smallest first-step product check under the original criteria. Broader physics and adoption remain open; no unchanged decadal optimization.'
assert old in text;p.write_text(text.replace(old,new))

p=repo/'doc/design/optimization-completion-gates.md';text=p.read_text()
start=text.index('The [scope and next-test decision](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-decision-v1.json)')
# This coupled temporal block is the final section in the current file.
old=text[start:]
assert old.endswith('NumPy-Boolean serialization failure is preserved, and no model rerun was needed.\n')
new='''The weak coupled case changes stratification by only `1.13e-6` relative. Its
producer's final NumPy-Boolean serialization failure and saved recovery remain
preserved. A separately specified [amplified-energy preflight](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-preflight-saved-v1.json)
passes one native step at an initial positive-energy multiplier of `1e4`.
The [full-hour reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-hour-saved-v1.json)
then verifies all 1792 fine pairs and the separate hourly response. Stratification
changes by 1.130%, and internal mixing lengths remain below 39.1% of their caps.
All original physical and common-hour gates pass. PE and heat allocation have
resolved order 0.996 and a finest-pair change of 0.00130% of the initial bank,
below the unchanged 1% tolerance. The hourly allocation differs by 0.0758% of
the bank from the finest response; this remains a separate quantitative
comparison, not a new hourly acceptance rule.

The [decision and costs](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-hour-decision-v1.json)
clear numerical temporal allocation with appreciable buoyancy feedback in this
homogeneous linear-EOS tile. The new case used 1793 native steps in total and
no AD. Preflight and its verification took 8.54 guarded seconds; the full-hour
comparison took 89.97 seconds at 1069.88 MiB peak, and independent reconstruction
took 19.20 seconds at 47.68 MiB. Full-hour derivatives, shear, transported banks,
nonlinear EOS, active boundaries, global root uniqueness and physical adoption
remain open for this coupled policy. Original signed-energy and hourly failures
remain unchanged.
'''
p.write_text(text[:start]+new)

p=repo/'doc/design/neutral-tke-formulation-decision.md';text=p.read_text();start=text.index('## Coupled-rate allocation')
new='''## Coupled-rate allocation

The separate coupled-rate policy solves the tracer-flux factor with the updated
buoyancy gradient and partitions the energy bank through exponential rates.
The [weak-energy common-hour test](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-verification-v1.json)
passes the original allocation/recovery gates, but its stratification change and
refinement differences are too small to resolve the feedback or convergence order.

An [amplified-energy case](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-hour-saved-v1.json)
changes stratification by 1.130%. Independent reconstruction verifies all 1792
fine transitions plus one hourly response. All original physical/allocation
gates pass, with PE/heat order 0.996 and a fine-pair change of 0.00130% of the
initial bank. Internal mixing lengths stay below 39.1% of caps. The coupled hourly
allocation differs by 0.0758% of initial bank from the finest response. The
original hourly formulation's 62.16% excess mixing remains a distinct failure.

This establishes numerical temporal allocation with appreciable buoyancy feedback
for a homogeneous, unsheared linear-EOS tile. The [next prerequisite](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-hour-decision-v1.json)
is complete one-hour derivative verification. Shear, transported banks, nonlinear
EOS, active boundaries and global root uniqueness remain open for this policy.
Production adoption and global preparation remain gated.
'''
p.write_text(text[:start]+new)

p=repo/'doc/design/optimization-capabilities.md';text=p.read_text()
old='''A separate [coupled-rate common-hour policy](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-verification-v1.json)
passes the unchanged allocation/recovery gates, with refinement differences below
the recovery floor. Its stratification changes only `1.13e-6` relative, so
appreciable buoyancy feedback, active boundaries, broader physical-work checks
and multi-step products remain required. These research compositions establish
no default/global turbulence support.'''
new='''A separate [coupled-rate common-hour case](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-hour-saved-v1.json)
changes stratification by 1.130% and passes unchanged physical/allocation gates.
PE/heat allocation converges at resolved order 0.996, with a fine-pair change of
0.00130% of initial bank. Complete one-hour products, active boundaries, shear,
transported banks and nonlinear-EOS work remain required for this policy. These
research compositions establish no default/global turbulence support.'''
assert old in text;p.write_text(text.replace(old,new))

p=repo/'doc/paper/veros-experiments.md';text=p.read_text()
old='''A separately specified [coupled-rate allocation](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-verification-v1.json)
passes the same common-hour allocation/recovery gates, with all 1792 saved
transitions independently reconstructed. Its hourly allocation agrees within
recovery bounds. Fine-pair PE/heat differences are below the recovery floor,
leaving convergence order unresolved. Stratification changes only `1.13e-6`
relative, so appreciable buoyancy feedback and broader physical adequacy remain
untested. The original hourly and signed-energy failures retain their scope.'''
new='''A separately specified [coupled-rate allocation](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-hour-saved-v1.json)
changes stratification by 1.130% and passes the same physical/allocation gates.
Independent reconstruction verifies 1792 fine transitions and one hourly
response. PE/heat allocation has resolved order 0.996 and a fine-pair change of
0.00130% of initial bank. The hourly allocation differs from the finest by
0.0758% of that bank. This homogeneous linear-EOS result leaves complete
trajectory derivatives and broader physical adequacy open. Original hourly and
signed-energy failures retain their scope.'''
assert old in text;p.write_text(text.replace(old,new))

p=repo/'doc/paper/veros-experiment-evidence.json';evidence=json.loads(p.read_text())
oldscope='Separately verified candidate-grid local differences pass at3e-7/1e-7 while useful-step prediction remains failed. The coupled-rate common-hour energy policy independently verifies1792saved pairs and passes unchanged allocation/recovery gates, with unresolved below-floor orders and only1.13e-6relative stratification change. No original matrix classification or physical-adoption gate changes.'
newscope='Separately verified candidate-grid local differences pass at3e-7/1e-7 while useful-step prediction remains failed. The amplified coupled-energy case independently verifies1792fine pairs plus1hourly response, realizes1.130%stratification change and passes unchanged physical/allocation gates with resolved PE/heat order0.996. Complete one-hour products and broader physical adequacy remain open. No original matrix classification or physical-adoption gate changes.'
assert oldscope in evidence['scope'];evidence['scope']=[newscope if s==oldscope else s for s in evidence['scope']]
for name in ['native-finite-energy-coupled-feedback-preflight-saved-v1.json','native-finite-energy-coupled-feedback-hour-saved-v1.json','native-finite-energy-coupled-feedback-hour-decision-v1.json']:
    item=ref(b/name);item['path']=str((b/name).relative_to(repo))
    assert all(r['path']!=item['path'] for r in evidence['supporting_json_evidence'])
    evidence['supporting_json_evidence'].append(item)
p.write_text(json.dumps(evidence,indent=2)+'\n')

p=repo/'doc/design/optimization-agent-loop.md';text=p.read_text();head=text[:text.index('## Resume block')]
resume='''## Resume block — November 7, 2026

**Goal state:** Active and incomplete. Original criteria and matrix outcomes remain.

**Decision (D4):** The separately amplified coupled-energy case changes
stratification by 1.130% over one hour. All 1792 fine transitions and one hourly
response pass independent physical reconstruction and unchanged allocation gates.
PE/heat order is resolved at 0.996; the fine-pair bank difference is 0.00130%.
Internal mixing lengths remain below 39.1% of caps. Hourly allocation error is
0.0758% of initial bank, reported separately. The original hourly 62.16% excess
mixing and signed-energy failures remain unchanged. This is a homogeneous
unsheared linear-EOS temporal result, not production adoption.
[Verification](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-hour-saved-v1.json),
[decision/costs](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-hour-decision-v1.json).

**Active question (D3–D5):** Are sensitivities correct through the complete
256-step, one-hour response on this appreciably changing background? Reuse the
existing energy/stratification log-control transform and original product/group
criteria from the [one-step derivative specification](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-derivatives-v3-specification.json).
First test products and ordinary-primal parity at the amplified smallest first
step. Then freeze a measured-cost full-hour test with complete canonical replay,
separate JVP primal advances, transpose, both original FD scales and independent
physical endpoint reconstruction. No full-hour AD follows from one-step success
alone. No new run is admitted by this note.

**Parked:** Grid optimization retains its useful-update failure and reopening
condition. Broader coupled-policy physics and global adoption remain open.

**Fallback:** Annual wind numerical error versus ice-threshold effects (I2).

**Resumption:** No worker remains. Check live processes before numerical work.
Runtime: `PYTHONPATH=. env/veros-verification/bin/python`.
'''
assert len(resume.split())<250;p.write_text(head+resume)
print(json.dumps(dict(status=v['status'],fine_response=v['levels'][-1]['maximum_relative_buoyancy_change'],resume_words=len(resume.split()))))
