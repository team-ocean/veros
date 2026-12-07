"""Record the verified common-hour result and its next physical discriminator."""
import hashlib
import json
from pathlib import Path

import numpy as np

repo=Path('/home/dion/codes/veros')
b=repo/'benchmarks/results/optimization-continuation'

def ref(path):
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

verified_path=b/'native-finite-energy-coupled-temporal-verification-v1.json'
v=json.loads(verified_path.read_text())
assert v['status']=='verified' and v['physical_pairs_checked']==1792 and v['temporal_gates']['passed']
assert all(not r['order_resolved'] for r in v['temporal_gates']['comparisons'])
relative_changes=[]
for row in v['levels']:
    with np.load(row['initial']['path']) as a,np.load(row['final']['path']) as z:
        n0=a['Nsqr'][2:4,2:4,:-1,int(a['tau'])]
        n1=z['Nsqr'][2:4,2:4,:-1,int(z['tau'])]
        change=float(np.max(abs((n1-n0)/n0)))
        E=a['tke'][2:4,2:4,:-1,int(a['tau'])]
        length=np.sqrt(2*E)/np.sqrt(np.maximum(1e-12,n0))
        upper=np.minimum(-a['zw'][:-1]+a['dzw'][:-1]/2,a['ht'][2:4,2:4,None]+a['zw'][:-1])
        cap=float(np.min((upper/length)**2))
    relative_changes.append(dict(steps=row['steps'],maximum_relative_buoyancy_change=change))
producer_guard=json.loads((b/'native-finite-energy-coupled-temporal-v1-cpu-guard.json').read_text())
verification_guard=json.loads((b/'native-finite-energy-coupled-temporal-verification-v1-guard.json').read_text())
decision=dict(version=1,status='measured',producer=ref(Path(__file__)),
             independent_verification=ref(verified_path),pilot_verification=ref(b/'native-finite-energy-coupled-temporal-saved-v1.json'),
             specification=ref(b/'native-finite-energy-coupled-temporal-v1-specification.json'),
             original_hourly_failure_preserved=v['original_hourly_failure_preserved'],
             temporal_gates=v['temporal_gates'],relative_buoyancy_changes=relative_changes,
             finding='The separately specified native coupled-rate policy passes unchanged common-hour energy-allocation/recovery gates at all three original timestep levels. All1792saved pairs are independently reconstructed. The hourly coupled allocation agrees with refined values within recovery floors, whereas the original hourly finite-bank policy retains its62.16%over-allocation.',
             interpretation='This clears scoped numerical temporal allocation, not physical adoption. All refinement differences are below independent recovery floors and no convergence order is resolved. Stratification evolves only about1.13e-6relative, so appreciable buoyancy feedback remains untested.',
             next_test=dict(question='Does the coupled policy remain accurate when mixing changes stable stratification appreciably?',
                            target_relative_buoyancy_change=.01,linearized_energy_multiplier=.01/relative_changes[-1]['maximum_relative_buoyancy_change'],
                            proposed_positive_energy_multiplier=10000.,predicted_relative_buoyancy_change=10000*relative_changes[-1]['maximum_relative_buoyancy_change'],
                            initial_internal_mixing_length_cap_multiplier=cap,
                            admission='A separate specification and smallest first-step preflight are required. The linear amplitude projection is a prediction, not a guaranteed nonlinear response. Preserve same root/energy/inventory tolerances and original common-hour gates. No other physics or clipping regime should be silently introduced.'),
             deferred='Shear, transported banks, nonlinear EOS, active boundaries, complete multi-step AD, global root uniqueness and production adoption remain unverified for this coupled policy. No decadal optimization.',
             serialization_failure_preserved=True,new_native_steps=1761,reused_native_steps=32,AD_calls=0,
             costs=dict(integration=producer_guard,independent_verification=verification_guard,
                        pilot_verification=json.loads((b/'native-finite-energy-coupled-temporal-saved-v1-guard.json').read_text())),
             decision='Proceed to a quantitatively selected stratification-feedback test after a separate frozen specification. Keep grid optimization parked and original hourly/signed-energy failures unchanged.')
p=b/'native-finite-energy-coupled-temporal-decision-v1.json';assert not p.exists();p.write_text(json.dumps(decision,indent=2)+'\n')

p=repo/'doc/design/optimization-goal-ledger.md';text=p.read_text()
old='A [32-step temporal pilot](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-pilot-v1-cpu/result.json) completed its recorded checks; independently verify all saved states and budgets before separately admitting a full refinement. Temporal convergence and broader physics remain open. Broader-work decisions remain before adoption; no unchanged decadal optimization.'
new='[Independent pilot reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-saved-v1.json) verifies all 32 saved pairs. The separately specified [coupled common-hour reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-verification-v1.json) verifies all 1792 pairs and passes unchanged allocation/recovery gates. Fine-pair PE/heat differences are below recovery floors, leaving convergence order unresolved. The coupled hourly allocation agrees within those bounds; the original hourly failure remains. Stratification changes only `1.13e-6` relative. The [next physical discriminator](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-decision-v1.json) predicts a positive energy multiplier of `1e4` will produce about 1.13% stratification change, below the initial internal mixing-length cap threshold. Freeze that separate case and test its smallest first step before a new hour or derivative study. Broader physics, multi-step products and adoption remain open; no unchanged decadal optimization.'
assert old in text;p.write_text(text.replace(old,new))

p=repo/'doc/design/optimization-completion-gates.md';text=p.read_text()
old='The separately specified [coupled-rate 32-step pilot](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-pilot-v1-cpu/result.json)\ncompleted its recorded checks. Independent saved-state verification is pending;\nthe prefix alone does not establish temporal convergence or policy adoption.'
new='''[Independent coupled-pilot reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-saved-v1.json)
verifies all 32 saved states/transitions, dense tracer solves, roots and budgets.
The separately specified [common-hour coupled-rate reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-verification-v1.json)
then verifies all 1792 pairs at 14.0625/7.03125/3.515625 seconds and passes the
unchanged allocation/recovery gates. The fine-pair heat difference is 42.6 J and
PE difference is 296.3 J against a `3.2768e10 J` initial bank. Both are below the
714061 J recovery floor, so convergence order remains unresolved. The coupled
hourly allocation agrees within recovery bounds; the original hourly 62.16%
over-allocation and signed-energy failures remain preserved.

The [scope and next-test decision](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-decision-v1.json)
records only `1.13e-6` relative stratification change. A separately specified
positive-energy case must exercise appreciable buoyancy feedback before broader
physical interpretation. Shear, transported banks, nonlinear EOS, active
boundaries, multi-step derivatives and production adoption remain open for this
policy. The integration used 1761 new native steps including one replay preflight,
plus the 32-step saved prefix. It took 63.17 guarded seconds at 1062.52 MiB peak;
independent reconstruction took 18.31 seconds at 47.47 MiB. The producer's final
NumPy-Boolean serialization failure is preserved, and no model rerun was needed.'''
assert old in text;p.write_text(text.replace(old,new))

p=repo/'doc/design/neutral-tke-formulation-decision.md';text=p.read_text()
text+='''

## Coupled-rate allocation

A separate [coupled-rate policy](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-verification-v1.json)
solves the tracer-flux factor with the updated buoyancy gradient and partitions
the energy bank through exponential rates. Independent reconstruction verifies
all 1792 common-hour transitions and passes the unchanged allocation/recovery
gates. The coupled hourly allocation agrees with refined values within recovery
bounds, whereas the original hourly formulation retains its 62.16% excess mixing
allocation. Refinement differences are below the recovery floor, so no convergence
order is resolved. A final report-serialization failure is retained and recovered
from immutable saved states without rerunning the model.

This is a homogeneous linear-EOS numerical allocation result. Stratification
changes by only `1.13e-6` relative. The [next physical test](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-decision-v1.json)
must exercise appreciable buoyancy feedback before shear, transported banks,
nonlinear EOS or complete trajectory products can support broader interpretation.
The production-adoption and global-preparation decisions remain unchanged.
'''
p.write_text(text)

p=repo/'doc/design/optimization-capabilities.md';text=p.read_text()
old='now verify. The original hourly step misallocates mixing despite closed budgets.\nActive-boundary and broader physical-work checks remain required; this research\ncomposition establishes no default/global turbulence support.'
new='''now verify. The original hourly step misallocates mixing despite closed budgets.
A separate [coupled-rate common-hour policy](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-verification-v1.json)
passes the unchanged allocation/recovery gates, with refinement differences below
the recovery floor. Its stratification changes only `1.13e-6` relative, so
appreciable buoyancy feedback, active boundaries, broader physical-work checks
and multi-step products remain required. These research compositions establish
no default/global turbulence support.'''
assert old in text;p.write_text(text.replace(old,new))

p=repo/'doc/paper/veros-experiments.md';text=p.read_text()
anchor='linear-EOS research result, with no global turbulence adoption.\n'
addition='''linear-EOS research result, with no global turbulence adoption.
A separately specified [coupled-rate allocation](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-verification-v1.json)
passes the same common-hour allocation/recovery gates, with all 1792 saved
transitions independently reconstructed. Its hourly allocation agrees within
recovery bounds. Fine-pair PE/heat differences are below the recovery floor,
leaving convergence order unresolved. Stratification changes only `1.13e-6`
relative, so appreciable buoyancy feedback and broader physical adequacy remain
untested. The original hourly and signed-energy failures retain their scope.
'''
assert anchor in text;text=text.replace(anchor,addition)
old='difference scales fail for the scalar and four profile groups. Fitting remains\nprecluded by the original numerical stopping rule.'
new='''difference scales fail for the scalar and four profile groups. A separate
[candidate local-radius reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-radius-v1-verification-v2.json)
passes the complete 30-day scalar/profile checks at `3e-7` and `1e-7`. A larger
feasible change still has a wrong-direction score prediction. Fitting remains
precluded by the original numerical stopping rule.'''
assert old in text;p.write_text(text.replace(old,new))

p=repo/'doc/paper/veros-experiment-evidence.json';evidence=json.loads(p.read_text());evidence['snapshot_date']='2026-11-07'
evidence['scope']=[s.replace('annualwind derivatives and candidate grid derivative/fit validation remain open','annualwind derivatives and original candidate-grid finite-scale/fit gates remain open') for s in evidence['scope']]
evidence['scope'].append('Separately verified candidate-grid local differences pass at3e-7/1e-7 while useful-step prediction remains failed. The coupled-rate common-hour energy policy independently verifies1792saved pairs and passes unchanged allocation/recovery gates, with unresolved below-floor orders and only1.13e-6relative stratification change. No original matrix classification or physical-adoption gate changes.')
for name in ['native-finite-energy-coupled-temporal-saved-v1.json','native-finite-energy-coupled-temporal-verification-v1.json','native-finite-energy-coupled-temporal-decision-v1.json','fixed-grid-candidate-radius-v1-verification-v2.json','fixed-grid-candidate-radius-v1-decision.json']:
    item=ref(b/name);item['path']=str((b/name).relative_to(repo))
    assert all(r['path']!=item['path'] for r in evidence['supporting_json_evidence'])
    evidence['supporting_json_evidence'].append(item)
p.write_text(json.dumps(evidence,indent=2)+'\n')

p=repo/'doc/design/optimization-agent-loop.md';text=p.read_text();head=text[:text.index('## Resume block')]
resume='''## Resume block — November 7, 2026

**Goal state:** Active and incomplete. Original criteria and matrix outcomes remain.

**Decision:** The coupled-energy 32-step pilot and full common-hour refinement
pass independent physical reconstruction. All 1792 pairs satisfy the unchanged
allocation/recovery gates. Coupled hourly allocation agrees with refined values
within recovery bounds, while the original hourly 62.16% excess mixing remains
failed. Differences are below recovery floors; no order is resolved.
[Verification](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-verification-v1.json),
[decision/costs](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-decision-v1.json).
The final Boolean-serialization failure is preserved; no model rerun occurred.

**Active question (D4):** Does coupled mixing remain accurate when stratification
changes appreciably? Saved trajectories change buoyancy frequency squared by
only `1.13e-6` relative. A positive initial-energy multiplier `1e4` predicts about
1.13% change; the first initial internal mixing-length cap occurs near `6.55e4`.
These are predictions, not a nonlinear radius guarantee. Freeze a separate case
with the original root/energy/inventory and common-hour criteria. First test its
smallest one-step response, actual buoyancy change and clipping margins before
admitting a full hour or products. No new run is admitted by this note alone.
Broader physics, multi-step AD and production adoption remain open.

**Parked:** Grid local derivatives verify, but useful-step prediction fails;
retain its [reopening condition](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-radius-v1-decision.json).

**Fallback:** Annual wind numerical error versus ice-threshold effects (I2).

**Resumption:** No research worker remains. Check live processes before execution.
Runtime: `PYTHONPATH=. env/veros-verification/bin/python`.
'''
assert len(resume.split())<250;p.write_text(head+resume)
print(json.dumps(dict(status=v['status'],next_multiplier=10000,resume_words=len(resume.split()))))
