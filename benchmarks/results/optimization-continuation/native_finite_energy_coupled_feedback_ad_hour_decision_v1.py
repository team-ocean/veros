"""Record the complete-hour sensitivity result and next physical source test."""
import hashlib
import json
from pathlib import Path

repo=Path('/home/dion/codes/veros');b=repo/'benchmarks/results/optimization-continuation'

def ref(path):
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def replace(path,old,new):
    text=path.read_text();assert old in text,str(path);path.write_text(text.replace(old,new))

verified_path=b/'native-finite-energy-coupled-feedback-ad-hour-saved-v1.json'
v=json.loads(verified_path.read_text());assert v['status']=='verified' and v['complete_hour_derivative_gate_passes']
assert v['physical_pairs_checked']==2048 and v['first_intermediate_group_failure'] is None
prediction_path=b/'native-finite-energy-coupled-shear-prediction-v1.json';prediction=json.loads(prediction_path.read_text())
assert prediction['status']=='measured' and prediction['predicted_momentum_CFL']<.5
cost_files=dict(local_preflight='native-finite-energy-coupled-feedback-ad-preflight-v1-cpu-guard.json',
                local_verification='native-finite-energy-coupled-feedback-ad-preflight-saved-v1-guard.json',
                preserved_counter_failure='native-finite-energy-coupled-feedback-ad-hour-v1-cpu-guard.json',
                complete_hour='native-finite-energy-coupled-feedback-ad-hour-v2-cpu-guard.json',
                independent_complete_hour='native-finite-energy-coupled-feedback-ad-hour-saved-v1-guard.json')
costs={name:json.loads((b/file).read_text()) for name,file in cost_files.items()}
decision=dict(version=1,status='measured',producer=ref(Path(__file__)),independent_verification=ref(verified_path),
             local_preflight_verification=ref(b/'native-finite-energy-coupled-feedback-ad-preflight-saved-v1.json'),
             primary_specification=ref(b/'native-finite-energy-coupled-feedback-ad-hour-v2-specification.json'),
             preserved_counter_failure=ref(b/'native-finite-energy-coupled-feedback-ad-hour-v1-cpu/result.json'),
             finding='Complete256step nonlinear one-hour sensitivities pass for the original two log controls and60outputfeatures. Both seeded complete-carry checkpoint contractions and all16original final FDgroup gates pass. All auxiliary saved intermediate feature gates also pass, with2048ordinary physical FDpairs independently reconstructed.',
             physical_scope='Amplified initial energy1e4, homogeneous unsheared linear-EOS tile, dt14.0625s; prior temporal refinement realizes1.130%stratification change. Same model and all original physical/product/finite-scale tolerances.',
             replay_scope=v['canonical_replay_scope'],
             completed='Scoped full-hour derivative-composition prerequisite (D3-D5) for this research case, not original matrix promotion.',
             remaining='Useful optimizer-scale prediction, resolved shear production, transported banks, nonlinear EOS, active boundaries, global root uniqueness and production adoption remain open for the coupled policy. Original signed-energy, hourly, grid and annual failures are unchanged.',
             FD=[dict(control=r['control'],epsilon=r['epsilon'],final=r['final']) for r in v['FD']],
             transpose=[dict(steps=r['steps'],gradient=r['gradient'],independent_contractions=r['independent_contractions'],forward_seed_product=r['forward_seed_product']) for r in v['reverse_checks']],
             next_physical_prediction=ref(prediction_path),
             next_action='Separately specify and implement a process-local coupled-rate shear case that credits only actual native new-gradient viscous work to available TKE. Keep BE momentum damping as heat. Use predicted amplitude2.823689614268343 at the same first14.0625s step, targeting10%initial-bank production. Require native momentum/source parity to the fixed-viscosity prediction and independent KE/PE/TKE/work/heat/root/inventory checks before any longer flow or derivative run.',
             counter_repair='V1omitted the primal recomputed in each reverse product from expected statistics and stopped after1step, before the complete hour. V2uses authoritative validate_schedule counts (1/1/1 and256/636/256 forward/recomputed/reverse) and saves measurements before assertions. The original V1report remains preserved; scientific/model criteria are unchanged.',
             costs=costs,total_guarded_seconds=sum(r['resource_budget']['seconds'] for r in costs.values()),
             decision='Proceed to smallest resolved-shear energy-source composition after freezing its separate physical policy and experiment. No optimizer, decadal/global preparation or physical adoption is admitted.')
p=b/'native-finite-energy-coupled-feedback-ad-hour-decision-v1.json';assert not p.exists();p.write_text(json.dumps(decision,indent=2)+'\n')

replace(repo/'doc/design/optimization-goal-ledger.md',
        'Selected one-step and thirty-day compositions verified. [Public composition][composition]; annual three-column composition in [annual preflight][annual]',
        'Selected one-step and thirty-day compositions verified. [Public composition][composition]; annual three-column composition in [annual preflight][annual]; separate [nonlinear one-hour coupled-energy composition](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-ad-hour-saved-v1.json)')
replace(repo/'doc/design/optimization-goal-ledger.md',
        '[Next](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-hour-decision-v1.json): verify the exact 256-step one-hour derivative composition at this nonlinear background, starting with a smallest first-step product check under the original criteria. Broader physics and adoption remain open; no unchanged decadal optimization.',
        'The [exact 256-step one-hour sensitivities](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-ad-hour-saved-v1.json) now pass complete checkpoint contractions and both original FD scales for the two log controls, with 2048 independently reconstructed physical FD pairs. The counter-only admission failure is preserved. [Next](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-ad-hour-decision-v1.json): add resolved shear production under a separately specified process-local policy. A saved-column prediction selects amplitude 2.82369 for a 10% initial-bank source at the first resolved step; verify native parity and keep BE momentum damping as heat. Broader physics, useful optimizer steps and adoption remain open; no unchanged decadal optimization.')
replace(repo/'doc/design/optimization-completion-gates.md',
        'took 19.20 seconds at 47.68 MiB. Full-hour derivatives, shear, transported banks,\nnonlinear EOS, active boundaries, global root uniqueness and physical adoption\nremain open for this coupled policy. Original signed-energy and hourly failures\nremain unchanged.',
        '''took 19.20 seconds at 47.68 MiB. Original signed-energy and hourly failures
remain unchanged.

The [complete-hour sensitivity reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-ad-hour-saved-v1.json)
verifies the original two energy/stratification log controls and 60 physical output
features through all 256 steps. Complete checkpoint contractions agree with
forward products, and all 16 original final finite-difference group checks pass
at `1e-3` and `3e-4`. Independent reconstruction verifies all 2048 ordinary FD
physical transitions and the analytic terminal observer on the saved directions.
All auxiliary intermediate feature checks pass. All 145 saved initial,
canonical-endpoint and checkpoint-endpoint fields replay exactly; per-step
canonical replay remains a frozen-source audited runtime monitor against the
independently verified physical trajectory.

The [decision and costs](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-ad-hour-decision-v1.json)
retain a first-step counter failure: V1 omitted reverse-primal recomputations.
V2 uses authoritative schedule counts, with no model or scientific-criterion
change. Local preflight/verification cost 22.41 seconds, the preserved failed
attempt 27.22 seconds, and the corrected batch 129.31 seconds at 1937.07 MiB.
Independent full-hour verification cost 25.65 seconds at 47.56 MiB.

The next physical prerequisite is resolved shear production. A [saved-column
prediction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-prediction-v1.json)
selects amplitude 2.82369 for new-gradient viscous work equal to 10% of initial
bank over the first 14.0625-second step. This is conditional on native momentum
and source parity. BE momentum damping stays in the heat ledger. Coupled shear,
transported banks, nonlinear EOS, active boundaries, global root uniqueness,
useful optimizer steps and production adoption remain open.''')
replace(repo/'doc/design/optimization-capabilities.md',
        '0.00130% of initial bank. Complete one-hour products, active boundaries, shear,\ntransported banks and nonlinear-EOS work remain required for this policy. These\nresearch compositions establish no default/global turbulence support.',
        '''0.00130% of initial bank. Its [complete one-hour products](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-ad-hour-saved-v1.json)
now pass for the original two log controls and 60 physical output features,
including both original finite scales and independent physical reconstruction.
Active boundaries, resolved shear production, transported banks and nonlinear-EOS
work remain required. These research compositions establish no default/global
turbulence support.''')
replace(repo/'doc/design/neutral-tke-formulation-decision.md',
        '''for a homogeneous, unsheared linear-EOS tile. The [next prerequisite](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-hour-decision-v1.json)
is complete one-hour derivative verification. Shear, transported banks, nonlinear
EOS, active boundaries and global root uniqueness remain open for this policy.
Production adoption and global preparation remain gated.''',
        '''for a homogeneous, unsheared linear-EOS tile. [Complete one-hour sensitivities](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-ad-hour-saved-v1.json)
pass the original tangent/adjoint and finite-scale gates for two initial log
controls and 60 physical output features. Independent reconstruction verifies
all 2048 ordinary perturbed transitions.

The [next physical source test](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-prediction-v1.json)
selects one shear amplitude from saved viscosity and independent momentum columns.
Its predicted new-gradient work is 10% of the initial bank at the resolved first
step. Native momentum/source parity and a separately specified coupled-bank
energy budget are required before any longer flow experiment. BE momentum
damping remains heat and cannot also fund TKE. Shear coupling, transported banks,
nonlinear EOS, active boundaries and global root uniqueness remain open for this
policy. Production adoption and global preparation remain gated.''')
replace(repo/'doc/paper/veros-experiments.md',
        '''0.0758% of that bank. This homogeneous linear-EOS result leaves complete
trajectory derivatives and broader physical adequacy open. Original hourly and
signed-energy failures retain their scope.''',
        '''0.0758% of that bank. [Complete-hour derivatives](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-ad-hour-saved-v1.json)
now pass for the original two initial log controls and 60 physical output
features. Independent physical/product reconstruction verifies both original
finite scales and all 2048 perturbed transitions. Broader physical adequacy and
useful optimizer-scale prediction remain open. Original hourly and signed-energy
failures retain their scope.''')

p=repo/'doc/paper/veros-experiment-evidence.json';evidence=json.loads(p.read_text())
old='Complete one-hour products and broader physical adequacy remain open. No original matrix classification or physical-adoption gate changes.'
new='Complete256step products now verify for two log controls and60physical features, with both original FDscales and2048independently reconstructed ordinary physical pairs. Resolved shear coupling and broader physical adequacy remain open. No original matrix classification or physical-adoption gate changes.'
assert any(old in s for s in evidence['scope']);evidence['scope']=[s.replace(old,new) for s in evidence['scope']]
for name in ['native-finite-energy-coupled-feedback-ad-preflight-saved-v1.json','native-finite-energy-coupled-feedback-ad-hour-saved-v1.json','native-finite-energy-coupled-feedback-ad-hour-decision-v1.json','native-finite-energy-coupled-shear-prediction-v1.json']:
    item=ref(b/name);item['path']=str((b/name).relative_to(repo))
    assert all(r['path']!=item['path'] for r in evidence['supporting_json_evidence']);evidence['supporting_json_evidence'].append(item)
p.write_text(json.dumps(evidence,indent=2)+'\n')

p=repo/'doc/design/optimization-agent-loop.md';text=p.read_text();head=text[:text.index('## Resume block')]
resume='''## Resume block — November 7, 2026

**Goal state:** Active and incomplete. Original criteria and matrix outcomes remain.

**Decision (D3–D5):** The appreciably changing coupled-energy case passes its
complete 256-step, one-hour tangent/checkpoint-adjoint and both original FD scales
for two log controls and 60 physical output features. All 2048 perturbed physical
steps and all auxiliary intermediate feature gates pass independent reconstruction.
Saved complete endpoints replay exactly; per-step canonical replay is source-audited.
The V1 reverse-primal counter error is preserved and corrected without changing
scientific criteria. [Verification](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-ad-hour-saved-v1.json),
[decision/costs](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-ad-hour-decision-v1.json).
This remains homogeneous, unsheared linear-EOS research support.

**Active question (D4):** Can resolved viscous work fund coupled TKE without
crediting numerical momentum damping twice? A [saved-column prediction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-prediction-v1.json)
selects linear shear amplitude 2.823689614268343 at the same 14.0625-second step,
targeting 10% of initial bank as new-gradient physical work. Predicted momentum
CFL is `4.765e-4`. First freeze a separate process-local shear-funded coupled-rate
policy and smallest native step. Require native momentum/source parity to the
frozen-viscosity prediction, original root/inventory criteria and independent
KE/PE/TKE/work/heat recovery. Keep BE momentum damping as heat. Reuse the existing
native physical-shear and dense-column oracles. No longer integration or AD follows
from the conditional amplitude prediction alone.

**Parked:** Grid useful-update and original hourly/signed-energy failures remain.
Broader physical adoption and useful optimizer-scale prediction remain open.

**Fallback:** Annual wind numerical error versus ice-threshold effects (I2).

**Resumption:** No worker remains. Check live processes before numerical work.
Runtime: `PYTHONPATH=. env/veros-verification/bin/python`.
'''
assert len(resume.split())<250;p.write_text(head+resume)
print(json.dumps(dict(status=v['status'],guarded_seconds=decision['total_guarded_seconds'],resume_words=len(resume.split()))))
