"""Record verified source accounting and failed shear-driven temporal accuracy."""
import hashlib
import json
from pathlib import Path

repo=Path('/home/dion/codes/veros');b=repo/'benchmarks/results/optimization-continuation'

def ref(path):
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def replace(path,old,new):
    text=path.read_text();assert old in text,str(path);path.write_text(text.replace(old,new))

p=b/'native-finite-energy-coupled-shear-hour-saved-v1.json';v=json.loads(p.read_text())
step_path=b/'native-finite-energy-coupled-shear-saved-v1.json';step=json.loads(step_path.read_text())
clock_path=b/'native-finite-energy-coupled-shear-clock-v1.json';clock=json.loads(clock_path.read_text())
assert v['status']=='verified' and not v['temporal_gates']['passed'] and not v['source_transfer_gates']['passed']
assert step['status']=='verified' and clock['status']=='measured'
assert all(row['internal_cap_steps']==0 for row in v['levels'])
source=next(row['summary'] for row in step['cases'] if row['label']=='predicted_shear')
files=dict(native_preflight='native-finite-energy-coupled-shear-primal-v1-cpu-guard.json',preflight_verification='native-finite-energy-coupled-shear-saved-v1-guard.json',native_hour='native-finite-energy-coupled-shear-hour-v1-cpu-guard.json',hour_verification='native-finite-energy-coupled-shear-hour-saved-v1-guard.json')
costs={name:json.loads((b/file).read_text()) for name,file in files.items()}
decision=dict(version=1,status='measured',producer=ref(Path(__file__)),step_verification=ref(step_path),hour_verification=ref(p),frozen_clock=ref(clock_path),
             policy=ref(b/'native_finite_energy_coupled_shear_policy_v1.py'),source_step_gate_passes=True,
             source_step_summary=source,temporal_gates=v['temporal_gates'],source_transfer_gates=v['source_transfer_gates'],
             finding='Native new-gradient viscous work funds the coupled bank exactly once; zero-source all145field replay and independent full energy recovery pass. The same source-funded convention fails original full-hour time-accuracy gates despite conservative physical accounting.',
             physical_scope='Separate process-local homogeneous linear-EOS case, energy multiplier1e4, shear amplitude2.823689614268343, original256/512/1024step common-hour levels. No default/global model change.',
             excluded='Internal mixing-length cap switches are unnecessary: no internal caps engage at any declared level, with maximum fraction44.69%. Double-crediting numerical BE damping is excluded by the independently reconstructed source and total energy ledger.',
             interpretation='Resolved local production timing/normalization discrepancy exists against an exact frozen constant-source energy equation. The firststep loses0.336%initial-bank energy and adds0.468%heat relative to that oracle. This does not uniquely decompose the much larger full-hour feedback error; frozen momentum viscosity and coupled evolution remain possible contributors.',
             preserved='Keep all new temporal failures, old shear-primal source success, prior unsheared temporal/derivative support, original signed-energy/hourly/grid/annual failures and all35matrix classifications distinct.',
             next_action='Formulate a separately versioned continuous-production mean-energy rule in a scalar/column test. Require its exact frozen-source energy identity, zero-production limit and consistent incoming/available/time-mean coefficient normalization before binding a native policy. Production can require a time-mean factor>1relative to incoming energy; do not silently relax or reinterpret the original bounded sink-only factor test. Reuse native momentum/source and unchanged full-hour accuracy gates after any reformulation.',
             stop='No automatic finer timestep ladder, shear-policy AD, longer preparation, optimizer or physical adoption under the failed source-ordered convention. Reopen native continuation only after a quantitatively validated source/mean-coefficient formulation.',
             costs=costs,total_guarded_seconds=sum(r['resource_budget']['seconds'] for r in costs.values()),saved_clock_seconds=clock['seconds'],new_native_steps=1794,AD_calls=0,
             decision='Retain successful source accounting but reject temporal adequacy of this convention at the declared levels. Proceed to a smallest exact continuous-production/column discriminator rather than unchanged refinement.')
output=b/'native-finite-energy-coupled-shear-time-decision-v1.json';assert not output.exists();output.write_text(json.dumps(decision,indent=2)+'\n')

replace(repo/'doc/design/optimization-goal-ledger.md',
        '[Next](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-ad-hour-decision-v1.json): add resolved shear production under a separately specified process-local policy. A saved-column prediction selects amplitude 2.82369 for a 10% initial-bank source at the first resolved step; verify native parity and keep BE momentum damping as heat. Broader physics, useful optimizer steps and adoption remain open; no unchanged decadal optimization.',
        '[Shear-source reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-saved-v1.json) verifies exact 10% initial-bank production, native columns and KE/PE/TKE/heat recovery at the predicted amplitude. Double-crediting the old stress diagnostic would add 21.3 billion J and is excluded. The [full-hour source-funded case](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-hour-saved-v1.json) retains failed original time-accuracy gates: fine-pair PE/heat differences are 13.98%/28.77% of initial bank, with 43.02% shear-transfer change. No internal length cap engages. A [frozen-source clock calculation](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-clock-v1.json) resolves local source-placement/normalization error without uniquely attributing the full-hour failure. [Next decision](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-time-decision-v1.json): derive and validate a separate continuous-production mean-energy/column rule, preserving original bounded-factor semantics and failed gates. No automatic finer ladder, shear-policy AD or physical adoption.')

replace(repo/'doc/design/optimization-completion-gates.md',
        '''The next physical prerequisite is resolved shear production. A [saved-column
prediction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-prediction-v1.json)
selects amplitude 2.82369 for new-gradient viscous work equal to 10% of initial
bank over the first 14.0625-second step. This is conditional on native momentum
and source parity. BE momentum damping stays in the heat ledger. Coupled shear,
transported banks, nonlinear EOS, active boundaries, global root uniqueness,
useful optimizer steps and production adoption remain open.''',
        '''The separate [shear-funded primal reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-saved-v1.json)
verifies native momentum/source parity and exactly 10% initial-bank production at
the predicted amplitude 2.82369. The positive case's complete energy residual is
25.2 J against a 6805.8 J recovery bound. Zero-source replay matches all 145
fields. The old-gradient diagnostic would add 21.3 billion J beyond the physical
source, over three million recovery bounds, so double credit is detectable and
excluded. BE momentum damping remains heat.

The [one-hour shear-funded reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-hour-saved-v1.json)
verifies all 1792 fine pairs plus one hourly response and confirms failed time
accuracy. Fine-pair PE and heat changes are 13.98% and 28.77% of initial bank,
above the unchanged 1% limit. BE-heat order is 0.494, below 0.8. The separately
specified source-transfer screen also fails at 43.02% bank change. Physical
energy recovery passes; internal mixing-length caps never engage, with a maximum
44.69% cap fraction. Passing reconstruction confirms these scientific failures.

A [saved frozen-clock calculation](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-clock-v1.json)
reproduces the native source-ordered bank and compares it with exact continuous
production at fixed source/rates/buoyancy. The firststep differs by -0.336% of
initial bank in remaining energy, -0.132% in mixing work and +0.468% in heat.
The exact incoming-energy-normalized mean factors exceed one at two interfaces.
This resolves a local timing/normalization discrepancy, not the unique global
cause. The [decision](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-time-decision-v1.json)
requires a separate scalar/column mean-energy formulation before another native
integration. Original factor criteria and all failed time gates remain unchanged.

The cycle used 1794 new native steps and no AD. Preflight/verification took
10.87 guarded seconds. The full-hour run took 91.71 seconds at 1079.62 MiB peak;
independent reconstruction took 20.81 seconds at 52.57 MiB. No finer ladder,
shear-policy derivatives, longer/global preparation or physical adoption is
admitted by the conservative one-step result.''')

replace(repo/'doc/design/neutral-tke-formulation-decision.md',
        '''The [next physical source test](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-prediction-v1.json)
selects one shear amplitude from saved viscosity and independent momentum columns.
Its predicted new-gradient work is 10% of the initial bank at the resolved first
step. Native momentum/source parity and a separately specified coupled-bank
energy budget are required before any longer flow experiment. BE momentum
damping remains heat and cannot also fund TKE. Shear coupling, transported banks,
nonlinear EOS, active boundaries and global root uniqueness remain open for this
policy. Production adoption and global preparation remain gated.''',
        '''The separate [shear-funded policy](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-saved-v1.json)
credits native new-gradient work before the frozen-rate mixing/dissipation step.
Its firststep supplies the predicted 10% of initial bank and passes independent
momentum, source, root and complete-energy checks. BE momentum damping remains
heat; crediting the old stress diagnostic would supply an extra 21.3 billion J.

Its [full-hour comparison](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-hour-saved-v1.json)
nonetheless fails the original temporal gates. Fine-pair PE/heat changes are
13.98%/28.77% of initial bank against the 1% limit; shear transfer changes by
43.02%. Internal length caps never engage. Conservative source accounting alone
therefore does not establish an accurate shear-driven response.

A [frozen continuous-production oracle](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-clock-v1.json)
resolves local timing and energy-normalization differences. Its mean factors can
exceed the incoming nominal value when energy grows; these cannot be silently
substituted into the original bounded sink-only multiplier criterion. A separate
scalar/column formulation must establish the production clock and coefficient
normalization before new native validation under unchanged temporal criteria.
The full-hour failure is not uniquely attributed by this local oracle. No finer
ladder, source-policy AD, physical adoption or global preparation follows.''')

replace(repo/'doc/design/optimization-capabilities.md',
        '''Active boundaries, resolved shear production, transported banks and nonlinear-EOS
work remain required. These research compositions establish no default/global
turbulence support.''',
        '''A separate [shear-funded case](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-hour-saved-v1.json)
passes source/energy accounting but fails original time accuracy, with 13.98% and
28.77% fine-pair mixing/heat changes against a 1% bank limit. Its production-clock
and coefficient normalization require reformulation. Active boundaries,
transported banks and nonlinear-EOS work also remain required. These research
compositions establish no default/global turbulence support.''')

replace(repo/'doc/paper/veros-experiments.md',
        '''useful optimizer-scale prediction remain open. Original hourly and signed-energy
failures retain their scope.''',
        '''useful optimizer-scale prediction remain open. A separate [shear-funded
variant](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-hour-saved-v1.json)
verifies physical source accounting but fails the original time-accuracy gate:
fine-pair mixing and heat changes are 13.98% and 28.77% of initial bank against
a 1% limit. Internal length caps never engage. This retains the distinction
between conservative budgets and accurate responses. Original hourly and
signed-energy failures retain their scope.''')

p=repo/'doc/paper/veros-experiment-evidence.json';evidence=json.loads(p.read_text());evidence['snapshot_date']='2026-11-08'
evidence['scope'].append('The separate shear-funded coupled policy verifies native source accounting but fails original full-hour temporal gates:13.98%PE/28.77%heat fine-pair bank changes, with43.02%shear transfer change. No internal caps engage. A frozen exact-source clock resolves a local timing/normalization discrepancy without uniquely attributing the full failure. Original classifications and physical-adoption criteria are unchanged.')
for name in ['native-finite-energy-coupled-shear-saved-v1.json','native-finite-energy-coupled-shear-hour-saved-v1.json','native-finite-energy-coupled-shear-clock-v1.json','native-finite-energy-coupled-shear-time-decision-v1.json']:
    item=ref(b/name);item['path']=str((b/name).relative_to(repo));assert all(r['path']!=item['path'] for r in evidence['supporting_json_evidence']);evidence['supporting_json_evidence'].append(item)
p.write_text(json.dumps(evidence,indent=2)+'\n')

p=repo/'doc/design/optimization-agent-loop.md';text=p.read_text();head=text[:text.index('## Resume block')]
resume='''## Resume block — November 8, 2026

**Goal state:** Active and incomplete. Original criteria and matrix outcomes remain.

**Decision (D4):** The separate shear-funded policy verifies native 10% firststep
production and complete energy recovery, but fails one-hour time accuracy.
Independent reconstruction confirms fine-pair PE/heat changes of 13.98%/28.77%
of initial bank against 1%, and 43.02% shear-transfer change. Internal length caps
never engage (maximum 44.69%). Preserve the successful source accounting and failed
temporal gates separately. No finer ladder or shear-policy AD is admitted.
[Verification](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-hour-saved-v1.json),
[decision/costs](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-time-decision-v1.json).

**Active question:** Can a consistent continuous-production mean-energy rule
remove the resolved source-timing/normalization discrepancy? The [saved frozen
oracle](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-clock-v1.json)
reproduces the native bank but finds firststep differences of -0.336% remaining
energy and +0.468% heat versus exact frozen production. Mean factors are
1.00436/1.00448 at two growing interfaces versus native 0.94616/0.94615. This is
local attribution only; evolving momentum coefficients may also matter.

**Next action:** Define and verify a separately versioned scalar/column rule
against the exact constant-source equation, its zero-source limit and energy
identity. Resolve incoming/available/time-mean viscosity and tracer-coefficient
normalization before native binding. Do not silently relax the original bounded
sink-only factor test. Native source/momentum and unchanged full-hour accuracy
checks remain mandatory after any reformulation.

**Parked:** Original grid useful-update, hourly and signed-energy failures remain;
unsheared full-hour derivative support retains its scope. Adoption remains gated.

**Fallback:** Annual wind numerical error versus ice thresholds (I2).

**Resumption:** No worker remains. Check live processes before numerical work.
Runtime: `PYTHONPATH=. env/veros-verification/bin/python`.
'''
assert len(resume.split())<250;p.write_text(head+resume)
print(json.dumps(dict(status=v['status'],temporal_target_passes=v['temporal_gates']['passed'],guarded_seconds=decision['total_guarded_seconds'],resume_words=len(resume.split()))))
