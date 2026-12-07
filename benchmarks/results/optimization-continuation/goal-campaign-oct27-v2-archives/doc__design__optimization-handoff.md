# Active differentiable-ocean goal handoff

The single goal remains active and incomplete. The [plan](optimization-implementation-plan.md)
defines requirements, [completion gates](optimization-completion-gates.md) define
canonical status, and the [44-row ledger](optimization-goal-ledger.md) records
commitments and dependencies. Preserve the existing uncommitted work and every
original failure. No commit or PR was created in this slice.

## Current execution

No numerical worker remains live. The CPU curvature worker is terminal and
[independently verified](../../benchmarks/results/optimization-continuation/annual-cpu-curvature-verification.json).
Its AD-free even remainder has order 0.46345, excluding accelerator-only arithmetic
as a sufficient explanation of the annual floor. The first CPU setup failure and
the subsequent 42-field strict tangent-primal replay failure remain preserved.
Do not restart those workers or infer liveness from an old saved running report.

Next, complete and run a bounded independent kernel preflight for
`benchmarks/results/optimization-continuation/tracer_increment_override.py`.
The source-audited process-local candidate changes both native implicit tracer
solves to an increment RHS formed from wet-face flux differences. It is written
but untested. Compare constants, surface forcing, dry/bottom edges, independent
long-double conservative equations and residuals of the rounded assembled matrix.
This is an arithmetic hypothesis, not a production change or accepted remedy.
Only a justified preflight improvement admits a fresh full annual comparison
with its own baseline/product and unchanged original gates.

The [native energy proposal](../../benchmarks/results/optimization-continuation/native-finite-energy-proposal-v1.md)
is ready for implementation. It couples actual four-level native T/S flux work
to finite W-grid banks and credits physical new-gradient shear work separately
from backward-Euler numerical damping. Its native timestep, active-root derivative
and two-column checks remain unimplemented. Preserve the original signed-TKE
failures. Do not replace native validation with the previous two-layer helper.

The passage smooth-front experiment is terminal and independently verified.
Its pressure/inventory/storage checks pass; paired transport still differs 23.72%
against 10%. Saved time histories show an oscillating depth-uniform component.
Analyze its contribution to paired exchange before another ocean run. Do not tune
front widths or claim a continuum transport. The goal remains active.

## Results that should not be repeated unchanged

- The native full-state reverse has the existing explicit reverse-only compiler
  workaround and native/thirty-day acceptance. Its unique compiler mechanism and
  broader scopes remain open.
- Shared-face pressure corrects the passage's physical partial-cell rest defect
  and passes native/finite checks in a separate linear-EOS energy-disabled model.
  [Axis refinement](../../benchmarks/results/optimization-continuation/passage-resolution-axes-verification.json)
  attributes the tested transport error mainly to horizontal refinement, about
  43.2%, versus 1.7% vertically. No resolved passage or optimum is established.
- The original annual tiny vertical pair has identical convection and ice masks.
  Independent pressure LU retains the floor; ordinary backend-opt0 preserves all
  125 baseline fields and perturbed observations bitwise. Separate neutral-source
  reconstruction also retains predicates. Five extended-arithmetic samples do
  not provide a full annual error bound.
- [Localization](../../benchmarks/results/optimization-continuation/annual-local-defect-verification.json)
  reproduces the original values and product and supplies full input snapshots.
  The annual floor remains failed. No noisy fit or withheld forecast was run.
- [Finite-reservoir mixing](../../benchmarks/results/optimization-continuation/energy-limited-column-verification.json)
  passes 13 independent two-layer/two-column balance/product checks. Native
  multilevel turbulence, resolved work sources and transport remain open.

## Runtime and provenance

Use `PYTHONPATH=. env/veros-verification/bin/python` from the repository root.
GPU workers require host access; the sandbox cannot see its NVIDIA driver.
Use the admitted resource guards and serialize numerical GPU jobs. Small bounded
CPU analyses may overlap only when their specification permits it.

[Source compatibility](../../benchmarks/results/optimization-continuation/annual-convection-source-compatibility.json)
verifies that only seven evidence-index tuples in `triage.py` differ from the
historical annual sources. All numerical sources remain byte-identical.
Do not bypass a new mismatch. Historical sources and failed driver attempts are
preserved. The neutral probe's first 300-second attempt is terminal despite its
last worker JSON retaining `running`; a bounded continuation completed only the
missing negative response using saved baseline evidence.

The original matrix remains 18 passing, 11 completed scientific target misses,
three unresolved-verification cases and three incomplete global geometry cases.
The [campaign reconciliation](../../benchmarks/results/optimization-continuation/goal-campaign-oct27-reconciliation.json)
is a frozen earlier audit of selected new workers, not whole-goal completion.
Further results need their own evidence/index/cost reconciliation.
