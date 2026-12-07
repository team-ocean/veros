# Campaign reset: decisions and next assignment

**Operating-policy update, November 29:** The owner prefers open-ended research
with more frequent exploration/exploitation switches and opportunities to
redirect it. The [working loop](optimization-agent-loop.md) supersedes this
review's requirement to commission each successor. ENG-1 remains complete;
scientific evidence, failures and experiment-specific stopping rules below are
unchanged. Earlier deferrals are reasons to reassess a hypothesis, not permission
to rerun it unchanged. The revised grid comparison has not been commissioned.

November 28, 2026. This is an execution review, not new numerical evidence.
The [implementation plan](optimization-implementation-plan.md) still defines the
required deliverables and criteria; [completion gates](optimization-completion-gates.md)
still define scientific support. No unsupported capability is closed by this review.

## What the mixing investigation has established

There is a substantive physical problem in the tested long-run configurations.
The [formulation decision](neutral-tke-formulation-decision.md#decision-and-physical-scope)
records negative stored turbulent energy whose magnitude greatly exceeds the
positive energy. The records exclude roundoff as its explanation. This blocks
physical adoption of those tested policies and further unchanged ten-year
optimization. It does not invalidate every shorter experiment or make a new
turbulence scheme a prerequisite for every campaign objective.

The replacement work has produced real, scoped results. The
[two-step decision](../../benchmarks/results/optimization-continuation/eos5-embedded-two-step-response-decision-v1.json)
verifies energy accounting and the predicted mixing response to one control in
one coastal pair at one starting state. Both declared perturbation sizes and
signs pass. That report explicitly leaves broader state validity and physical
adoption open. Its next archived state lies outside the verified branch before
the proposed opening. A failed branch screen is a scope limit, not permission
to redesign the physics and restart the investment budget.

The plan also contains other important unresolved objectives, including annual
inference, useful finite grid changes, global adjustment, and ocean statistics.
The [ledger](optimization-goal-ledger.md) preserves their different dependencies.
They are not all waiting on this particular replacement. Several already have
negative admission decisions; changing their names does not make reruns useful.

## Review decision

**Park expansion of the mixing research while preserving its results.** This is
an investment decision, not a finding that the science is wrong. Existing
evidence establishes a local result but does not establish that extending this
formulation is the best route to a named required scientific experiment. The
remaining effort is not credibly bounded, and cumulative agent effort is
incompletely recorded. Do not fabricate a historical cost total.

Reopening requires a specific intended experiment, a comparison with repair or
another supported configuration, a fixed representative validation scope, and a
total budget through a useful outcome. Another interesting withheld state or a
successful local derivative check is not sufficient on its own.

At the November 28 reset, local reports identified draft PR #919 and later local
forcing and derivative work. Live PR status was unavailable at the reset.

## Commissioned assignment ENG-1: preserve useful engineering

**Purpose:** Make the engineering value already earned by this investigation
reviewable without commissioning more turbulence research. Serves the plan's
implementation and reproducibility deliverables, including M5.

**Deliverable:** A narrow change or explicitly scoped research contribution with
an understandable motivation, known source/base, appropriate validation, and a
verified local commit/patch or existing PR reference. A finding that no change is
independently useful is also a valid engineering disposition; it does not close
the campaign's missing scientific capabilities.

- [x] Identify which existing change is desirable to Veros maintainers and why.
- [x] Isolate its necessary code, tests, dependencies and limitations.
- [x] Check the selected change once using compatible evidence and necessary regressions.
- [x] Save it and deliver a reviewer-readable disposition, or retain it as research with a precise reason.

**Budget:** One focused activation, at most 90 minutes of active agent effort
including reading, extraction, validation and reporting. At most two targeted
regression commands, each capped at ten minutes and using existing memory/resource
guards. No new ocean simulations, physical configurations, sensitivity campaigns,
or source-law changes. Record effort from this assignment onward; resumptions do
not reset the cap. If reliable effort tracking is unavailable, the one-activation
limit applies. Prompt instructions do not themselves enforce platform budgets.

**Stop:** Finish on delivery, exhausted budget, unavailable source/base, or a
need for additional scientific research. Missing network access may block the
public PR update but must not erase a verified local saved result. Do not
silently broaden this assignment to make a PR look ready.

**Authority:** Select and prepare a useful existing increment autonomously;
preserve all unrelated work. Follow established publication authorization and
destination. Never merge automatically. At completion return the disposition;
ENG-1 cannot commission its own successor or renew itself.

### Delivery on November 29, 2026

**ENG-1 is complete.** The prescribed paired-column experiment lets reviewers
trace how friction on staggered momentum faces supplies mixing work to each
neighbor and check how both columns respond to a change in western-column
turbulent energy. It requires complete wet columns, fixed exterior viscosity,
positive turbulence, stable stratification, free mixing length, and inactive
viscosity caps. Retain it as experimental benchmark code.

[Draft PR #919](https://github.com/team-ocean/veros/pull/919) has head
`846c2549` and stacks on [PR #910](https://github.com/team-ocean/veros/pull/910)
at `3a8a564f`. The local follow-up `cb015c08` adds only a regression for the
first-interval work derivative in both columns. Its fixture matches the archived
opening and its oracle uses the existing independent reconstruction and
0.01 J tolerance. One guarded JAX CPU run with a freshly built native
tridiagonal solver passed 84 tests. The follow-up is saved locally, and the
GitHub check rollup was unavailable.
[Patch](../../benchmarks/results/optimization-continuation/eng-1-prepared-pair-tangent.patch)
· [Validation](../../benchmarks/results/optimization-continuation/eng-1-prepared-pair-regression.json)
· [Independent response](../../benchmarks/results/optimization-continuation/eos5-shared-pair-first-corrected-tangent-decision-v1.json)

The native-forcing and embedded two-step derivative patch remains saved as
research. Its tested response covers one coastal pair, one starting state,
and one control. The withheld state fails the free-mixing-length admission,
and the intended forcing base and stock-limited case still need validation
for public review.
[Embedded two-step record](../../benchmarks/results/optimization-continuation/eos5-embedded-two-step-response-decision-v1.json)

The assignment used one activation with 7 minutes 48 seconds of elapsed goal
time at delivery, including 166 seconds of guarded regression compute at
1.18 GiB peak process-tree RAM. One of two available regression commands was
used. No new ocean simulations ran.

## What follows ENG-1

The next investment should be **one named end-to-end scientific result** from
the original plan: specified inputs, a scientifically useful prediction or
inference, independent evaluation, and a clear conclusion. Choose its actual
case/configuration and complete acceptance path before execution. Do not
substitute another passing toy problem for an unresolved original requirement.
Compare feasible original deliverables against their documented blockers rather
than automatically returning to mixing because it has the richest history.

Replacement-mixing research is a separate possible investment. It can be
commissioned only with the reopening case above; it is not the default successor.
Neither future assignment is commissioned here. At the boundary, present the
recommended assignment, alternative, expected payoff and total budget for a
campaign-level decision. Routine experiments inside a commissioned assignment
remain autonomous. Preserve every original requirement that is still open.

### Investment decision on November 29, 2026

**Defer both candidates.** The grid study is closer to a scientific result. Its
independent reference and verified improvement are already in hand. Neither
candidate has an evidence-supported way through its outstanding numerical checks.

- **M3/G2, thirty-day fixed-domain grid design.** Determine whether moving the
  same 15 vertical levels improves regional temperature and salinity against a
  frozen refined trajectory. The lower bound improves the score by 5.62% from
  the original grid, exceeding the 5% target. Still, all original difference
  scales fail, and at the candidate the derivative predicts a score increase
  for a feasible change that lowers it. Smaller-scale agreement establishes
  local accuracy. Reopening requires a finite-step predictor with independently
  testable errors and a repair for the original-scale failures. Neither is
  established. Completion requires passing the
  original scalar and four profile checks at two adjacent configured scales
  and verifying useful changes, then doing the bounded search and independently
  repeating the full derivative, replay, physical and ordinary-trajectory
  checks at the selected grid. Report its score against the original baseline.
  [Specification](../../benchmarks/results/optimization-continuation/fixed-grid-thirty-day-study-specification.json)
  · [Grid decision](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-radius-v1-decision.json)

- **M1/I1–I4, annual withheld-transport inference.** Quantify how much transport
  predictions vary among mixing and wind controls that fit the same noisy
  profiles. The original annual finite-difference checks failed. Revised tracer
  arithmetic helped both mixing controls in a separate numerical variant, but
  its independently reconstructed full-year wind response still fails Taylor
  admission. There is no bounded repair supported by the evidence. Completion
  requires full annual admission for all three controls, including replay,
  reverse, finite-difference, Taylor and useful-change checks. Then fit the
  noisy profiles within the declared fit region, retaining the errors and
  priors. Verify fitted-point responses and identify weak control combinations.
  Compare nonlinear uncertainty and alternative admissible fits using
  independent ordinary predictions of withheld transports and the day-390–480
  window.
  [Pilot and admission evidence](optimization-completion-gates.md#finite-prediction-and-information)
  · [Independent wind check](../../benchmarks/results/optimization-continuation/annual-extended-wind-full-response-saved-v1.json)

**Investment and exit.** Spend zero further agent effort, compute or attempts
on either case under this review. The coarse grid admission took about five
guarded minutes and the annual preflight about eleven. These measure individual
stages. The unresolved repairs have no defensible cumulative estimate through
validation and reporting. Preserve the frozen reference, finite trials, annual
responses and original failures.

**Owner decision.** If the next assignment must meet the current criteria, name
a different original commitment for review. If the immediate question is whether
any allowed grid change improves the thirty-day score by 5%, use the saved
forward result for that narrower question and retain the open G2 commitment.
