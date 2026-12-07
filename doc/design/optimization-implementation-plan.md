# Implementation and research plan for differentiable ocean experiments

The [35-cell matrix](../../benchmarks/ad_demos/MATRIX.md) organizes seven
scientific tasks across five response regimes. Its programs supply reproducible
experiments with fixed criteria. This plan develops the seven numerical systems
in [optimization capabilities](optimization-capabilities.md) and selects further
experiments according to the scientific conclusions they can establish.

The [completion gates](optimization-completion-gates.md) are the authoritative
status summary, including supported scopes, unresolved checks, and links to
primary reports. The [assessment](optimization-assessment.md) explains feasibility
and cost findings. The [continuation record](optimization-continuation.md) retains
investigation history. The two [paper drafts](../paper/evidence-notes.md) distinguish
the proposed framework from completed experiments and future scientific questions.
The [evaluation protocol](../paper/differentiable-ocean.md#5-a-proposed-evaluation-protocol-for-matrix-experiments)
defines the experiment specifications and reporting distinctions used here.

The recorded baseline contains 18 all-checks-passing cells, 11 completed scientific
target misses, three cases with unresolved verification, and three incomplete
global geometry cases. These combine historical configurations and source
versions. Stable basin equilibria and periodic statistics have narrower scope
than global adjustment or chaotic response. An API shared across these studies
does not transfer their scientific validation.

## Completion criteria

There are two deliverables with different completion criteria.

**Capability baseline.** Publish a reproducible support record for every matrix
cell, including completed outcomes and unsupported configurations. Every claimed
capability must have verified response and derivative calculations, the applicable
solver and independent-validation evidence, and measured resource requirements.
Blocked stages remain incomplete. Publication of this baseline does not complete
the unsupported capabilities or imply that all original programs pass.

**Research investigations.** Global adjustment, chaotic statistical response,
turbulence-policy adoption, and passage design each require a specified question,
prerequisites, a bounded experiment, and a decision to continue, reformulate, or
defer. A report may conclude that the evidence remains unresolved at its budget.
That closes the investigation at that budget without establishing physical
nonexistence or implementing the missing capability.

Support is indexed by task, response, configuration, physics policy, control and
observation families, horizon, and source/runtime versions. Record physical
admissibility, response/derivative verification, solve convergence, scientific
outcome, and cost separately. `physics=default` alone is insufficient when a
neutral-slope or TKE option changes the numerical model.

The original global acceptance lane retains its configuration requirements,
checks, and tolerances. Basin studies establish scoped support and do not promote
that lane. Scientific target misses remain ordinary failed checks. Distinguish
a target missed by evaluated candidates from a target excluded by a verified
bound. A search failure alone proves neither infeasibility nor nonidentifiability.
First-order stationarity alone proves no minimum.

Use positive controls for identifiable recovery, feasible constraints, and
understood responses. New physics, diagnostics, configurations, targets, or
tolerances require an explicitly versioned experiment specification and separate
results. Preserve the original evidence and case identities.

## Execution order and dependencies

The milestone labels retain the scope of the recorded work. Further execution
follows prerequisites and scientific value rather than requiring every matrix
combination before a new study can begin.

| Milestone | Delivered scope or next commitment | Dependency and decision gate |
| --- | --- | --- |
| M0 | Baseline, costs, and failure mechanisms recorded | Maintain provenance and case coverage as evidence changes |
| M1 | Finite-response adapters, checkpoint products, inference tools, and global finite studies delivered within recorded scopes | Resolve the native adjoint discrepancy and annual finite-update limitation. Decide the physical scope of ten-year continuation before dependent optimization. |
| M2 | Fourteen recorded equilibrium/seasonal programs complete on their declared configurations, seven with scientific failures | Retain the basin support baseline. Global adjustment is a separate feasibility investigation in workstream 4. |
| M3 | Conservative geometry foundations, local global-grid design, and adjusted reference fixtures delivered | First verify the native trajectory reverse, then select separate grid-accuracy and physically realizable passage experiments in workstream 6. |
| M4a | Periodic invariant-response baseline delivered outside geometry, including completed target misses | Retain independent forward and fitted-branch evidence. Extend only for a selected study. |
| M4b | Chaotic-ocean response is a conditional research commitment | Establish credible stationary sampling and a resolvable response signal, then compare full-response estimators and cost |
| M5 | Support synthesis and scientific review proceed now | Publish each supported composition and limitation. Update as individual gates clear. |

The native counterexample now has an explicit reverse-only compilation workaround,
a regression and native window/objective validation. Its exact compiler mechanism
and broader callers retain their scope limits. The noisy annual pilot reaches
full tangent/adjoint and replay agreement on a separate prescribed-mixing model,
but is deferred at its finite-scale/Taylor admission gate. The separate fixed-domain
grid study stopped at failed ordinary-difference admission at its original scales. The matched passage
passes native derivatives and useful finite changes but fails spatial refinement.
These bounded commitments are synthesized in the completion gates. A separate
shared-face pressure candidate passes rest and native/finite response checks,
but the passage retains failed horizontal refinement. The annual investigation
resolves frozen-step curvature while retaining its full-response Taylor floor.
The goal ledger tracks their next discriminating numerical and physical studies,
the unresolved grid response and native energy coupling. Global adjusted geometry
and chaotic optimization retain their own forward-response gates. New inference
needs a resolved ordinary-response error floor or an independently justified
numerical error model before another fit.

The separate native finite-bank prerequisite now verifies strict-branch products
and homogeneous common-hour temporal convergence. Its original one-hour step
misallocates mixing despite closed energy, so physical adoption remains gated.
Grid-response localization first fails Southern profiles on day15, with all
original endpoint fields/products replayed. Its candidate mechanisms require
independent attribution. These results advance prerequisites while preserving
all original acceptance criteria and failures in the canonical gates.

### Experiment admission and stopping rules

Before an expensive run, record:

1. The scientific or numerical hypothesis, its competing explanation, and the
   result that would change the next decision. Consult the triage audit's
   `long_response.experiment_history` and other relevant full-horizon evidence.
   State why that evidence does not already decide the proposed experiment.
2. Exact sources, runtime, physics, preparation, controls, response, diagnostic,
   reference alignment, numerical criteria, and independent validation. Frozen
   preparation and differentiated adjustment are different response definitions.
3. Maximum model/product calls, wall time, host/device memory, and required
   sampling precision, using measured costs. Stage admission should account for
   live states, executables, compilation, and the shared-memory reserve.
4. A stop on failed prerequisites or exhausted budget, followed by a decision
   to continue, reformulate, or defer. A larger budget needs a reason tied to
   the observed mechanism. A short-window improvement cannot supersede an
   unchanged failed full-horizon experiment.

Reuse compatible saved states and evaluations before new integrations. Verify
source, input, operator, reference, and runtime compatibility, recomputing the
current residual and observations where required. Independent changed-start or
withheld calculations must remain independent. A saved `running` or waiting
report is not evidence of a live process.

### Numerical accuracy and useful finite changes

Verify the exact response and objective used in the scientific conclusion with
primal replay, JVP/VJP contractions, independent forward perturbations at multiple
resolved scales, and deterministic Taylor checks where applicable. Retain every
failed scale and the original tolerance. Extra scales must be explicitly
configured. Their success does not promote another configuration or horizon.

Also measure the range over which a derivative predicts useful finite changes.
Compare predicted and achieved changes at proposed optimizer steps and at the
stated uncertainty scale. Agreement only at extremely small perturbations can
verify a local derivative while leaving its usefulness for the study unresolved.
Use admissibility checks and ordinary trial evaluations before repeated fits.

For new specifications, allocate numerical errors relative to the physical
effect and inference decision. State residuals, sensitivity residuals,
observational errors, and scientific targets need separate budgets. For an
adjustment residual R, state error is locally governed by the inverse of R_x
acting on the residual, so a small residual alone cannot certify observations
or sensitivities. Estimate or bound their errors and check tighter solves.
Historical criteria remain unchanged. A revised tolerance needs its own
justification and experiment record.

## M0: Maintain the evidence baseline

The [M0 report](optimization-baseline.md) is a completed historical baseline.
Maintain case-indexed dependencies and the canonical support summary rather than
repeating its smoke traversal. Archive configuration, assets, seeds, versions,
checks, memory, and wall time. Refresh numerical evidence when a relevant source,
configuration, or reference changes, targeting the affected dependency paths.
Keep expensive global acceptance opt-in and separate from fast numerical tests.

## 1. Reliable derivatives through the intended physics

### Native reverse correctness

The [reverse-interface audit](../../benchmarks/results/optimization-continuation/geometry-reverse-interfaces-verification.json)
retains a one-step failure with ordinary differences supporting JVP over the
full-state adjoint. Full-state visible-primal and scalar-objective reverses
reproduce the failing gradient, while restricted salinity differentiation agrees
on the tested rays. A newer
[execution reconstruction](../../benchmarks/results/optimization-continuation/geometry-backend-execution-verification.json)
also finds agreeing salinity when full-input gradient outputs are projected.
Disabling backend optimization preserves all measured primals and tangents and
passes the full-state contraction and all 21 saved active-field rays. The
[composition reconstruction](../../benchmarks/results/optimization-continuation/geometry-backend-composition-verification.json)
also verifies the three original native checkpoint windows and zero-control
thirty-day inverse transpose. Saved boundary primals and tangents remain bitwise
unchanged. A [native regression and public API acceptance](../../benchmarks/results/optimization-continuation/device-checkpoint-api-acceptance.json)
now establish an optional reverse-only compilation workaround, including device
state checkpoints. All 93 targeted tests pass. The complete thirty-day public
composition matches the validated host gradient bitwise. No unique compiler
transformation or complete geometry remedy is established. Preserve the explicit
option and validate each new scientific composition before dependent optimization.
The [history-input verification](../../benchmarks/results/optimization-continuation/geometry-history-probe-verification.json)
adds independent ordinary differences and a linear Adams–Bashforth boundary
reconstruction. Use those saved inputs and endpoint differences when isolating
the later thermodynamic reverse; do not repeat the now-discriminated history
sweep without a changed numerical hypothesis.

1. Reuse the fixed state, seed, physical-control ray, and single-entry salinity
   counterexample. Compare differentiated input sets and execution boundaries
   while preserving the native primal and tangent. Use the latest primary
   reports linked from the completion gates before proposing another probe.
2. Reduce the controlled distinction to an actionable cause. Add a regression
   for the failing composition and implement a remedy only with supporting
   evidence. A passing restricted-input reverse is a diagnostic, not a general
   replacement for the required full-state pullback.
3. Map affected callers and configurations. Repeat relevant native one-step,
   checkpoint-window, and complete-objective checks before resuming dependent
   optimization. Preserve historical successes with their scope rather than
   either invalidating or extending them without evidence.

### Physical-policy decision

The [unstable-interior](tke-gradient-investigation.md) and
[surface-stencil](neutral-parity-investigation.md) neutral investigations have
different scopes. Their zero-slope options and the separate default-off
positive-updated-TKE diffusion policy change the numerical model.

The [bounded formulation decision](neutral-tke-formulation-decision.md) retains
the named policies as research configurations and defers ten-year constrained
optimization. The saved negative-energy deficit exceeds the positive energy
under both tested TKE policies. A physical replacement must specify nonnegative
TKE and its work source or coupled consuming-flux limit before another global
preparation. Compare forward
fields, energy terms, resolved circulation, and derivative behavior using saved
states and matched runs. Small endpoint circulation changes and closed discrete
budgets alone do not settle physical adoption or positivity. Decide whether to
adopt a justified formulation, retain a restricted research configuration, or
defer the affected ten-year study before further optimization.

### Acceptance gate

The selected model has explicit physical scope, and its exact scientific response
passes the required derivative, replay, and finite-update checks. Extend validation
to the actual control families, seasons, preparations, and horizons. Physical
changes require their own forward validation as well as numerical regressions.

## 2. Affordable long integrations and derivatives

Host checkpoint adjoints, streamed/grouped tangents, explicit control Jacobians,
recorded forcing replay, accumulated objectives, and bounded storage are delivered
within their [verified scopes](compiled-compatibility-validation.md). Use these
paths for new studies after their relevant correctness gates pass.

1. Choose products according to control and objective dimensions. Small control
   families can use complete streamed Jacobians, while many-control scalar
   objectives benefit from reverse products. Record which path is validated.
2. Validate new closure, geometry, and implicit-response compositions at the
   requested horizon. Auxiliary objectives do not certify a terminal objective.
3. Measure full workflows, including preparation, compilation, replay, reference
   construction, rejected trials, and validation. Separate resumed-stage costs
   from whole-case costs and reserve memory beyond checkpoint slots.

One compiled timestep with host orchestration remains the execution baseline.
Additional compilation machinery requires a substantial, repeatable end-to-end
gain well beyond a few percent or a demonstrated material workflow benefit.
Account for compilation, memory, and maintenance complexity and establish why
the benefit needs the proposed machinery. Operator timings alone do not justify
adoption. Execution speed does not resolve derivative conditioning.

### Acceptance gate

The exact response has verified values and derivatives, bounded measured resource
use, and reproducible replay. A performance change passes native correctness and
repeated matched whole-workflow comparisons before adoption.

## 3. Inference, constrained optimization, and uncertainty

Convergence-controlled inverse tools, constrained searches, covariance products,
and observation-design helpers are delivered. Noiseless twins establish numerical
recovery. Their numerical rank does not establish recovery at realistic noise.

The next scientific pilot asks how much compensating mixing and forcing changes
can alter a withheld transport prediction while fitting observations within
specified errors. Use an existing small global control family and a verified
annual response. Fit profiles with declared noise, priors, and admissible physics.
Reserve transport and a later forward window for independent evaluation. Verify
the later window's forward calculation before interpreting it.

Keep control transforms, observations, priors, residuals, and solvers outside the
numerical timestep. Extract a shared production analysis module only when these
workflows establish a stable common interface.

1. Specify errors, correlations, prior amplitudes, and the acceptable data-fit
   region. Compare prior and observation-scaled sensitivities and report weak
   combinations as well as numerical rank.
2. Test recovery and prediction with noisy synthetic observations before real-data
   inference. Add a controlled forcing or resolution mismatch as a separate
   specification when testing robustness to model discrepancy.
3. Explore alternative admissible fits and their withheld predictions. Extend
   the existing small-amplitude covariance check with a small set of nonlinear
   forward checks at the declared uncertainty scale.
4. Broaden posterior or ensemble work if those checks expose consequential
   nonlinearity, alternative solutions, or an inadequate local uncertainty model.
   Estimate its sampling cost before committing.

For constrained perturbations, distinguish feasible witnesses, solver stopping,
stationarity, complementarity, and evidence for local optimality. The opt-in
ten-year witness retains its failed stationarity check. Revisit that search only
after the physics and derivative decisions justify its scientific interpretation.

The local immediate-response restriction and the equilibrium/statistical
all-candidate information bounds close unchanged searches for those targets.
Preserve their failures. New controls, errors, priors, or observations define new
experiments with their own predictions and bounds.

### Acceptance gate

The pilot quantifies prediction ambiguity under stated data and physical
constraints, with verified derivatives, meaningful finite-update checks, and
independent forward predictions. Real observations and the
[AMOC resilience study](amoc-resilience-research.md) depend on their relevant
numerical and inference gates, not completion of unrelated closure, geometry,
or chaotic-response work. Claims about recovery, branches, or coupled climate
still require the additional experiments specified in that proposal.

## 4. Equilibrium and seasonal response

Implicit equilibrium and annual responses are delivered on the forced dissipative
basin. Global adjustment has no accepted root, stable annual orbit, or verified
implicit sensitivity in the remaining geometry studies.

Treat global adjustment as a feasibility investigation for a selected physical
question. First establish repeatable forward maps and resolve the applicable
physical-policy and derivative limitations. Use saved residuals and products to
distinguish slow adjustment, inaccurate products, poor conditioning, and a
possibly inappropriate attracting-root assumption. Failure to converge does
not distinguish these explanations by itself.

Compare a bounded change of preparation, continuation, or physically motivated
preconditioning only when it tests an identified mechanism. Preserve multistep
histories, full native residuals, inventory constraints, gauges, and phase.
Estimate stability on the admissible prognostic space, including sensitivity
and observation accuracy under tighter solves and changed starts.

### Decision gate

Proceed to implicit inference or geometry optimization only with an accepted
state, stable selected branch, and independent derivative evidence. Otherwise
report the tested configuration, method, budget, and remaining uncertainty, then
continue with a justified new hypothesis, choose a physically motivated study
configuration, or defer. A finite-window response can answer a different stated
question. A climatological mean cannot substitute for a periodic orbit.

## 5. Trainable closures and independent references

The conservative hook and all five corrected reference programs are delivered
on their declared basin configurations. The local bound excludes the requested
tendency target in the shared positive-diffusivity family. Longer-response fits
pass their tendency targets but fail the circulation-transfer target.

Close unchanged fitting and reference-generation campaigns. A new closure study
must first decide what missing transport physics or state information it tests.
Use saved aligned tendencies and circulation errors to establish whether the
proposed family can represent the correction and influence the target response.
An enlarged network within an excluded flux family cannot remove that restriction.

Test representability, relevant budgets and energetics, and a short embedded
rollout before generating new refined adjusted climates. Preserve the independent
reference domain, forcing, integration measure, projection, normalization,
boundary terms, and withheld states. Specify the baseline process replaced or
augmented, including how double counting is avoided.

### Decision gate

A justified new family passes its numerical and physical checks before longer
transfer experiments. Evaluate tendency accuracy, embedded stability, and
withheld circulation separately. Preserve weights when testing transfer without
refitting. Signed column fluxes fitting a dataset alone do not justify an adopted
closure or demonstrate rollout skill.

## 6. Geometry and compatible partial-cell physics

Conservative remaps, moving levels, compatible partial-cell kernels, independent
references, local global-grid design, and native adjusted fixtures are delivered
within the scopes linked from the completion gates. Trajectory design awaits
workstream 1. Global adjusted combinations also await workstreams 4 and 7.

Choose two separate experimental specifications:

The [selected specifications and native passage pilot](geometry-study-specifications.md)
now instantiate these lanes. The passage's geometry and ordinary finite depth
responses verify, while the original stratified-rest failure and its mixing
diagnosis remain explicit. A separately versioned physical initialization passes
native derivatives, useful finite changes and matched opening-volume checks.
Its spatial-refinement gates fail, so optimization is deferred pending resolved
transport. Excavation-event remapping remains open. The fixed-domain grid map, one-day scientific
objective and independent thirty-day reference are verified. The thirty-day
coarse native transpose passes, but ordinary objective and profile differences
fail at every declared scale, and its stopping rule precludes fitting. A separate
original-model check passes the same tolerances at two smaller scales without
replacing those failures. The independently verified lower-bound finite trial
exceeds the original five-percent score target; candidate-point derivative checks
and numerical admission remain open. The completion gates retain all failures and
the excluded ice-mask hypothesis.

- **Grid accuracy.** Hold the physical domain, forcing, total depth, and level
  count fixed. Optimize placement against an independent refined solution using
  common physical observation coordinates and measures. Check that moving the
  grid cannot improve the score merely by moving its measurement.
- **Physical passage design.** Use a strait or channel configuration with a
  realizable opening and a transport diagnostic that measures the intended
  exchange. Preflight allowed depths, wet connectivity, and the discrete
  realization before adjustment or optimization. The original four-level closed
  basin cannot demonstrate its proposed sustained-exchange objective.

For both, declare inventory and momentum conventions, remap prognostic histories,
and rebuild metrics, density-related fields, pressure operators, boundary
conditions, and gauges. Preserve fixed-concentration bathymetry semantics unless
a caller explicitly requests another policy. Verify resting states, budgets,
geometry-dependent products, and useful finite changes. A continuous aperture
needs an independently evaluated discrete realization with stated physical
equivalence. Retain physics guards outside validated support.

### Decision gate

Complete a selected finite-response study after its full derivative gates pass.
Extend it to adjustment or statistics only when that response exists within the
tested scope and supplies useful information for the question. New idealized
configurations add evidence without completing the original global cells.

## 7. Statistical response

### M4a: Periodic invariant-response baseline

Retain the completed basin mean, variance, and smooth-event studies and their
independent forward comparisons. These evaluate phase populations of a stable
annual attractor. They do not measure chaotic variability or validate rare-event
ocean response. Extend the periodic provider only for a selected composition.
Annual adjustment evidence can be reused under exact compatibility checks.

### M4b: Conditional chaotic-ocean research

The [full-response feasibility study](chaotic-response-feasibility.md) supplies
independent density references and NILSS/NILSAS comparisons. Bounded shadowing
can omit a resolved invariant-response contribution. The
[shadowing evaluation](shadowing-evaluation-plan.md) is a candidate-method study,
not a commitment to adopt one of those estimators.

1. Establish a credible stationary sampling regime for the selected ocean,
   distinguishing ongoing adjustment from variability. Compare calendar-matched
   windows, changed starts, longer preparation, correlation times, and effective
   sampling precision. Failed drift screens through years 21–50 leave this open.
2. Measure a forward finite-response signal and its uncertainty for a small
   control set. Compare perturbation sizes to separate finite-step bias from
   noise. Independent finite differences remain a candidate primary estimator.
   Any paired-run variance saving requires measured covariance.
3. Budget tangent growth, unstable-subspace size, near-neutral directions,
   orthogonalization, replay, and any higher derivative products. Compare a
   scalable full-response method with forward ensemble alternatives only after
   the sampling and signal prerequisites are credible.
4. Validate the full response against independent references as well as its
   internal transpose identities. Check changed starts, phases, segment sizes,
   windows, and sample populations. Define the attractor or occupancy assumptions
   and handle the forcing phase and constrained state consistently.

### Decision gate

Adopt an estimator only where its bias, uncertainty, finite-perturbation behavior,
and cost support the declared scientific decision. Start with means. Variances
and event proxies additionally require sampling and smoothing-width studies.
No resolved stationary regime or affordable derivative signal means the ocean
study remains unsupported at the tested budget. Continue, reformulate, or defer
explicitly. Internal reference-system success cannot complete that ocean gate.

## M5: Publish the support baseline and review selected compositions

Perform support synthesis now, maintaining a record for all 35 cells with links
to exact configurations, complete programs or blocked stages, retained checks,
independent references, and measured costs. Keep the canonical status in the
completion gates and the historical evidence in the assessment and continuation.
Update the experimental paper and evidence index when its selected evidence
changes, preserving the distinction between demonstrated and proposed questions.

For each claimed composition, verify the actual response, control map, objective,
and independent evaluation even when its components pass separately. Completed
scientific failures can conclude unchanged experiments. Unsupported combinations
remain explicit and need no repeated optimization merely to fill the matrix.

Each further implementation slice should address one identified limitation,
include its targeted verification, and update support evidence. Each scientific
experiment should establish a stated result or narrow a stated uncertainty at
its declared budget. These gates determine which capabilities to extend next.
