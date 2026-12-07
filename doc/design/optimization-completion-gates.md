# Optimization support status and decision gates

This is the authoritative status summary for the
[implementation and research plan](optimization-implementation-plan.md).
The [goal ledger](optimization-goal-ledger.md) tracks individual commitments,
dependencies, remaining work, and next actions across all seven workstreams.
The [assessment](optimization-assessment.md) supplies feasibility and cost
analysis. The [continuation](optimization-continuation.md) preserves investigation
history. Update this summary when verified evidence changes a capability or its
next decision. The table does not describe live job status.

## Recorded case outcomes

The [preserved inventory](../../benchmarks/results/optimization-triage/assessment-salt-cell-oct26.json)
and [paper evidence index](../paper/veros-experiment-evidence.json) retain the
selected reports and their hashes. The interpretation below follows the
[experimental draft](../paper/veros-experiments.md#22-matrix-overview).
The newer [capability audit](../../benchmarks/results/optimization-triage/assessment-passage-grid-oct27.json)
indexes native reverse execution, the scoped compilation workaround, GPU checkpoint
acceptance and separate passage evidence while preserving the same original matrix
outcomes. It records 80.05 guarded
worker-hours across the accumulated historical inventory, rather than the cost
of the new passage slice alone.

| Outcome | Cells | Scope |
| --- | ---: | --- |
| All recorded checks pass | 18 | Historical configurations and sources, including verified staged completions |
| Completed scientific target misses | 11 | Complete programs retaining scientific criterion failures |
| Verification unresolved | 3 | Ten-year trajectory perturbation, annual trajectory observation design, thirty-day trajectory geometry |
| Incomplete | 3 | Global equilibrium, seasonal, and statistical geometry |

The eleven target misses comprise perturbation local/equilibrium/seasonal/statistics,
all five closures, and observation equilibrium/statistics. Their conclusions
range from bounds excluding a target within a stated family to searches that
miss the target without proving infeasibility. The original inventory labels
these records as 18 passing, 12 with failed checks, one incomplete, and four
unverified configurations. Preserve that inventory alongside this interpretation.

Adjusted nongeometry studies use a forced dissipative basin. Completed statistical
studies use its stable periodic invariant response. Neither establishes global
adjustment or chaotic-ocean response. The original global acceptance lane remains
open. Publishing scoped support does not complete an unresolved matrix program.

## Capability status

Each claim includes its configuration, physics policy, controls, observations,
horizon, and source/runtime scope. Physical admissibility, numerical verification,
solver convergence, scientific outcome, and cost remain separate assessments.

| Workstream | Delivered evidence | Outstanding decision or gate |
| --- | --- | --- |
| 1. Physical derivatives | Global finite-response studies, targeted kernels, an optional reverse-only compilation workaround with native regression and thirty-day objective validation, and a bounded neutral/TKE adoption decision | Exact compiler mechanism and broader caller validation remain open. The full geometry program and useful finite updates remain unverified. TKE adoption and further ten-year optimization are deferred pending an admissible energy formulation. |
| 2. Long integration | Host/disk checkpoint adjoints, optional device state checkpoints with native composition validation, streamed/grouped tangents, forcing replay, and annual/ten-year products in recorded scopes | Verify each selected composition and useful finite changes. Performance adoption needs matched whole-workflow evidence. |
| 3. Inference and uncertainty | Converged noiseless twins, constrained searches, covariance/design tools, local nonlinear variance comparisons, and a bounded noisy-pilot admission investigation | Noisy annual fitting is deferred at its failed numerical admission. Resolve the ordinary-response Taylor floor or independently justify a new error model before fitting. The original finite-profile prediction remains failed. The modified-policy feasible witness is not a minimum-cost certificate. |
| 4. Adjustment | Basin equilibrium/annual implicit responses, stability, independent changed-start/perturbed solves, and a bounded global feasibility decision | No accepted global root or annual orbit. Further unchanged global solves are deferred pending an admissible physical configuration and a discriminating solver hypothesis. |
| 5. Closures and references | All five corrected reference programs complete, with scientific failures retained | Close unchanged fitting. A broader family needs a modeling decision, representability and response diagnosis, budgets, and short rollout validation before new adjusted references. |
| 6. Geometry | Conservative remaps, compatible partial-cell kernels, local global-grid design, adjusted fixtures, a scoped native transpose workaround, fixed-domain observations and a frozen refined reference, a bounded thirty-day grid admission, and a realizable idealized passage with native derivatives and useful finite responses | Full global trajectory geometry remains unverified. Passage optimization is deferred at failed matched spatial-refinement gates. The thirty-day fixed-domain grid study is deferred at failed ordinary-difference admission; no grid fit was run. |
| 7. Statistics | Periodic invariant responses, independent forward checks, full-response reference benchmarks, NILSS/NILSAS comparisons, and a bounded ocean sampling decision | M4a retains its basin scope. M4b is deferred pending an admissible configuration, credible stationary ocean sampling, a resolved response signal, and an affordable validated full-response estimator. |

The [MPI terminal-cotangent follow-up](../../benchmarks/results/optimization-continuation/checkpoint-terminal-seed-decision-v1.json)
reproduces a checkpoint stall when only some ranks supply a terminal seed. The
saved patch for PR #890 rejects mixed presence before replay. On one, two, and
four CPU ranks, valid rank-local seeds agree with a separately differentiated
recurrence. This verifies the checkpoint interface in that scope.
The same review patch handles zero-step windows without tracing the timestep.
A callback with no derivative rule reproduces the original failure. The
corrected terminal carry and setting gradients agree with an analytic
calculation in serial and at one, two, and four CPU ranks. Positive horizons
retain their derivative preflight. [Combined patch and verification](../../benchmarks/results/optimization-continuation/checkpoint-pr890-followups-decision.json)

## Evidence governing the next decisions

### Native trajectory reverse

The [full thirty-day GPU program](../../benchmarks/results/optimization-continuation/geometry-trajectory-deterministic-gpu-serial-compile/result.json)
fails its initial inverse transpose gate. A
[one-step counterexample](../../benchmarks/results/optimization-continuation/geometry-one-step-transpose-verification.json)
and [single-entry salinity counterexample](../../benchmarks/results/optimization-continuation/geometry-salt-cell-verification.json)
have independent ordinary differences supporting JVP and excluding the full-state
adjoint under the original tolerance. The selected-entry discrepancy is about 1.6%.

The [suffix reverse](../../benchmarks/results/optimization-continuation/geometry-suffix-reverse-verification.json)
agrees on that ray. Disabling step rematerialization
[preserves the failing gradient](../../benchmarks/results/optimization-continuation/geometry-no-remat-verification.json).
The later [reverse-interface verification](../../benchmarks/results/optimization-continuation/geometry-reverse-interfaces-verification.json)
finds that full-state visible-primal and scalar-objective reverses reproduce all
124 fields of the failing carry gradient. Restricting differentiation to salinity
passes the tested physical-salinity and selected-entry comparisons. Objective
construction and primal materialization alone do not explain the difference.
A subsequent [salinity-plus-parameters measurement](../../benchmarks/results/optimization-continuation/geometry-native-step-salt-parameters-gpu/result.json)
and addition of temperature also pass their selected-entry and native primal gates.

The newer [backend execution reconstruction](../../benchmarks/results/optimization-continuation/geometry-backend-execution-verification.json)
changes the next decision. With the same full differentiated input set, retaining
only the salinity gradient yields the agreeing restricted salinity array bitwise.
Disabling XLA backend optimization preserves all 124 native primal and tangent
fields bitwise and gives full-state contraction `-2.53535675903063`, versus JVP
`-2.5353567590306003`. All 21 saved active-field rays pass at the unchanged
`rtol=1e-5`, `atol=1e-9`, as does the independently FD-validated salinity entry.
The corrected salinity array agrees bitwise with both restricted and projected
reverses. Requested-input activity alone therefore does not explain the failure.
Execution-dependent intermediate arithmetic or compilation remains unresolved;
these comparisons do not identify a unique compiler pass or prove a compiler bug.

The [history-input investigation](../../benchmarks/results/optimization-continuation/geometry-history-probe-verification.json)
extends this scope. A source-verified ordinary NumPy thermodynamic suffix agrees
with all 124 native GPU endpoint fields under the original primal criterion.
Two-scale differences for previous temperature and salinity tendencies support
the optimization-disabled reverse and exclude the original gradients. The
salinity-history gap is about 2.15%. These are additional full-carry inputs,
not geometry-control perturbations. Their linear Adams–Bashforth dependency
locates discrepant effective cotangents at that boundary. It does not identify
the responsible later operation or establish GPU checkpoint correctness.

The first NumPy attempt stops at its 384 MiB cap before a baseline. A preparation
profile finds incidental JAX imports. Guarding device inventory by the configured
backend permits the numerical probe to complete at 342 MiB without changing
equations or the 1500 MiB reserve. That metadata-only fix is adopted and tested
for both backends. The verification binds its exact AST change and all unchanged
numerical sources. The GPU composition accepts this explicit metadata
source compatibility; no numerical source comparison is bypassed.

The [thirty-day composition reconstruction](../../benchmarks/results/optimization-continuation/geometry-backend-composition-verification.json)
verifies the workaround at the original zero-control inverse objective. Its
adjoint contraction is `-2.5194621897923026`, versus JVP
`-2.5194621897901315`. All three native ten-step checkpoint windows pass the
original strict transpose criterion. All 124 primal and tangent fields at each
of four saved boundaries remain bitwise identical. The guarded run costs
191.2 seconds and peaks at 3123 MiB. This clears the specified composition
experiment, while preserving the original finite-scale failures and the full
case's unresolved classification. It does not identify a compiler mechanism,
or validate useful finite geometry updates.

The [native transpose observer](../../benchmarks/results/optimization-continuation/geometry-transpose-observer-verification.json)
preserves all 124 fields of the failing gradient. Its eight tridiagonal solutions
have independent relative residuals near `1e-16`, but the Redi transpose matrices
represent a different effective diffusivity. Independent solves with those
matrices reproduce the wrong tracer-history gradients. The
[coefficient reconstruction](../../benchmarks/results/optimization-continuation/geometry-coefficient-replay-reconstruction.json)
finds all 6409 substantial differences in one of four flattened lanes. Frozen
matrices and differentiated diagonal construction both pass reduced GPU tests.
This narrows the failure to coefficient replay within the compiled reverse context.
Observing K33 and its sums changes the gradient to the agreeing backend-opt0
array bitwise, so that observer is rejected as evidence of the original K33 value.
Identity barriers at the transpose inputs and directional-sum boundary both leave
the failing gradient unchanged and are rejected as remedies. The compiler mechanism
remains open.

The [public API acceptance](../../benchmarks/results/optimization-continuation/device-checkpoint-api-acceptance.json)
verifies a scoped production workaround. `reverse_compiler_options` on
`CheckpointedIntegrator` can disable backend optimization only for the reverse
executable, leaving ordinary and tangent compilation unchanged. The new native
regression retains all 124 floating carry inputs and parameter gradients. An
independent dense two-stage tracer transpose detects the original salinity-history
failure and passes with the workaround, without changing the oracle or tolerances.
All 93 targeted support, checkpoint, CLI and native tests pass.

Optional `checkpoint_device` places state RAM checkpoints on the GPU using
independent copies. A [controlled storage comparison](../../benchmarks/results/optimization-continuation/checkpoint-device-memory-verification.json)
saves 1032 MiB of peak host RAM for sixteen native payloads, with all 2192 restored
fields bitwise equal. Earlier validation methods retaining host mirrors fail the
useful memory-saving gate and remain preserved. The
[public thirty-day workflow](../../benchmarks/results/optimization-continuation/geometry-public-device-checkpoint-verification.json)
passes every original window and complete inverse transpose gate. All boundary
primals/tangents and window/control gradients match the validated host reference
bitwise. It uses ten slots within a sixteen-slot capacity, costs 181.4 guarded
seconds and peaks at 3703 MiB host RAM and 4.49 GiB active GPU buffers. The latter
excludes additional allocator reservations. This establishes feasible GPU storage,
not a matched whole-workflow memory or speed gain. Host storage and compiler
defaults remain unchanged. Annual inference and useful finite geometry updates
retain their separate acceptance gates.

Prior pressure accuracy, sparse-LU, and isolated primitive results remain in the
continuation. Consult these controlled comparisons before another probe. The
next task is to validate the next selected scientific composition and useful finite
changes under the explicit workaround, while retaining the unresolved compiler scope.
`CheckpointedIntegrator._reverse`, finite-response window
adjoints, and direct/full-state `OceanMap` reverses are relevant caller families.
They are candidates for scoped validation, not established failures in every
configuration. Historical passing cases retain their exact evidence.
Dependent trajectory geometry optimization remains blocked.

The published research stack uses typed CUDA tridiagonal solves and includes
updated transport arithmetic. Its two selected dense tracer-history reference
values reproduce the archive exactly. A 150-second run and a staged retry with
one forward executable and a 225-second limit both stopped in the native reverse
phase before returning a gradient. The two attempts use 376.13 guarded seconds.
[Published-stack resource decision](../../benchmarks/results/optimization-continuation/published-reverse-decision-v2.json)

A separate phase measurement on the same stack traces the 137-variable,
two-parameter reverse in 7.62 seconds and lowers it in 1.50 seconds. A
compile-only run reproduces the StableHLO hash and takes 165.26 seconds to
produce an executable. Cold compilation alone exceeds the approximately
147 seconds available in the staged reverse attempt. The raw graph and both
timings are saved. The compile-only worker stops before dispatch.
[Phase measurement](../../benchmarks/results/optimization-continuation/published-reverse-lowering-v1/result.json) ·
[Compile-only measurement](../../benchmarks/results/optimization-continuation/published-reverse-compile-v1/result.json)

A fresh worker loads that default reverse graph's exact cache key and completes
the one-step native comparison. All 137 replay fields match the ordinary
trajectory bitwise. Both tracer-history samples pass against independent dense
transposes and match the archived optimization-disabled values bitwise. Cache
seeding takes 229.41 guarded seconds and the warm run takes 120.56 seconds,
including the 18.64-second executable load. The initial cache preflight failure
is retained. This verifies the selected one-step published configuration.
The legacy default failure, wider derivative checks, and repeatable
whole-workflow performance remain separate commitments.
[Verified cache replay](../../benchmarks/results/optimization-continuation/published-reverse-cache-v2-decision.json)

In the [warm worker](../../benchmarks/results/optimization-continuation/published-reverse-cache-v2-warm/result.json),
setup and ordinary evaluation take 76.04 seconds, or 65.3% of worker time.
The reverse phase takes 40.45 seconds, including the 18.64-second load. The
remaining 21.81 seconds are recorded together. The successful seed and warm
jobs total 349.97 guarded seconds. The matching uncached attempt stops at
225.61 seconds without a result, so the record supplies a timeout bound
for one run and no completed uncached workflow timing. Keep cache reuse
scoped to the verified configuration.
[Uncached guard](../../benchmarks/results/optimization-continuation/published-reverse-v2-default-guard.json)

The [cached tracer-seed comparison](../../benchmarks/results/optimization-continuation/published-reverse-tracer-seeds-v2-decision.json)
checks both original columns across every wet level of the old temperature
and salinity history slices. The mixed, temperature-only, and salinity-only
terminal seeds pass all 162 comparisons against independent dense forward
columns at the original tolerances. The cross-tracer responses are exactly
zero on those slices. The separated results sum exactly to the mixed result,
and all three forward replays match 137 fields bitwise. One verified cache
load and no cold reverse compilation serve the three calls. This evidence
covers the sampled histories on one build and time step. The legacy failure
and the complete-objective and longer-horizon gates remain open.

The [day-10 pressure comparison](../../benchmarks/results/optimization-continuation/published-anchor-pressure-v1-decision.json)
tests the same cached reverse on the retained larger-positive geometry carry.
It matches an independent 2,320-cell wet pressure solve at all 26 selected
old zonal and meridional momentum-history entries. Centered native steps at
`3e-4` and `1e-4` pass the original scalar tolerance in both directions. The
largest relative full-wet pressure response error is `2.94e-8`. All 137 model
fields match at restore and replay, and the worker loads the recorded reverse
executable once. The result covers the day-10 to day-11 pressure response.
The original thirty-day finite-inverse gate remains open.

The [day-10 to day-20 pressure comparison](../../benchmarks/results/optimization-continuation/published-anchor-pressure-window-v1-decision.json)
matches all 137 archived endpoint fields and reuses the verified reverse cache.
Only the smaller zonal pair passes the centered tolerance. In each of the
other three pairs, the negative perturbation switches off the same day-17 TKE
recipient and suppresses its day-18 diffusivity activation. The positive-side
pressure differences agree with the baseline adjoint at both scales.
[Held-out crossing tests](../../benchmarks/results/optimization-continuation/published-anchor-pressure-crossing-v1-decision.json)
bracket the estimated thresholds in both momentum directions. A single
`1.56532e-6` pressure jump estimated from one prior crossing predicts both
held-out changes to within `5.64e-7` of its magnitude. These are separate
momentum perturbations and a pressure observation. The original centered
failures and the thirty-day finite-inverse decision remain in force.

The [inverse-observation transfer test](../../benchmarks/results/optimization-continuation/published-inverse-switch-transfer-v1-decision.json)
uses the original northern-temperature observation and all 96 fixed inverse
observations and weights. On the fixed positive geometry path, one training
crossing predicts four held-out momentum perturbations, including a day-20
northern-temperature jump of `-3.22e-7 K` and a thirty-day loss jump of
`3.95e-6`. The [saved geometry counterfactual](../../benchmarks/results/optimization-continuation/published-inverse-switch-counterfactual-v1-decision.json)
uses that observation jump on the archived active-recipient path. It reduces
the two-radius derivative gap from `0.193601` to `0.004030` in magnitude and
makes the tolerance intervals overlap. This is an observation-space prediction
for a single-recipient intervention. The [native replay](../../benchmarks/results/optimization-continuation/published-inverse-recipient-intervention-v1-decision.json)
then excludes that recipient for day 17 from the same incoming carry. It
reconstructs the redistribution over 14,506 remaining wet recipients and
conserves total allocated work to `9.1e-17` relative. The focal day-18
diffusivity stays at background. Independent day-20 and day-30 reconstruction
places both the temperature and full-loss jumps within 0.4% of prediction.
The intervention reduces the original two-radius gap by 97.5% and produces
overlapping diagnostic intervals. The original ordinary responses still fail
the centered derivative gate. The one-day exclusion isolates the numerical
mechanism and leaves physical adoption and fitting unopened.

On the same published stack, the original four-control geometry direction
passes one-step full-carry transpose and ordinary finite differences. The
native products agree within `2.44e-14`. Both original radii, `3e-4` and
`1e-4`, pass `rtol=1e-5, atol=1e-9` with fixed topology. Their centered
products differ by `3.12e-6` against the prespecified `6.34e-6` stability
limit. The ordinary baseline, checkpoint replay, and tangent primal agree
bitwise across 137 fields. The combined worker timed out after the first
pair, and an ordinary-only worker completed the second pair against the
same baseline. The original source result and longer-horizon gates retain
their decisions. Both workers used 321.77 guarded seconds in total.
[Verified geometry direction](../../benchmarks/results/optimization-continuation/published-directional-v1-decision.json)

On the published source with the original nonstable neutral policy, the
thirty-day geometry inverse loss gives centered differences of `-3.06858`
and `-2.87498` at the two historical fallback radii, `1e-5` and `3e-6`.
Their allowable derivative intervals are disjoint at the original
`rtol=2e-3, atol=1e-8`. All 576 training observations agree with an independent
host reconstruction and the four perturbed paths retain baseline topology
at the initial state and all three observation boundaries. The gap persists
under fixed linear loss weights. The quadratic term changes by only
`8.82e-5` of the total `0.19360` gap. Northern temperature at day 20 in the
layer centered at 2,495 m produces the largest single contribution, 68% of
the signed gap. The historical tangent for this layer is dominated by
temperature changes, with a much smaller direct change in volume weights.
The original loss stage uses 180 ordinary steps in 148.59 guarded seconds and
stops before derivative compilation or fitting.
[Ordinary loss comparison](../../benchmarks/results/optimization-continuation/published-inverse-ordinary-v1-decision.json) ·
[Loss partition](../../benchmarks/results/optimization-continuation/published-inverse-loss-partition-v1.json) ·
[Historical layer tangent](../../benchmarks/results/optimization-continuation/published-inverse-layer-reference-v1.json)

All five published paths replay bitwise at days 10 and 20. The day-20
temperature slope gap is `0.0149954 K` per unit control. Direct observation
weights and the initial remap each account for less than `5e-10 K` of that
gap. Recorded vertical mixing contributes `0.0150024 K`, with small offsets
from advection and neutral/skew mixing. Most of the signal is in the column
at 22°N, 22°W. Day 18 has the largest daily increment. The maximum local
temperature-budget residual is `6.54e-16 K`. Weight replay and daily tracer
accounting cost 225.46 guarded seconds in total, with 100 additional native
steps and zero derivative products.
[Matched weights](../../benchmarks/results/optimization-continuation/published-inverse-weights-v1/result.json) ·
[Verified daily layer budget](../../benchmarks/results/optimization-continuation/published-inverse-layer-budget-v1-decision.json)

A separate exact replay captures the full mixing column on days 17–20.
Independent volume-weighted solves reproduce all native temperature increments
within `5.48e-15 K`. Diffusivity supplies the three-day gap in this column.
On day 18 only the larger positive perturbation exceeds the background
diffusivity at the interface above the target layer. Local TKE is
`9.19e-6 m²/s²`, versus `1.24e-7 m²/s²` at baseline. Replacing just that
input with baseline TKE returns diffusivity from `1.12e-4 m²/s` to the
`5.18e-5 m²/s` background. Holding only that interface at its same-day
baseline in the independent solves reduces the three-day gap magnitude by
99.985%. This stage uses 100 ordinary timesteps in 129.61 guarded seconds
and zero derivative products.
[Independent column solves](../../benchmarks/results/optimization-continuation/published-inverse-vertical-column-v1-decision.json) ·
[Saved TKE closure check](../../benchmarks/results/optimization-continuation/published-inverse-vertical-closure-v1-decision.json)

On day 17, only the larger positive perturbation has positive incoming TKE
at the focal interface and receives the legacy redistribution of advective
energy there. Independent column budgets reproduce native TKE within
`7.77e-21 J/kg`. With that recipient excluded and the same total work
redistributed among the remaining recipients, focal TKE falls from
`9.19e-6` to `6.32e-8 J/kg`, below the day-18 activation threshold of
`4.25e-6 J/kg`. Holding the other inputs fixed gives a `9.13e-6 J/kg`
jump across zero incoming TKE. The optional bounded allocation caps the
direct local transfer at the incoming positive energy, `6.68e-12 J/kg`
at this point. The source replay uses 85 ordinary steps in 128.82 guarded
seconds and zero derivative products.
[Source attribution](../../benchmarks/results/optimization-continuation/published-inverse-tke-source-v1-decision.json) ·
[Conservative frozen-column comparison](../../benchmarks/results/optimization-continuation/published-inverse-tke-conservative-v1-decision.json)

On the same five frozen states, the bounded allocation conserves total
advective work within `2.42e-15` relative and satisfies the interior
energy-account bound. It moves about 25% of the work among recipients.
The surface share rises from 2.8% to 9.4%. With the rest of the focal
column update held fixed, the five TKE values remain below the day-18
activation threshold. At zero incoming TKE the isolated allocation is
continuous with unequal one-sided slopes. Its native JVP selects the
inactive side. The original frozen states still contain negative TKE over
65.2% of the nominal interior W volume. These checks cover allocation
and a fixed column update. The coupled energy balance and trajectory
require separate validation. The replay and isolated product check use
133.30 guarded seconds and 85 ordinary steps.
[Frozen domain allocation](../../benchmarks/results/optimization-continuation/published-inverse-bounded-allocation-v1-decision.json) ·
[Recipient switch products](../../benchmarks/results/optimization-continuation/published-inverse-allocation-zero-v1-decision.json)

With both optional components applied to the frozen day-17 column, focal
TKE stays between `6.26e-8` and `6.32e-8 J/kg` on all five paths. Applying
positive-part diffusion with the legacy allocation still leaves the larger
positive path above the activation threshold. Seven wet levels retain
negative TKE after advection in each column with both components applied.
The CPU JAX column kernel agrees with independent complementarity and work
accounting within `8.42e-21 J/kg`. This check uses 1.41 guarded seconds
and no ocean steps.
[Frozen optional column](../../benchmarks/results/optimization-continuation/published-inverse-optional-column-v1-decision.json)

### Ten-year physics and constrained forcing

The original-policy trajectory derivative remains unresolved. Under the separate
default-off TKE diffusion option, all eight heat updates and initial-state
optimization complete. The [CUDA-bound cached replay](../../benchmarks/results/optimization-continuation/terminal-heat-completed-replay-gpu-bound.json)
verifies the heat composition without new ocean calls. The
[constrained run](../../benchmarks/results/optimization-continuation/public-tke-terminal-constraint-resume/result.json)
reaches the ten-percent target but fails stationarity, `0.0078913` versus `0.001`.

[Saved-state budgets](../../benchmarks/results/optimization-continuation/public-tke-long-budget-validation.json)
close through ten years. A
[matched forward comparison](../../benchmarks/results/optimization-continuation/public-tke-ten-year-forward-comparison-current/result.json)
finds small endpoint heat/AMOC changes, while both policies retain negative stored
TKE over about 64% of weighted volume. An
[independent signed-energy reconstruction](../../benchmarks/results/optimization-continuation/tke-admissibility-reconstruction.json)
finds negative-energy magnitudes 56–140 times the positive energy in both policies
across all three saved years. The signed global means are negative. The
[formulation decision](neutral-tke-formulation-decision.md) retains both options
as explicit research configurations, adopts neither as the default, and defers
further ten-year constrained optimization. Physical TKE is required to be
nonnegative, with an explicit source or flux limit for work at exhausted energy.
A signed deficit reservoir would need a separate modeled balance. Clipping alone
would add substantial unaccounted energy. This closes adoption at the tested
budget while leaving an admissible replacement open.
A [finite-reservoir column prerequisite](../../benchmarks/results/optimization-continuation/energy-limited-column-verification.json)
now couples the actual backward-Euler T/S mixing flux to separate finite TKE
and background-work reservoirs. Thirteen checks pass, including an independent
implicit solve and physical potential-energy reconstruction, exhausted/feasible
controls, dissipation, donor-limited two-column energy transfer, repeated source
balance and smooth-branch products. Clipping only the energy leaves an unfunded
0.401818 J gain in the unit-area control; coupled flux limiting prevents it.
This separate two-layer linear-EOS experiment changes no native TKE model.
Multilevel native coupling, resolved energy production, transport, active-boundary
conventions and forward validation remain open before a global preparation.
These results do not promote the original-policy cell.

### Native finite-bank research formulation

The [actual native multilevel primal study](../../benchmarks/results/optimization-continuation/native-finite-energy-primal-v1-verification.json)
passes 20 research steps, including 16 consecutive funded steps, an active flux
limit, resolved shear and conservative two-column W transport. Independent dense
solves, actual potential/kinetic energy increments, positive heat ledgers and
per-W bank balances pass. The original unfunded native control retains negative
TKE. Physical new-gradient shear funds the bank. Backward-Euler damping is a
separate heat ledger; the historical old-gradient diagnostic contains twice that
damping and cannot be credited unchanged. Scope remains a flat four-layer
linear-EOS tile without background mixing or external work.

The [saved-product reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-derivatives-v1-saved-verification.json)
verifies three native JVPs, complete VJP and 36 FD groups in a strictly limited,
shear-driven, transporting tile. All 14 saved physical endpoints pass native
systems and energy balances. Unique active-interface gaps exceed 0.0994 of the
bank scale and positive logfactor slopes exceed 0.99998 across the tested pairs.
The exact-zero endpoint is physical and finite; four reported diffusivity ratios
are undefined as 0/0. That failed driver is preserved. The
[missing near-zero endpoint](../../benchmarks/results/optimization-continuation/native-finite-energy-corner-v1-verification.json)
passes positivity, independent roots and per-W balance (relative residual
1.95e-16). Its 0.038 J mixing work is below the inherited 590.6 J bulk-state recovery
bound, so relative PE/KE accuracy at that amplitude is unverified. No derivative
is claimed at an active boundary.

[Saved coefficient rates](../../benchmarks/results/optimization-continuation/native-finite-energy-timescales-v1.json)
give damping times of 129–158 s and one-hour dtγ≈27.93. Closed budgets and positivity
leave temporal adequacy unresolved. A frozen initial-rate rule selects
14.0625/7.03125/3.515625 s over one hour. The [recovered common-hour study](../../benchmarks/results/optimization-continuation/native-finite-energy-temporal-recovery-v3.json)
verifies all1792native pairs and complete145-array payloads. The fine-pair PE/heat
allocation difference is0.5011% of the initial bank; resolved orders are1.000002
and1.000000. All declared temporal criteria pass. The original3600sstep
overallocates PE by62.16% of the bank relative to finest, so its physical temporal
adequacy is rejected despite closed budgets and discrete derivative checks.
Orders below recovery floors remain unresolved. A hardcoded schema-count failure
stops before stepping, and a later JSONboolean serialization failure follows all
completed steps; both are preserved. Saved-only reconstruction avoids any ocean
rerun. Scope remains homogeneous stable linearEOS, with active-boundary and
broader-work obligations before production/global adoption.

### Finite prediction and information

Annual observation design passes its nonlinear transport-variance check but
fails the prescribed finite T/S update. The
[source-frozen scale verification](../../benchmarks/results/optimization-continuation/observation-profile-scale-verification.json)
finds all twelve profile groups agree at `3e-7` and `1e-7`, without a clean Taylor
plateau or full Jacobian validation. Keep the finite-update gate failed.
The new noisy inference pilot requires independently verified products and
ordinary forward checks at its stated uncertainty and update scales.

The [annual physical screen](../../benchmarks/results/optimization-continuation/annual-physics-screen.json)
also rejects reusing the preserved default or positive-diffusion TKE states as
nonnegative turbulent-energy models. At preparation and annual endpoints,
negative energy occupies 43–54% of weighted volume and its integrated magnitude
is 7–23 times the positive energy. The
[new pilot specification](../../benchmarks/results/optimization-continuation/noisy-annual-prediction-specification.json)
therefore selects a fresh global annual response with externally prescribed
positive mixing and no prognostic TKE/EKE/IDEMIX. This is a separate physical
model, with frozen preparation, correlated profile errors and explicit priors.
It requires full annual numerical admission before noisy fitting and independent
ordinary predictions through day 480. It does not adopt a turbulence formulation
or resolve the original annual observation-design failure.

The [fresh annual reconstruction](../../benchmarks/results/optimization-continuation/noisy-annual-preflight-verification.json)
verifies all three 120-day device-checkpoint windows, exact observation replay and
agreement of the complete three-column Jacobian with the selected checkpoint
pullback. The ordinary finite-difference gate nevertheless fails for isopycnal
mixing at all four configured scales from `0.003` to `0.0001`, with only
1, 0, 2 and 5 of twelve groups passing. Fitting stops. This costs 665.8 guarded
seconds at 3137 MiB host RAM, 2.02 GiB peak active GPU buffers and 4.00 GiB
allocator pool. Removing prognostic TKE alone is insufficient for this admission.
The changed physical model and this failed gate remain separate from the original
annual observation-design case. Finer derivative and unchanged prior-scale
responses must be distinguished before deciding whether nonlinear inference is
admissible.

The [bounded scale follow-up](../../benchmarks/results/optimization-continuation/noisy-annual-scale-verification.json)
keeps all prior and error amplitudes unchanged. All six prior-axis changes pass
the declared 0.25-noise-RMS prediction screen, with errors from 0.0051 to 0.2273.
Isopycnal mixing passes all twelve groups at `3e-6` and `1e-6`, with Taylor order
1.99. Vertical mixing also passes both finite-difference comparisons, but its
Taylor remainder plateaus near `1.3e-9`, above the fixed `1e-10` floor. That gate
fails, and the wind-column finer check and noisy fitting are not run. The probe
costs 169.1 guarded seconds at 1268 MiB host RAM, with no new AD products.
The noisy-pilot investigation is deferred at this numerical admission budget.
This does not establish that the vertical derivative is wrong or that its
remainder matters relative to the observation errors. Resolving that floor or
specifying an independently justified numerical error model is required before
another derivative-based fit. Do not lower priors/noise, relax this gate, or
repeat the same scales to promote the failed admission. The noisy inference
capability remains open.

All-candidate local Gaussian bounds limit equilibrium and statistical observation
variance reduction to 19.18% and 17.53%, below the original 20% target. The
[statistical ensemble verification](../../benchmarks/results/optimization-continuation/statistics-observation-ensemble-verification.json)
retains its completed 64-climate check. Close unchanged sensor searches, keeping
the failures and their prior/error/candidate assumptions visible.


The [annual tiny-pair activity replay](../../benchmarks/results/optimization-continuation/annual-convection-activity-verification.json)
reproduces all three original 360-day responses bitwise at vertical controls
0 and ±1e-6. All 1080 executed diffusivity arrays reconstruct exactly from input
`Nsqr`; no wet internal convective masks change. Switching is excluded for this
pair, while its failed Taylor floor remains unchanged. The 50.7-second guard
peaks at 1251 MiB. Its initial source admission stops before setup because the
historical evidence index differs by seven metadata tuples. Exact AST restoration
verifies that change and all numerical sources remain byte-identical before the
accepted replay. The [independent sparse-LU pressure oracle](../../benchmarks/results/optimization-continuation/annual-pressure-lu-verification.json)
then retains Taylor remainders `1.2795e-9` and `1.2555e-9` at the same scales.
All twelve profile groups pass, but Taylor order is 0.01725 and the original
floor remains failed. Baseline observations move by only `7.86e-12` in whitened
norm, and representative independent linear residuals are below `1.5e-15`.
Iterative pressure arithmetic alone is insufficient. A separate
[annual ice-activity reconstruction](../../benchmarks/results/optimization-continuation/annual-ice-activity-verification.json)
replays the same tiny pair bitwise and finds identical masks at all 5477 active
cell-steps. Independent monthly reconstruction verifies actual heat/salt forcing.
Ice switching is also excluded for this pair. The [ordinary compilation comparison](../../benchmarks/results/optimization-continuation/annual-forward-opt0-verification.json)
leaves all 125 baseline fields and all four saved perturbation observations
bitwise unchanged with backend optimization disabled. It therefore retains the
failed floor and excludes that execution distinction. The [neutral reconstruction](../../benchmarks/results/optimization-continuation/annual-neutral-activity-verification.json)
then preserves every original tiny-pair observation and finds identical reconstructed
stable predicates for all 360 steps. Standalone/native coefficient differences
are below `8.3e-18`, although they are not bitwise, limiting claims about original
compiled intermediates. Five independent NumPy double/extended evaluations retain
predicate signs with coefficient differences below `1e-15`. These local samples
supply no full annual error bound. The first worker reaches its 300-second cap
after two complete responses. A separate 121.4-second continuation reuses those
schedules and the baseline archive to complete only the negative response.
The [time-resolved native reconstruction](../../benchmarks/results/optimization-continuation/annual-local-defect-verification.json)
then preserves original boundary observations bitwise and matches the complete
Jacobian product. Marginal daily remainders first cross `1e-10` at day 14 and
`1e-9` at day 250; these daily metrics differ from the original three-time
covariance norm. Day 250 has a local temperature residual near `7.8e-9 K`.
Complete model, diagnostic, parameter and tangent inputs are archived at three
threshold crossings. The original annual norm remains `1.2569e-9` and failed.
The [frozen-step reconstruction](../../benchmarks/results/optimization-continuation/annual-frozen-step-verification.json)
verifies all 125 input fields and resolves quadratic one-step curvature with
Taylor order 2.00004. Local profile remainders fall below `1e-10` at `3e-7`
and `1e-7`. The [full annual test](../../benchmarks/results/optimization-continuation/annual-curvature-range-verification.json)
at those independently selected amplitudes still fails: all twelve profile
groups pass, but remainders are `1.3159e-9` and `7.7822e-10`, with order 0.478.
This rejects local curvature range as a sufficient explanation and closes further
smaller-amplitude trials under that hypothesis. No noisy fit is admitted.
A [saved-input EOS comparison](../../benchmarks/results/optimization-continuation/annual-eos-derivative-precision-verification.json)
finds that derivatives of the existing stable density-anomaly expression reduce
sampled arithmetic error by factors 11–21 against an independently checked
extended reference. The [native annual candidate](../../benchmarks/results/optimization-continuation/annual-eos-anomaly-verification.json)
confirms improved sampled GPU arithmetic, all 172 initial inputs, exact tangent
primal replay and agreement with the original product. Its remainders remain
`1.2854e-9` and `1.2625e-9`, order 0.01634, while every profile group passes.
The candidate is insufficient as a stand-alone remedy and is not adopted.
The original gate stays open. The first kernel-wrapper provenance lookup failure
is retained alongside the corrected, 154-second guarded numerical experiment.
The [saved-input branch reconstruction](../../benchmarks/results/optimization-continuation/annual-neutral-sampled-branches-verification.json)
finds no horizontal-sign changes at the three archived inputs. It also verifies
a stronger bound for this vertical-only response: constant `K_iso=1000` and
`taper<=0.6224594` keep the tapered coefficient below the `1000 m²/s` floor
at every finite slope. Thus the K11/K22 maximum arm cannot change in this scope.
The CPU comparison restores all 172 original inputs and reconstructs the same
native matrix to backend precision, but its
[strict tangent-primal replay](../../benchmarks/results/optimization-continuation/annual-cpu-backend-v2-cpu/result.json)
fails at day120 before finite-difference admission. Forty-two fields differ;
maximum temperature discrepancy is `4.17e-12 K`. This is a retained numerical
execution difference, not proof of an incorrect derivative. The [forward-only CPU continuation](../../benchmarks/results/optimization-continuation/annual-cpu-curvature-verification.json)
reuses the completed ordinary baseline and bitwise-identical operator. It also
fails its necessary symmetric-curvature test: even remainders `9.9274e-10` and
`5.9664e-10` give order 0.46345 without an AD target. Accelerator-only arithmetic
is therefore insufficient. Neither CPU derivative support nor noisy inference
is promoted. The next candidate tests increment arithmetic in the actual implicit
tracer solves against independent conservative linear systems and constants
before admitting another full annual comparison.
The [actual native increment preflight](../../benchmarks/results/optimization-continuation/tracer-increment-preflight-verification.json)
passes independent 70-digit dense solves, conservative flux residuals, exact
constants, wet/dry edges and forced controls. Near-constant RMS errors improve
by factors 2.5–6.4. Its [complete annual vertical test](../../benchmarks/results/optimization-continuation/annual-tracer-increment-verification.json)
then passes the unchanged twelve profile-group criteria, exact tangent primal
replay and Taylor order 1.87621, with remainders `9.0638e-10` and `1.1538e-10`.
This clears that selected numerical candidate gate. It changes no production
source or original failed record. Remaining isopycnal/wind, unchanged-prior,
native reverse/checkpoint and fitted-point gates remain required before adoption
or noisy inference.
The [remaining-column reconstruction](../../benchmarks/results/optimization-continuation/annual-tracer-increment-controls-verification.json)
passes isopycnal Taylor order 1.99466, but tiny wind differences fail weak first
North Atlantic profile groups. Their derivative norms are about `3.09e-5` and
`1.21e-5`; error-times-amplitude is near `1e-12`. The campaign stops before prior
screens. The [original-scale continuation](../../benchmarks/results/optimization-continuation/annual-tracer-increment-wind-verification.json)
also fails, with strongly asymmetric remainders near0.23. Its
[intermediate-scale activity replay](../../benchmarks/results/optimization-continuation/annual-tracer-increment-wind-mid-verification.json)
finds changed convection and ice masks. A separate
[conditioning probe](../../benchmarks/results/optimization-continuation/annual-wind-conditioning-verification.json)
bounds the sampled first-order convection crossing but does not bound ice.
Fixed affine profile coordinates improve projection precision while preserving
the observation derivative and noise model. The
[corrected saved projections](../../benchmarks/results/optimization-continuation/annual-wind-centered-saved-reconstruction/result.json)
still fail weak wind groups at 3e-6, with no changed convection or ice masks.
The 1e-5 pair changes six ice-mask cell-steps despite unchanged convection.
The first projection driver shadows its fixed reference and fails; complete
saved native fields permit correction without another integration. Preserve
both the driver failure and corrected numerical failure. Further unchanged
centering/scale trials are closed. The next arithmetic candidate centers only
salinity advection, retaining its constant-field continuity term; its
[source preflight](../../benchmarks/results/optimization-continuation/tracer-advection-centering-v1-cpu/result.json)
improves sampled salinity precision about 4× with unchanged limiter decisions.
Native/annual validation remains open. Fixed criteria, physical noise and priors
remain unchanged; no fit, production adoption or matrix promotion follows.

The [native annual salinity-advection trial](../../benchmarks/results/optimization-continuation/annual-salt-advection-verification.json)
retains all 172 original inputs, exact tangent-primal observations and agreement
with the old wind product. Weak first North Atlantic groups nevertheless fail at
both 3e-6 and 1e-6 without convection or ice-mask changes. Better sampled source
arithmetic is insufficient for the full response. Close this stand-alone
candidate without scale, prior or noise tuning; no fit or adoption follows.

### Global adjustment and sampling

[Steady-map preparation](../../benchmarks/results/optimization-continuation/global-equilibrium-forward-preparation-deterministic-gpu/result.json)
reduces the state residual from `13.8350` to `0.418631`, above the archived root
threshold below `1e-12`. Negative TKE persists. Subsequent
[native and polynomial linear trials](../../benchmarks/results/optimization-continuation/global-equilibrium-prepared-linear-gpu/result.json)
reach residuals `0.117523` and `0.152919`, both above Newton admission `0.1`.
[Independent reconstruction](../../benchmarks/results/optimization-continuation/prepared-linear-verification.json)
confirms those values and distinguishes the root threshold from its tolerance
parameter. No accepted root, stable branch, or global implicit sensitivity follows.

The best combination of the two saved directions has a relative linear
residual of `0.0883074` across all 2,332,800 coordinates. A full residual
evaluation and an exact dual certificate over three eddy-energy coordinates
bound the optimum below the original `0.1` threshold. The proposed trial
states all retain negative current-slot TKE. One coordinate stays below
`-0.0154 m²/s²` throughout the segment from the prepared state to the full
step. The two checks use 2.41 guarded seconds. A fresh native product,
nonlinear line search, and physical admission remain open.
[Linear span](../../benchmarks/results/optimization-continuation/prepared-linear-span-v1.json) ·
[TKE witness](../../benchmarks/results/optimization-continuation/prepared-linear-span-tke-v1.json)

Two of the saved residual inequalities also bound the TKE change at that
coordinate over every two-direction combination meeting the original linear
threshold. The exact nonnegative combination of these inequalities bounds
the full-step TKE increment strictly below zero. The same current-slot TKE
therefore remains at or below `-0.0154155452 m²/s²` for every original
trial multiplier. This excludes the entire saved span under the current TKE
prerequisite. The check uses 1.00 guarded second with no new ocean calls or
native products.
[Exact envelope certificate](../../benchmarks/results/optimization-continuation/prepared-linear-span-tke-envelope-v1.json)

An [independent phase-zero replay](../../benchmarks/results/optimization-continuation/global-adjustment-phase-zero-v2-decision.json)
recovers all 2,332,800 packed coordinates on the original prepared state and
verifies the histories, pressure gauge, density, stratification, and wind
stress. The archived forcing selects January at phase zero. The midpoint
interpolation convention in the later build would change wet-face stress by
16.9% zonally and 26.5% meridionally. The complete payload was saved before
the worker timed out.

Across [all eleven saved preparation checkpoints](../../benchmarks/results/optimization-continuation/global-adjustment-preparation-tke-saved-v1-decision.json),
the endpoint root residual falls by a factor of 33 while the scaled distance
to nonnegative current TKE grows by a factor of 20. The worst value changes
from `-7.70e-4` to `-1.54e-2 m²/s²`. A physical correction therefore needs
a packed infinity norm of at least `15.42` at the final checkpoint. The
best saved linear-residual candidate has norm `4.47`. These sampled states
support deferring further unchanged preparation and a transpose for this
candidate. The [saved support audit](../../benchmarks/results/optimization-continuation/global-adjustment-tke-support-v1-decision.json)
finds that the number of negative current interfaces falls from 14,094 to
9,383 while the summed packed deficit grows 18.44-fold. More than 91%
of the final deficit is on interfaces already negative at the first
checkpoint. A correction at the saved direction's infinity-norm radius
necessarily leaves at least 124 current interfaces negative.

The [saved advection reconstruction](../../benchmarks/results/optimization-continuation/global-adjustment-tke-advection-saved-v2-decision.json)
uses the retained tendency slots and verifies the surface clamp before
advection. At the last checkpoint, 99.989% of the post-transport deficit
is on interfaces that were already negative before that transport update.
Advection produces 343 negative surface values after the clamp. Those
surface deficits account for less than 0.01% of the unweighted final sum.
The [observed implicit column solve](../../benchmarks/results/optimization-continuation/global-adjustment-tke-column-v1-decision.json)
replays the full archived map bitwise and independently closes the
column budget. At the worst persistent interface, inherited energy
accounts for most of the negative TKE, and the signed volume sources
add a negative contribution of `1.04e-5 m²/s²`. The
[nonnegative-input replay](../../benchmarks/results/optimization-continuation/global-adjustment-tke-projection-v1-decision.json)
replaces all 28,156 negative TKE history coordinates by zero. The
observed matrices and sources are identical at both columns. The
map recreates 8,152 negative interfaces before advection and leaves
8,130 after it. The packed root residual remains 0.418631. This
excludes this state-only projection as an admissible repair of the
saved input. The original root and physical gates remain open.

The [focal source budget](../../benchmarks/results/optimization-continuation/global-adjustment-funding-screen-v1-decision.json)
finds a negative integrated implicit right-hand side with zero incoming
TKE, positive surface mechanical forcing, and stable stratification. The
[saved global bound](../../benchmarks/results/optimization-continuation/global-adjustment-funding-coverage-v2-decision.json)
certifies a negative integrated right-hand side in at least 37 of 2,320 wet
columns, including 31 of 35 with zero incoming TKE throughout. Closed
vertical diffusion and nonnegative damping cannot produce a nonnegative
implicit solution at unchanged sources in those columns. Existing scoped
column laws have no verified transfer to this source and geometry regime.
An [independent source subtraction](../../benchmarks/results/optimization-continuation/global-adjustment-advective-work-source-v1-decision.json)
keeps the focal interior source deficits when `P_diss_adv` is removed
from the implicit right-hand side at fixed coefficients. The related
report in the stock 1° setup includes a later EKE failure beyond the
scope of this prepared 4° TKE diagnosis. [Issue #922](https://github.com/team-ocean/veros/issues/922)

The [fixed-column boundary test](../../benchmarks/results/optimization-continuation/global-adjustment-surface-debit-v1-decision.json)
removes the interior tracer-mixing work while retaining the archived surface
forcing and implicit matrix. The focal column still has a negative integrated
right-hand side. With zero initial wave energy and the 1° repair's source
routing applied to that frozen ledger, the surface-only input needed for
nonnegative raw TKE is 0.706 mW/m², about 3.8 times the mechanical surface
input. The existing surface clamp clears the remaining negative level in
this column by adding energy. An [independent forcing and EOS reconstruction](../../benchmarks/results/optimization-continuation/global-adjustment-boundary-work-v3-decision.json)
recovers the signed surface debit at both archived columns within
`1.1e-15 W/m²`. Heating and freshening both demand work at the focal column,
while salinity restoring offsets most of the heating work at the comparison
column. The 4° result describes one archived state with fixed tracer and
momentum inputs. [PR #923](https://github.com/team-ocean/veros/pull/923)
has separate [two-day evidence for the 1° cold start](../../benchmarks/results/optimization-continuation/global-one-degree-energy-day-two-verification.json).

The [surface work coverage check](../../benchmarks/results/optimization-continuation/global-adjustment-boundary-coverage-v3-decision.json)
restores the archived forcing controls and coastal donor fields. Surface
tracer work exceeds wind input in 36 of the 37 certified deficit columns,
including 30 of the 31 that start with zero TKE. Native and independently
reconstructed work agree on those signs. Four heat-work magnitude checks
miss the original reconstruction tolerance and are retained. The
[surface-only rerouting bound](../../benchmarks/results/optimization-continuation/global-adjustment-boundary-rerouting-bound-v1-decision.json)
still certifies a negative integrated RHS in 12 columns, seven of which
start with zero TKE. Their combined shortfall is at least `1.0e12 J`
in the frozen TKE update. The certification holds with wider numerical
margins. The other 25 columns require further evidence on feasibility.

A [phase-zero replay and independent column reconstruction](../../benchmarks/results/optimization-continuation/global-adjustment-interior-source-balance-v1-decision.json)
identifies prescribed interior tracer mixing as the remaining sink in the
seven certified empty-TKE columns. After rerouting surface work, their
integrated implicit right-hand sides still sum to a `1.48e12 J` shortage.
The independently reconstructed vertical conversion and nonlinear EOS terms
combine to a `2.66e12 J` interior debit. Removing those terms from the frozen
right-hand side yields nonnegative raw TKE in all seven solves. This also
holds when the algebraic comparison routes EKE dissipation to initially
empty internal waves and takes tracer-advection work out of TKE. Positive
incoming TKE in the nearby comparison columns is insufficient by itself to
guarantee nonnegative native TKE. That calculation holds the remaining
diffusivity and tracer response fixed.

A [native 4° replay](../../benchmarks/results/optimization-continuation/global-adjustment-native-diffusivity-v1-result.json)
removes the prescribed vertical tracer diffusivity and treats surface tracer
work as external to TKE. All wet levels have nonnegative raw TKE after the
implicit solve. In the seven previously empty columns, the remaining
diffusivity gives zero interior tracer work. An [independent enthalpy audit](../../benchmarks/results/optimization-continuation/global-adjustment-finite-tracer-budget-v2-decision.json)
partitions the finite tracer change after accounting for the measured
tracer-equation residuals. Two columns miss the combined tolerance before
that accounting. This budget uses the 24-hour tracer step. The TKE source
update uses the 30-minute momentum step.

The saved Adams–Bashforth term then creates 943 negative wet levels,
including 45 in columns that started with zero TKE. A [current-tendency
Euler reconstruction](../../benchmarks/results/optimization-continuation/global-adjustment-euler-inventory-v2-decision.json)
removes all 943 negatives and conserves occupied W-grid TKE inventory
to roundoff. This comparison covers one archived state and the same
Superbee flux tendency.

The [coupled Euler replay](../../benchmarks/results/optimization-continuation/global-adjustment-euler-rollout-v1-result.json)
matches that first step and conserves occupied W-grid TKE during transport
on both steps. It stops on the second step, when transport makes one wet
level negative despite a positive raw solve. An [independent reconstruction](../../benchmarks/results/optimization-continuation/global-adjustment-euler-split-v1-decision.json)
shows that the same flux would have left the old stock positive everywhere.
At the failed level, implicit damping has reduced the solved stock to
`2.130e-6 m²/s²`, below the `2.186e-6 m²/s²` drained by the old-state
flux. Replacing the time extrapolation alone therefore fails the coupled
positivity test. The next comparison needs fluxes computed from the solved
stock and an occupied-volume outflow bound. The partial-cell wave budget
and original adjustment gates remain open.

The [post-solve donor-cell replay](../../benchmarks/results/optimization-continuation/global-adjustment-donor-rollout-v1-result.json)
keeps the first Euler step to reach the identical failure state. The
donor-cell update leaves the original failed level at `2.10e-6 m²/s²`.
Every wet level has positive TKE and EKE through seven donor-cell steps,
with an outgoing fraction below 0.056 per substep and roundoff-level
transport inventory changes. An independent face budget agrees with the
archived velocity normalization and the updated TKE. A [same-stencil
comparison](../../benchmarks/results/optimization-continuation/global-adjustment-donor-order-v1-decision.json)
finds that computing the donor-cell increment from the old stock and
adding it after the solve still creates a negative level, at a neighboring
cell. This verifies the post-solve ordering on the archived path. A
representative initialization, longer forcing window, and coupled energy
and response checks remain open.

With donor-cell transport active from the first step, the [earliest saved
state](../../benchmarks/results/optimization-continuation/global-adjustment-withheld-donor-v1-result.json)
keeps TKE positive and conservative during transport. It fails the EKE
gate. The [saved-input screen](../../benchmarks/results/optimization-continuation/global-adjustment-eke-admission-v1-decision.json)
finds that all 14 negative endpoint EKE levels were already negative at
the start. The next comparison uses the earliest saved state with all
three EKE slots nonnegative.

On that [EKE-admissible state](../../benchmarks/results/optimization-continuation/global-adjustment-admitted-donor-v1-result.json),
the raw TKE solve has 696 negative levels across 515 columns. EKE stays
positive and donor-cell transport creates no additional negative levels.
All wet columns have a positive integrated TKE right-hand side. The
[independent source reconstruction](../../benchmarks/results/optimization-continuation/global-adjustment-advection-work-v1-decision.json)
finds that uniform charging of numerical tracer-advection work exhausts
small local TKE stocks. The existing bounded work redistribution clears
all 696 levels with the recorded matrix and sources held fixed. This
preserves the signed global work to roundoff and raises the surface share
from 2.6% to 7.2%.

The [native bounded allocation](../../benchmarks/results/optimization-continuation/global-adjustment-native-advection-work-v1-result.json)
matches that first-step prediction with the implicit matrix unchanged.
The [extended replay](../../benchmarks/results/optimization-continuation/global-adjustment-advection-work-crossing-v1-result.json)
keeps TKE and EKE positive in every wet cell for 16 steps without a surface
TKE correction. The numerical work changes from a debit to a credit
between steps 9 and 10. An [independent signed-work and column audit](../../benchmarks/results/optimization-continuation/global-adjustment-advection-work-crossing-check-v1-decision.json)
reproduces all 256 recorded arrays over the repeated eight steps and
verifies the work and implicit budget through the crossing. These tests
use a single archived configuration. Seasonal transfer, coupled energy
and response checks, and global adjustment remain open.

The [seasonal transfer replay](../../benchmarks/results/optimization-continuation/global-adjustment-seasonal-transfer-v3-result.json)
starts from the saved year-30 endpoint with the native forcing clock
active. Independent monthly interpolation agrees with the applied heat,
salt and wind forcing through day 68. Raw and transported TKE remain
positive and the signed work and transport budgets close on all 69 steps.
The run stops with one negative EKE level. An [instrumented replay and
independent EKE balance](../../benchmarks/results/optimization-continuation/global-adjustment-seasonal-eke-balance-v2-decision.json)
finds that the negative appears in the implicit source solve. At that
level, the isoneutral mixing charge is `1.67e-5 m²/s²` against
`4.98e-6 m²/s²` of incoming EKE. The column has a positive integrated
source balance, and the subsequent diffusion and advection increments
are small. The result supports bounded seasonal transfer for the TKE
changes. The combined preparation remains inadmissible at the EKE gate.

The [independent isoneutral work account](../../benchmarks/results/optimization-continuation/global-adjustment-seasonal-iso-balance-v1-decision.json)
recovers the failed level's tracer fluxes and matches the charged EKE work.
Its finite EOS calculation differs from the native debit by 0.0033%.
The [vertical work partition](../../benchmarks/results/optimization-continuation/global-adjustment-seasonal-iso-funding-v1-decision.json)
identifies an implicit vertical debit that exceeds the explicit cross-term
credit. This case uses a fixed isoneutral coefficient of `1,000 m²/s`.
The existing EKE-linked option gives about `0.42 m²/s` at that level.

A [matched intervention](../../benchmarks/results/optimization-continuation/global-adjustment-seasonal-iso-linked-check-v1-decision.json)
switches to the existing linked coefficient on the failed step and keeps
the steep-slope fallback. The failed level ends at `7.52e-6 m²/s²`.
Independent tracer and EKE budgets pass, and the total finite isoneutral
enthalpy change shifts by 0.0017% on that step. All wet TKE and EKE levels
remain positive through four more steps. Admittance still requires
consistent initialization with the linked closure and broader seasonal
energy and response evidence.

With the linked closure active from setup, the [year-30 seasonal run](../../benchmarks/results/optimization-continuation/global-adjustment-linked-annual-v1-result.json)
keeps EKE positive and passes 175 steps. On step 176, the unbounded
surface share of numerical tracer-advection work makes two raw surface
TKE values negative. The surface correction adds `1.56e7 J` before
conservative transport. The [independent seasonal audit](../../benchmarks/results/optimization-continuation/global-adjustment-linked-annual-check-v1-decision.json)
recovers the sampled isoneutral flux and EKE budgets. At initialization
the native isoneutral work differs from the finite enthalpy change by
0.72%. The same-start fixed-diffusivity comparison at day 60 shifts
heat by `-0.013 ZJ`, ACC by `+0.064 Sv` and AMOC by `+0.040 Sv`.
The run stops before the annual endpoint.

The [surface allocation comparison](../../benchmarks/results/optimization-continuation/global-adjustment-surface-work-capacity-v1-decision.json)
reconstructs both failures. Extending the same saturating stock weight
to the surface clears them with the captured matrix and other sources
fixed, while preserving the full `103.8 GW` work charge. Incoming TKE
alone can fund 16.3 times this debit over the momentum step.

The [matched native surface allocation](../../benchmarks/results/optimization-continuation/global-adjustment-surface-work-match-check-v1-decision.json)
reproduces the recorded prefix through step 175 and keeps both affected
raw TKE values positive on step 176. It matches the predicted work and
requires zero surface correction. In this comparison the bound applies
to positive work, with the archived credit allocation retained.

With the same bound active from startup, the [seasonal run](../../benchmarks/results/optimization-continuation/global-adjustment-surface-work-native-annual-v2-result.json)
completes 360 steps with positive raw and transported TKE and EKE and
zero surface correction. The [annual audit](../../benchmarks/results/optimization-continuation/global-adjustment-surface-work-annual-check-v1-decision.json)
verifies the sampled tracer and EKE budgets and the packed endpoint.
Incoming TKE stock covers the largest relative work demand by a
factor of 13.1. The unchanged scaled annual residual is 22.10 against
a threshold of `1e-10`. The [tracer residual localization](../../benchmarks/results/optimization-continuation/global-adjustment-surface-work-residual-support-v1-decision.json)
finds a salinity change of `+2.21 g/kg` at a wet level 65 m deep
and a volume-weighted current salinity RMS change of `0.0165 g/kg`.
This verifies a physically admissible annual turbulence trajectory in
the revised case. The annual adjustment, coupled energy, and response
gates remain open.

The [second annual map](../../benchmarks/results/optimization-continuation/global-adjustment-second-seasonal-cycle-v2-result.json)
starts from the saved endpoint without TKE projection and completes
another 360 steps with positive TKE and EKE and zero surface correction.
The [same-phase audit](../../benchmarks/results/optimization-continuation/global-adjustment-second-seasonal-audit-v1-decision.json)
finds that the largest salinity change falls from `2.21` to `1.14 g/kg`,
while the full residual rises from `22.10` to `27.40`. At the original
salinity witness, advection adds `4.53 g/kg` and mixing removes
`3.43 g/kg`, leaving a `1.10 g/kg` increase. A different wet level
65 m deep sets the second residual through a `0.02740 m²/s²` EKE increase.
Global EKE inventory rises by 1.08% over that cycle.

The [daily EKE budget](../../benchmarks/results/optimization-continuation/global-adjustment-second-seasonal-eke-audit-v1-decision.json)
reproduces the second endpoint bitwise. At the EKE witness, local sources
after damping add `0.2163 m²/s²` and transport exports
`0.1889 m²/s²`. Horizontal friction is the largest annual source.
In the final quarter, skew conversion supplies nearly as much EKE as
horizontal friction. The local balance closes to roundoff. Verification
of those conversions against the corresponding mean-flow and tracer
energy changes and the annual adjustment gate remain open.

The [year-twenty annual-product audit](../../benchmarks/results/optimization-continuation/global-seasonal-prepared-product-audit-gpu/result.json)
fails three paired scales. A process-local deterministic-XLA configuration
resolves tested native replay, but
[monthly sampling in years 21–50](../../benchmarks/results/optimization-continuation/global-seasonal-monthly-deterministic-gpu/result.json)
still fails heat, ACC, and AMOC drift screens. Further adjustment may help.
The current evidence establishes neither stationarity nor its absence.
Select a bounded physical/numerical hypothesis before another adjustment run.
The [feasibility decision](global-response-feasibility-decision.md) defers
unchanged global root, annual-orbit, and chaotic-response runs at these budgets.
An [independent monthly reconstruction](../../benchmarks/results/optimization-continuation/global-sampling-reconstruction.json)
confirms all recorded annual means and split changes directly from 360 saved
monthly observations. Heat, ACC and AMOC retain their drift sign in every matched
calendar month. Neither detrending nor reference-map success supplies the
missing stationary-ocean gate.

### Closure and geometry formulation

The newer [matched stratified-rest reconstruction](../../benchmarks/results/optimization-continuation/passage-stratified-rest-verification.json)
identifies a passage implementation limitation. With the version 2 physical
cell averages, zero reservoir contrast and zero tracer mixing, the partial
coarse grid has initial hydrostatic acceleration `1.02391875e-7 m/s²` and
four-hour speed `0.00126421 m/s`. Both whole-cell refinements stay exactly at
rest. Independent long-double integration of the archived density reproduces
the nominal pressure and force, while the density belongs to one horizontally
uniform linear physical profile. Nominal-center pressure quadrature is therefore
inconsistent with this physical partial-cell initialization. The 336-step worker
retains the failed rest check and two pre-integration driver failures. This
does not explain all driven-flow spatial dependence or validate a remedy.
The [separate shared-face pressure candidate](../../benchmarks/results/optimization-continuation/passage-pressure-verification.json)
then passes stratified rest, all 93 native endpoint fields bitwise, all 83 finite
carry gradients, JVP/VJP (`0.002261318063 Sv/m`), every declared ordinary scale,
useful ±20 m predictions, uniform rest and timestep refinement. Independent
long-double quadrature reconstructs its pressure. Its coarse, 2× and 4× paired
exchanges are 0.174984, 0.336037 and 0.592606 Sv. The fine-pair error remains
43.30%, and coarse/fine error is 70.47%, both above 10%. The process-local
linear-EOS, energy-disabled candidate changes no production default or original
V2 result. It costs 492.8 guarded seconds at 1780 MiB. The established partial-cell
pressure/enthalpy work identity must remain intact before production adoption.
A [saved-resolution diagnosis](../../benchmarks/results/optimization-continuation/passage-resolution-diagnosis.json)
finds increasing flow across the two whole-cell grids as horizontal width shrinks.
The [common-timestep axis comparison](../../benchmarks/results/optimization-continuation/passage-resolution-axes-verification.json)
then reuses the exact 4×4 initial carry and evaluates the other three combinations.
Horizontal paired-exchange errors are 43.21–43.24%; vertical errors are 1.69–1.74%.
All domains, initial inventories, aperture areas and timesteps match. Horizontal
resolution dominates these tested pairs. This is an attribution of the numerical
resolution dependence, not a continuum-flow result or unique front mechanism.
The [separate smooth-front test](../../benchmarks/results/optimization-continuation/passage-smooth-front-verification.json)
resolves a fixed 40 km physical temperature transition with matched inventories,
opening, vertical grid and timestep. Initial force resolution improves from
3.95% to 0.95% between the two grids, and independent force/inventory/storage
checks pass. Paired transport changes from 0.120698 to 0.158226 Sv, retaining a
23.72% discrepancy against the 10% screen; eastward exchange differs by 6.50%.
Compared with the sharp-front 43.21% discrepancy, this supports front resolution
as a contributor while excluding 40 km smoothing as sufficient. Preserve both
physical initializations and failures. Analyze saved force and transport histories
before another admitted run; no optimization or continuum certification follows.

The [representability analysis](optimization-assessment.md#what-can-actually-be-achieved)
excludes the local closure target within the shared positive-diffusivity family.
All longer-response corrected closure programs complete with circulation transfer
failed. Preserve their fitted weights and references. Diagnose missing transport
and target-response influence before proposing a broader physical family.

[Local global geometry](../../benchmarks/results/optimization-continuation/geometry-local-completion-verified.json)
passes all 33 original checks. At the fitted trajectory grid point, the
[explicitly configured GPU audit](../../benchmarks/results/optimization-continuation/geometry-gpu-configured-gate-replay.json)
passes with two added scales, `4e-10` and `3e-10`. The default sweep and full-case
transpose gate remain failed. Infinitesimal agreement does not certify useful
finite grid updates.

The [basin geometry preflight](../../benchmarks/results/optimization-continuation/geometry-preflight-corrected/products.json)
shows that the original channel family cannot realize an opening. Its signed
whole-basin section transport also vanishes at exact equilibrium and over a
complete periodic cycle. New passage studies need a realizable geometry and an
appropriate exchange diagnostic. Basin fixtures and the
[fine one-step pullback](../../benchmarks/results/optimization-continuation/global-fine-checkpoint-pullback-audit-gpu/result.json)
remain component evidence, not completion of the global adjusted cells.

The [separate study specifications](geometry-study-specifications.md) now define
an implemented fixed-domain grid observation map and a two-reservoir passage.
The [static grid reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-native-verification.json)
verifies physical-depth, topology and nine history-inventory invariants over six
finite width coordinates, with independently integrated fixed-depth profiles.
Surface salinity-restoring conductance is held fixed rather than changing with
the top-cell width. The [one-day scientific-objective reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-reference-verification.json)
verifies a distinct frozen 180 × 80 × 30 reference, common domain/initial inventories,
the physical surface law, and the native coarse checkpoint transpose. Ordinary
differences pass at 0.003 and 0.001; the 0.01 failure remains recorded. At coordinate
0.25 the one-day score is about 14% lower than at the audited coordinate 0.05.
This is a finite comparison, not a fitted grid or a thirty-day result.

The [frozen refined reference](../../benchmarks/results/optimization-continuation/fixed-grid-reference-thirty-day-verification.json)
reaches day thirty with no candidate dependence or AD. All 58 new per-step CFL
screens pass; the maximum is 0.158. Independently reconstructed profiles at days
10, 20 and 30 agree within `8e-15`. The forward-only continuation costs 80.3
guarded seconds at 1616 MiB host RAM and 1.41 GiB active GPU buffers, with a
2.00 GiB allocator pool.

The [thirty-day coarse admission](../../benchmarks/results/optimization-continuation/fixed-grid-thirty-day-verification.json)
passes native JVP/VJP (`0.102340708998` versus `0.102340709001`), all 121
bitwise endpoint fields and finite gradients for all 108 floating carry fields.
Ordinary objective derivatives at 0.01, 0.003 and 0.001 are 0.08905, 0.09798
and 0.13017. All four regional T/S profile groups fail at every scale under the
unchanged criteria. The worker stops before finite design changes or fitting,
after 298.9 guarded seconds at 3203 MiB host RAM using GPU checkpoints.
An [ice-mask probe](../../benchmarks/results/optimization-continuation/fixed-grid-ice-gate-verification.json)
reproduces the failed 0.001 pair bitwise and finds identical masks throughout
all thirty steps. Mask switching is excluded for that pair; no conditional mask
ablation was executed. Its three ordinary responses cost 22.8 seconds at
1288 MiB. 
The [convective-activity reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-convection-activity-verification.json)
replays the original baseline and smallest failed pair bitwise. Prescribed
background mixing still includes `kappaH=1` where input `Nsqr<0`. The positive
and negative grid perturbations change 7 and 14 wet interface-steps respectively,
including a first-step negative-side switch. Every actual coefficient matches
the archived input predicate exactly. Unlike ice activity, this switch remains
a candidate mechanism. The [frozen-schedule diagnostic](../../benchmarks/results/optimization-continuation/fixed-grid-convection-ablation-verification.json)
preserves all 121 baseline fields bitwise and the profile tangent. It nevertheless
fails both scalar finite-difference gates at 0.003 and 0.001; only two of four
profile groups pass at 0.001 and none at 0.003. The fixed schedule alone is
therefore insufficient. The worker costs 98.8 guarded seconds at 1893 MiB.
Keep the ordinary-response limitation open and do not adopt the prescribed
schedule as physical convection or an accepted grid study.

The original finite-difference failures remain open under their declared scales.
A later [independent smaller-radius verification](../../benchmarks/results/optimization-continuation/fixed-grid-original-radius-verification-v2.json)
passes the unchanged scalar and profile tolerances at `1e-6` and `3e-7` for the
same model and horizon. This separately configured check does not replace the
original criteria. The [independently verified lower-bound trial](../../benchmarks/results/optimization-continuation/fixed-grid-original-endpoint-verification.json)
reduces the original baseline score by 5.62%; the upper bound worsens it by
11.19%. Fitted-point gates remain pending. No original matrix
classification or continuum claim follows from these results.

The [saved grid-input diagnosis](../../benchmarks/results/optimization-continuation/fixed-grid-saved-activity-diagnosis-v2.json)
finds no exactly-zero Nsqr among 785340 owned wet internal interface-steps. This
excludes exact input-convection ties in those samples, not neutral slope branches
computed from separate EOS/gradient quadrature. The
[saved quadrature diagnosis](../../benchmarks/results/optimization-continuation/fixed-grid-saved-quadrature-diagnosis.json)
reconstructs incoming native Ai/K33 within 4.29e-18/8.96e-17 and W geometry within
7.96e-13 m. Its eight inspected internal lanes have no exact vertical/joint neutral
gradient zeros at the initial/last-step inputs. Relevant observer branches retain
margins. Interior-path changes, other quadratures and shared derivative omissions
remain open. Daily original-scale profile/product localization is next.

The initial whole-manifest equality assertion stops before array analysis; the
corrected diagnosis verifies all 139 original hashes and records later-added
benchmark-helper manifest entries. A separate launcher missing PYTHONPATH also
stops before arrays and is preserved. Neither correction changes numerical
sources or the original/frozen-convection failures.

The [independent passage verification](../../benchmarks/results/optimization-continuation/passage-native-verification.json)
checks native connectivity and excavation volume, manufactured exchange, and
three ordinary four-hour depth responses. Paired exchanges at 100, 200 and 300 m
are 0.0558, 0.2322 and 0.5286 Sv. Endpoint tracer and free-surface storage balances
verify independently. The original stratified-rest failure is retained;
controlled mixing ablations and an independent column solve explain why that
initial profile is not stationary. Two zero-flux controls pass unchanged rest
tolerances. Rounding the tested fractional openings changes excavated volume,
so no equivalent relaxed/discrete design is certified. No AD, optimization,
annual passage response or additional original matrix completion follows.

The [version 2 passage reconstruction](../../benchmarks/results/optimization-continuation/passage-response-verification.json)
compares common physical cell averages on aligned coarse, 2× and 4× grids.
The 175 m sill has the same `7e10 m³` excavation and `7e6 m²` entrance area,
with partial coarse cells and exactly whole refined cells. All thirteen saved
initial-value problems retain their declared analytic initial inventories.
Native JVP/VJP for paired exchange agree at `0.00221084665569337 Sv/m`, all
93 endpoint fields replay bitwise and all 83 floating carry gradients are finite.
All five diagnostics pass ordinary differences at 1, 0.3 and 0.1 m with default
reverse compilation. Useful ±20 m paired-exchange predictions pass their
declared 20%-of-change gate. Uniform four-hour rest and every CFL, inventory
and storage screen pass.

Timestep halving changes paired exchange by 2.83%, passing its 5% gate.
Spatial refinement changes it from 0.18348 to 0.33579 to 0.59267 Sv; the finer
pair differs by 43.34% and coarse/fine by 69.04%, failing both 10% gates.
Defer optimization of this underresolved configuration. No unique cause of
the spatial dependence or converged physical transport is established.
The corrected GPU worker costs 345.1 seconds at 1748 MiB host RAM, 350 MiB
active GPU buffers and a 510 MiB allocator pool. The original first-step
storage-diagnostic failure costs 27.6 seconds and remains preserved; its startup
history correction changes no dynamics or tolerance. Fixed-basin depth changes
add the declared initial water inventory and do not simulate excavation from
one common ocean. This investigation completes no original matrix cell.

The separate [component-pooling decision](../../benchmarks/results/optimization-continuation/wet-component-policy-decision-v1.json) addresses one common-ocean
numerical prerequisite. On an 8x10x4 three-basin fixture, a 75 m opening joins two
basins while a third remains unchanged and disconnected. The documented domain
policy conserves global inventories but removes 1/321 of that third basin's
T-grid histories and 1/81 of its U-grid kinematic momentum histories. Independent
long-double sums, analytical pooling factors and union-find topology verify this
physical-sufficiency counterexample; original passage criteria are unchanged.

`with_wet_geometry(..., redistribution="components")` now restricts pooling to
each target connected basin and rejects new isolated water components without
prior water. Independent field/inventory equations verify every history and
exact untouched-basin fields. Both retained domain-default events reproduce
exactly. Structural checks preserve other integration/remapping paths, including
fixed-concentration bathymetry. Nine focused checks pass, including geometry
JVP/VJP and ordinary differences, W-energy/work inventories, rest, two-step
native/checkpoint products and disconnected-basin trajectory locality. Existing
Coverage of 39 existing cases combines 31 reported passes in frozen order
before a retained 180-second timeout and eight clean incremental/JUnit outcomes. This is combined
coverage, not a clean terminal status for the first batch.

The cycle used 303.53 guarded seconds and 2648.89 MiB peak, including the
timeout. Six direct geometry measurements were made; unit-test model/product
counts were not instrumented. Energy/work and credible passage trajectories remained unverified at that
checkpoint. No original case, physical-excavation or optimization adoption followed.

The [component-pooling review patch](../../benchmarks/results/optimization-continuation/wet-component-pooling-pr889-decision.json)
verifies this option on the published geometry PR base. The first candidate
missed the shared wet-face connectivity helper introduced downstream. Moving
the helper unchanged into the geometry patch resolves the nine component test
failures. The eight original domain tests passed on the first candidate. The
adjusted-response branch and both checkpoint follow-ups restack cleanly. The
patch covers reference-volume remapping.

The separate [native closed-water decision](../../benchmarks/results/optimization-continuation/wet-closed-water-decision-v1.json) finds that both prior opening policies
add 30 billion m³ of reference water without compensating surface storage.
Explicitly adding `"water"` to `conserve`, with component redistribution and
free-surface pressure enabled, now preserves reference-depth plus linear
free-surface water storage in each target basin and every pressure history.
For zero initial height the 75 m opening produces a uniform 1.829268 m surface
drop in the joined basin. Existing native reference-volume tracer/momentum
maps and defaults are unchanged. Nonpositive top-cell water is rejected.

Independent long-double saved equations over ten measured events verify all
four closed-water cases, complete legacy outputs and unchanged remote fields.
The largest water residual is 5.73e-6 m³. Five focused tests and one two-step
trajectory variant pass, including analytic/ordinary products, rest, checkpoint
recomputation and disconnected-basin locality. The cycle used 94.06 guarded
seconds and 2097.42 MiB peak. Ten direct geometry measurements; test model/product
call counts were not instrumented. This verifies native linear-free-surface
water accounting, retaining reference-volume tracer physics. The [saved energy decision](../../benchmarks/results/optimization-continuation/wet-event-energy-decision-v1.json) now finds a nonzero native KE/enthalpy/surface
diagnostic change of 1.7931e15 J in the first zero-height history. Its enthalpy
term rises 1.51745e15 J, surface term rises 2.75637e14 J, and KE falls 8.27864e5 J.
The distinct reference-density gravitational contribution falls 1.10255e16 J.
Independent EOS, interval, analytic surface and velocity-second-moment equations
verify these changes; remote and zero-event controls are exact. All three
histories and both pressure seeds are checked. The calculation costs 0.207 guarded
seconds with no geometry/model/product calls. These diagnostics are distinct;
no total variable-density or sediment/excavator work is inferred. An unforced,
zero-work energy-conserving physical excavation interpretation is rejected.
Physical event adoption is parked pending an independently specified storage,
work and dissipation model, rather than work assigned from an energy residual.
Next return to retained G3 momentum data. Original criteria, spatial-refinement
failures and all 35 cases remain unchanged.

The [saved transport decomposition](../../benchmarks/results/optimization-continuation/passage-smooth-transport-diagnosis.json)
finds matching whole-cell apertures and no paired-flux loss under conservative
y aggregation. The absolute-net-flux term contributes algebraically 34.03% of the
smooth paired-flux difference, while 84.49% of weighted velocity disagreement
lies in vertical shear. Removing each column mean still leaves 15.69% shear
transport mismatch. Aperture mismatch and depth-uniform storage alone cannot
explain the retained 23.72% refinement failure.

The [terminal force reconstruction](../../benchmarks/results/optimization-continuation/passage-terminal-force-partition-v2.json)
reproduces hydrostatic/advection histories and complete AB, mixing and surface
pressure increments to below 6e-19 m/s². Smooth-case hydrostatic differences
project 103.65% onto the shear-acceleration difference, with advection −3.54% and
small compensating mixing. The [same-field pressure decomposition](../../benchmarks/results/optimization-continuation/passage-density-operator-partition-v3.json)
uses conservative 2×2 density restriction and independent Gaussian quadrature.
Same-field pressure differences project 99.001% of smooth terminal hydrostatic
shear disagreement, versus 0.999% density-state differences. The sharp case has
substantial cancellation, 182.72%/−82.72%. These signed projections establish
neither continuum error nor trajectory causality. Section/dual-volume alignment
and analytic stencil consistency must be checked before a pressure change.
The initial schema-key failure and completed smooth result are preserved; the
corrected version reuses smooth evidence and computes only sharp.

The [pressure-footprint identity](../../benchmarks/results/optimization-continuation/passage-pressure-footprint-v1.json)
reproduces the preceding same-field term as the expected difference between a
fine face force and its1/4–1/2–1/4binomial footprint. Maximum saved identity error
is6.62e-24m/s². This excludes a pressure-operator inconsistency on that support,
without supplying continuum accuracy. Smooth shear-curvature RMS grows about37×
from initial to terminal. A frozen external-density momentum experiment is
specified separately to discriminate evolving density feedback from static-force
adjustment, with original10%screen and strict first-step native replay.

The [localized conditional grid run](../../benchmarks/results/optimization-continuation/fixed-grid-localized-convection-study-gpu/result.json)
preserves all121ordinary and121tangent-primal fields, original16-entry product,
and both frozen±0.001terminal profiles bitwise. All groups pass days1–14; Southern
T/S firstfailday15. [Saved forcing/neutral reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-localized-forcing-neutral-diagnosis.json)
excludes conditional ice-mask changes too and reproduces actualday15fluxes and
Ai/K33. Fourplus-side kr=1neighbor lanes change stable predicates onday15, with
no suchday14change. A crossing is not proof of discontinuity or wrongAD: for
nonzero horizontal gradient, steep-slope taper can join the two branches smoothly.
The exact point and tensor curvature require investigation before attribution.

The [exact neutral crossing slice](../../benchmarks/results/optimization-continuation/fixed-grid-neutral-crossing-slice.json)
places the day15predicate event outside both measured regions. Its plus-side
K33 is only2.645e-14m²/s, with zero baseline/minus K33 and native tensor tangent.
Steep taper suppresses the effect and joins smoothly toward zero. This supplies
no persuasive material explanation of the Southern discrepancy, without proving
a global amplification bound. The next saved-state test separates observation
nonlinearity from state-evolution error using the captured secant and tangent.
No predicate ablation follows from a count alone.

The [saved observer/state decomposition](../../benchmarks/results/optimization-continuation/fixed-grid-observer-secant-split.json)
passes original CPU/GPU observation/product criteria and an independent frozen-
branch complex oracle. Its scaled observation-nonlinearity norm is1.298e-6,
versus state-evolution norm0.012977. Tracer fields dominate the latter; geometry
contributions are small. One Southern cell accounts for99.33% of shallow
volume-weighted temperature squared secant error.

The [hotspot coefficient reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-hotspot-neutral-diagnosis-execution.json)
verifies incoming-slot tracer tangents, all local native tensor products and
explicit flux products. At that Southern interface, K33 derivative1.483447
contrasts with finite secant0.082398 at the original0.001control step. Local
finite-map curvature accounts for99.976% of this coefficient discrepancy, with
small upstream-input contribution. All local vertical lanes remain stable; a
horizontal-gradient zero lies inside the old perturbation interval. The measured
slope derivative and taper width predict a local scale near2e-6. An ORIGINAL-
model check at1e-6/3e-7 is prepared with unchanged numerical tolerances, reference
and physical parameters. This conditional scale prediction does not yet certify
the full30day derivative or clear original failed larger steps.

The [external-density passage verification](../../benchmarks/results/optimization-continuation/passage-prescribed-density-verification-v1.json)
passes2852saved-array/source checks, first-step parity and the explicitly signed
body-force work ledger. All386ordinary steps complete. Its unchanged10%spatial
screen still fails: E/W/paired errors35.30%/32.00%/32.00%. Evolving pressure-density
feedback is therefore unnecessary for this diagnostic's mismatch. Remaining
momentum, advection, free-surface and geometry effects are not uniquely separated.
Intermediate pressure/density invariance audits use recorded hashes, while full
initial/first/endpoint arrays verify directly. Original coupled23.72%failure and
all energetic/physical adoption limits remain.

The [saved prescribed-density projection](../../benchmarks/results/optimization-continuation/passage-prescribed-shear-decision-v1.json) reconstructs all 192 retained velocity
steps on each grid. At four hours, removing each y-column depth mean leaves
33.75% shear-transport disagreement, versus 32.00% for full paired exchange and
the unchanged 10% screen. Vertical shear accounts for 97.81% of face-area-weighted
squared velocity discrepancy after conservative y restriction. The absolute-net
term contributes −33.03% of the paired discrepancy, opposing its sign. Net
storage alone is therefore excluded; no unique force mechanism is established.
The saved calculation costs 0.828 guarded seconds with no new model calls.
The [momentum-advection intervention](../../benchmarks/results/optimization-continuation/passage-noadv-decision-v2.json) now connects this projection to a
controlled trajectory test. Independent fixed-density force reconstruction
attributes 101.4% of terminal shear-acceleration disagreement to advection,
with −1.22% from hydrostatic forcing and −0.19% from vertical mixing. Complete
native increments reconstruct within 7.60e-20 m/s². Zeroing only both momentum-
advection contributions reduces the separate E/W/paired spatial errors from
35.30%/32.00%/32.00% to 4.37%/7.20%/7.20%, all below the unchanged 10% screen.

Both original prescribed-density trajectories replay all velocity states and
full endpoints bit for bit on the updated host kernel. Full initialization and
15-field native first-step parity pass. Independent source/array reconstruction
passes 4214 checks, including all replay controls, 384 intervention transports,
pressure, inventories, storage and signed external work. The zero-step platform
preflight failure remains retained. The cycle costs 129.13 guarded seconds,
1174.35 MiB host peak and 187.97 MiB active GPU peak, including 770
ordinary steps (384 platform controls, 384 intervention and two startup controls).

Momentum advection is necessary for the large mismatch in this fixed-density
diagnostic. This does not identify a bug or justify advection-free ocean
physics; all original coupled/refinement failures remain.

The [full-window advection partition](../../benchmarks/results/optimization-continuation/passage-directional-advection-decision-v1.json) reconstructs all 192 saved shear-momentum
increments per grid using occupied continuity, directional finite-volume fluxes
and independent dense column friction solves. Maximum per-step acceleration
residual is 2.32e-19 m/s² and cumulative velocity residual is 3.11e-16 m/s.
Zonal and vertical advection project 56.7% and 47.1% onto the accumulated shear
discrepancy; hydrostatic forcing and mixing oppose weakly, and meridional
advection is negligible.

Conservative staggered-face mapping matches geometry exactly and commutes with
continuity within 5.09e-21 m/s. A same-field/state decomposition attributes
97.14% of the advection-discrepancy projection to different grid processing of
the same mapped fine velocity, versus 2.86% to the mapped state difference.
Matching normal dual-volume footprints with exact 1/4–1/2–1/4 overlap accounts
for 80.21% of that same-field projection, leaving 19.79% on the common footprint.
These signed projections can cancel and depend on the reference direction;
they are not variance shares or proof of a bug. The calculation costs 12.23 guarded
seconds at 302.66 MiB, including a retained boolean-mask conversion failure;
no new ocean, AD or GPU calls.

The [saved transport attribution](../../benchmarks/results/optimization-continuation/passage-transport-attribution-v1-verification.json)
reconstructs the three endpoint transport gaps independently at the matched
passage face. Substituting the same-field advection shear difference into the
coarse endpoint reduces eastward, westward, and paired errors to 9.84%, 6.33%,
and 6.33%. Including the observed depth-mean difference reduces them further
to 1.72%, 2.59%, and 2.59%. The diagnostic uses both fixed-density trajectories.
The original coupled spatial gate still fails.

The [time-resolved transport comparison](../../benchmarks/results/optimization-continuation/passage-transport-history-v1-verification.json)
reconstructs all 192 archived times on both grids. Same-field advection shear
alone meets the 10% comparison scale for all three transports at 32 of 164
evaluable times. With the measured depth-mean difference it meets the scale at
162 times. The two misses occur as westward flow first appears, with absolute
errors below `1.2e-4 Sv`. Twenty-eight earlier times have zero fine westward
and paired transport and undefined relative errors for those quantities.

A [storage-conditioned comparison](../../benchmarks/results/optimization-continuation/passage-transport-storage-v1-verification.json)
distributes the measured reservoir storage difference uniformly across the wet
passage area. With the full same-field shear, it meets the scale at 161 of 164
evaluable times, across every one-hour integral, and at the endpoint. Using only
the normal-footprint shear with the storage shift leaves 10.80% endpoint errors
in westward and paired transport. Both substitutions depend on observations from
each grid and preserve the original coupled spatial decision.

The [flux-identity and spatial-order decision](../../benchmarks/results/optimization-continuation/passage-flux-identity-order-decision-v1.json) independently derives squared/bilinear
flux identities for this remainder. Zonal variance/curvature and vertical
covariance/interpolation terms reproduce all 192 AB inputs, with acceleration
residual below 5.80e-24 m/s². No unexplained algebraic defect remains on the
inspected common wet slab; general consistency and continuum accuracy do not
follow.

On the same saved velocity field, a separately specified 2.5/5/10 km stencil
test reproduces the existing 5 km geometry exactly and all 192 operators within
4.14e-25 m/s². Both conservative maps commute with continuity. The 10-to-5 km
versus 5-to-2.5 km norm ratio is 0.46988, corresponding to order −1.08965, despite
pattern cosine 0.99821. It fails the separate leading-quadratic forecast screen,
so a quarter-error prediction for another finer ocean run is unsupported.
This does not prove continuum nonconvergence. A new independently supported
error or physical-resolution hypothesis is required before another passage
integration. The original 10% response gates remain unchanged. The cycle uses
6.87 guarded seconds, 194.17 MiB peak and no ocean/AD/GPU calls, including
a retained boolean-comparison reporting failure. Conditional mixed-zero energy-
funding sensitivities are the next actionable ledger question.

The [coarse-only reconstruction](../../benchmarks/results/optimization-continuation/passage-coarse-prolongation-v1-decision.json)
preserves the coincident face transports and occupied continuity on the same
whole-cell passage. Its linear-normal lift recovers 3.8% of the archived endpoint
shear correction's norm. Even with the measured storage constraint, the three
endpoint transport errors are 25.66%, 38.62%, and 38.62%. Starting from the exact
coarse restriction of the fine run changes the prediction by only 3.5% of the
archived shear norm. The [verified reflected-velocity comparison](../../benchmarks/results/optimization-continuation/passage-coarse-predictor-limits-v1-verification.json)
uses indistinguishable coarse face histories and bounds the error of any common
prediction on at least one of the two diagnostic inputs by 93.35% of the archived
endpoint shear norm. The reflected field satisfies occupied continuity. Its
pressure, energy, and dynamical evolution are outside this comparison. Park the
tested reconstruction. The original coupled spatial gate remains failed.

The [saved timing bound](../../benchmarks/results/optimization-continuation/passage-transport-timing-saved-v1-decision.json)
allows each fine fixed-density observation to match any coarse time within
the four-hour archive. With linear interpolation of individual cell fluxes,
only 60 of 164 fine snapshots with three positive transport magnitudes can
match all three within 10%. At the fine endpoint the best possible error is
12.33%, compared with 35.30% at equal times. Timing alone is insufficient on
these saved trajectories. This diagnostic leaves the original coupled spatial
gate in force.

A [saved stencil transfer test](../../benchmarks/results/optimization-continuation/passage-stencil-holdout-saved-v1-decision.json)
fits a scale factor on the first two hours. With the fine velocity and measured
storage, it meets the 10% scale at all 96 held-out times. With the coarse
velocity it passes both hourly integrals and 75 snapshots, while the endpoint
error reaches 16.22%. A [coefficient bound](../../benchmarks/results/optimization-continuation/passage-stencil-coefficient-saved-v1-decision.json)
finds that multipliers from 2.545 to 2.826 meet all held-out snapshots
retrospectively. The trained value is 2.036, and the defined training snapshots
have no common multiplier. The held-out interval gives no independent fit.

The [anisotropic stencil comparison](../../benchmarks/results/optimization-continuation/passage-anisotropic-stencil-saved-v1-decision.json)
isolates the effect of 2.5 km spacing along the passage with 5 km spacing across
it. This substitution recovers the full saved shear correction within
`1.86e-5` relative L2 error and meets the transport scale at all 96 held-out
times, both hourly integrals, and the endpoint. The largest endpoint error is
2.59%. Refining across the passage alone leaves 41.06% endpoint error.
Both use the same archived fine velocities and measured storage. An
[independent initialization oracle](../../benchmarks/results/optimization-continuation/passage-anisotropic-initial-saved-v1-decision.json)
preserves the physical geometry, analytic front, tracer inventories and
initial pressure forcing for a separate along-passage refinement. The
[native CPU preflight](../../benchmarks/results/optimization-continuation/passage-anisotropic-native-v1-cpu-decision.json)
matches that oracle and finds bitwise agreement in the first coupled and
prescribed-density momentum and pressure fields. The
[independently verified four-hour fixed-density comparison](../../benchmarks/results/optimization-continuation/passage-anisotropic-native-cpu-v2-decision.json)
uses native velocity and storage on 2.5 × 5 km and 2.5 × 2.5 km grids.
The three west-entrance transport errors are 0.640%, 0.679% and 0.679% at
the endpoint. All 96 samples and both hourly integrals in the last two hours
meet the 10% scale. The CPU square trajectory reproduces the saved CUDA
square trajectory within `2.24e-14 Sv` across all 192 samples. The
[separate coupled smooth-front comparison](../../benchmarks/results/optimization-continuation/passage-anisotropic-coupled-cpu-v1-decision.json)
carries native tracer density into the pressure forcing. The 2.5 × 5 km grid
agrees with the matched square grid to within 0.496% for all nine directional
and paired endpoint comparisons at the two entrances and mid-ridge. The
CPU square west-entrance history agrees with the archived coupled CUDA
history within `2.08e-14 Sv`. Independently reconstructed aperture areas,
transport and reservoir storage verify at each section. This evidence
covers the 175 m opening at four hours. The
[matched finite-aperture comparison](../../benchmarks/results/optimization-continuation/passage-anisotropic-finite-cpu-v1-decision.json)
also checks 155 m and 195 m against each grid's own 175 m baseline. All 18
directional and paired changes agree in sign and within 3.22% of the
square-grid change. The largest of the 18 endpoint errors is 0.478%.
The independent reconstruction uses the actual occupied fraction at each
of the three sections and verifies reservoir storage. The original coupled
square-grid spatial gate remains failed. The
[155 m aperture tangent comparison](../../benchmarks/results/optimization-continuation/passage-anisotropic-tangent-cpu-v1-decision.json)
replays the native endpoint within `6.85e-15 Sv` and passes all 15 quantities
at 0.3 m and 0.1 m, but only three at the original 1 m radius. Eight bottom
face velocities at the west entrance reverse sign in the 154 m run. An
independent signed-flux decomposition attributes `7.09e-4 Sv/m` of both
directional differences to that reversal. The net and storage failures
at 1 m and the directional errors at the east entrance persist without
the sign change. The 155 m tangent therefore misses the full derivative
gate. A [locally split whole-cell realization](../../benchmarks/results/optimization-continuation/passage-whole-cell-cpu-v1-decision.json)
matched the physical aperture, inventories and initial forcing at 155 m,
and its endpoint errors were within 8.25%. An
[independent native metric audit](../../benchmarks/results/optimization-continuation/passage-whole-cell-step2-v1-decision.json)
found −5 m spacings and out-of-cell tracer centers above the split, so the
trajectory is inadmissible as a G5 reference. Its
[finite-change comparison](../../benchmarks/results/optimization-continuation/passage-whole-cell-change-v1-decision.json)
is retained as diagnostic evidence. The
[uniform 5 m whole-cell reference](../../benchmarks/results/optimization-continuation/passage-uniform-whole-cell-cpu-v1-decision.json)
verifies monotone native metrics, in-cell tracer centers and independently
matched physical geometry, inventories and initial pressure forcing.
All nine directional and paired transports agree with the partial-cell
trajectory within 1.49% at four hours. A
[common 5 m baseline and upper-depth test](../../benchmarks/results/optimization-continuation/passage-uniform-depth-changes-cpu-v1-decision.json)
passes all 27 endpoint comparisons, with a maximum error of 7.54%.
Deepening from 175 to 195 m agrees within 8.47% for the nine finite changes.
Shoaling from 175 to 155 m fails at both entrances, with 35.66% maximum
error. A [conservative vertical projection](../../benchmarks/results/optimization-continuation/passage-uniform-depth-projection-v1-decision.json)
shows that the shoaling discrepancy persists on common observation cells.
The 175 m and 195 m east-entrance biases largely cancel in the deepening
difference. The independent scope covers the sampled deepening response.
The broader finite depth, derivative and fitting gates remain open.

The [195 m native tangent](../../benchmarks/results/optimization-continuation/passage-anisotropic-tangent-195-cpu-v1-decision.json)
agrees outside the east entrance at every required radius. At the east
entrance the westward derivative fails at 0.1 m and eastward and paired
derivatives fail at all three radii. The paired selector and wet
velocity signs match in all six endpoints. An
[activity replay](../../benchmarks/results/optimization-continuation/passage-195-convection-audit-v1-decision.json)
identifies 18 wet-interface convection changes across the 0.1 m pair.
A [conditional replay with the baseline schedule](../../benchmarks/results/optimization-continuation/passage-195-convection-control-v1-decision.json)
retains the baseline bitwise, removes 99.96% of the east-entrance error
norm, and meets all 15 criteria at the tested radius. The control is an
attribution experiment. The original three-radius derivative gate
still fails at 195 m, as does the 155 m gate.

At four hours, the smooth-front paired-exchange difference between the 5 km
and 2.5 km grids is 23.72% at the west entrance, 8.99% at mid-ridge, and
27.08% at the east entrance. All three midpoint fluxes meet the 10%
comparison. Removing the two outer 5 km strips leaves the entrance failures.
The sharp-front control fails at all three cuts. Geometry and the net-flux
storage relation verify at every section. The first report attempt retained
an undefined relative error where an interior directional reference flux
was zero. The corrected report retains the zero and compares absolute flux
there. [Aligned sections](../../benchmarks/results/optimization-continuation/passage-aligned-section-v2.json)

The fine sharp-front case has 0.582 Sv paired exchange at the west entrance
and 0.000015 Sv at mid-ridge. Averaging across the aperture within each layer
retains over 99.99% of the entrance-to-midpoint contrast on both grids. The
two half-ridge continuity budgets close using the saved vertical velocities.
On the fine grid, internal upward flux reaches 0.585 Sv in the west half and
downward flux reaches 0.593 Sv in the east half, while surface storage is
below 0.0002 Sv in each half. This supports interpreting much of the sharp
entrance signal as flow turning within the ridge at the saved endpoint. The
instantaneous budget does not track water parcels. The original entrance
criterion remains failed. Both analyses together use 1.00 guarded second
and zero ocean or AD calls, including the retained first attempt.
[Layer continuity](../../benchmarks/results/optimization-continuation/passage-ridge-volume-v1.json)

On the separate prescribed-density trajectories, mid-ridge again meets the
10% comparison at four hours. It passes just 23 of the 48 final-hour steps,
while the west entrance passes none. With momentum advection disabled, all
three cuts pass at four hours and only the final 14 consecutive steps pass at
each cut. The favorable endpoints therefore give a limited timing result.
The reconstruction checks every saved west-entrance flux, both grid areas,
and the forcing arrays. The initial report failed on distinct archive hashes;
the corresponding arrays verify exactly. Both attempts use 2.21 guarded
seconds and no model calls. Keep G3 deferred at the original entrance gate and
seek a quantitative refinement hypothesis before further integration.
[Aligned histories](../../benchmarks/results/optimization-continuation/passage-section-history-v2.json)

For the same smooth prescribed-density histories, both entrances carry less
paired exchange than mid-ridge at every final-hour step, on both grids and
with or without momentum advection. The smallest deficit is 0.00167 Sv.
The sharp-front endpoint's pattern of stronger entrance exchange and opposing
vertical transport inside the ridge does not transfer to these paths. Local
horizontal divergence and independent slab budgets agree within `2.04e-20 Sv`.
All four saved endpoint vertical profiles and surface storage checks pass.
The calculation takes 0.80 guarded seconds and uses no model calls.
[Time-resolved layer budgets](../../benchmarks/results/optimization-continuation/passage-layer-history-v1.json)

## Maintaining this baseline

The [publication audit](../../benchmarks/results/optimization-continuation/plan-baseline-publication.json)
closes the selected bounded plan commitments with the recorded decisions above.
A fresh current-source sweep passes 64 support, 24 checkpoint and five native/CLI
tests. Its full-state GPU reverse reproduces the accepted dense-column samples
bitwise. The first sweep's obsolete API-absence expectation remains preserved;
the corrected fixture tests both available and missing interfaces. These checks
extend reproducibility evidence without completing another matrix cell.

Use the plan's experiment admission, numerical error budgets, and stopping rules.
Preserve original failed criteria and resource-stopped attempts. Refresh only
evidence affected by a relevant source, configuration, or reference change,
checking compatibility before reuse. Keep independent validation independent.
Update paper selections and their evidence hashes when their claims change.

M5 synthesis proceeds with this baseline. New studies need their applicable
physical, numerical, and inference gates. Unrelated incomplete cells do not
automatically block them. Unsupported capabilities remain explicitly open when
an investigation is deferred.

The [October 28–29 reconciliation](../../benchmarks/results/optimization-continuation/goal-campaign-oct28-29-reconciliation.json)
verifies 171 prior paper references and the 44-commitment ledger, preserving every
original classification. It archives 766.01 additional guarded worker seconds,
including failures. Later queued studies retain their own evidence and cost.
This is a scoped support audit; the whole goal remains active and incomplete.


### Extended annual ordinary-reference preflight

A separately configured process-local extended-precision NumPy reference passed
a five-call native-step preflight and [independent saved verification](../../benchmarks/results/optimization-continuation/annual-extended-native-preflight-saved-v1.json).
The audit covers all saved carry fields, original native-output tolerances,
physical projections and sampled linear systems. The original GPU pressure
operator is preserved. On this platform `longdouble` has 63 mantissa bits; it
is not IEEE binary128. This establishes a short reference feasibility result,
not a full-year finite-response or derivative admission. The original wind
groups and annual fitting gates remain open.


The [October 29–31 reconciliation](../../benchmarks/results/optimization-continuation/goal-campaign-oct29-31-reconciliation-v2.json)
verifies prior indexed references and adds 15 scoped reports, retaining all 35
case records and 44 ledger commitments. It accounts for 385.02 seconds across
27 unique guarded processes, including failed attempts. This is an incremental
record of worker time, not a total project cost or GPU-hour estimate.


A [saved finite-energy boundary reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-boundary-saved-v1.json)
predicts an hourly discrete-map funded/limited transition at shear amplitude
1.46613, with a unique active vertical interface per column and four identical
columns tied globally. The refined unsheared timesteps already fund the nominal
flux. This admits a separately specified discrete boundary test, not a physical
transition claim: the original hourly allocation remains temporally inaccurate.


The separately configured [candidate-point derivative diagnostic](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-derivative-diagnostic-v2-gpu/result.json)
reports agreeing native JVP/VJP and complete 121-field replay at the verified
lower-bound candidate. Scalar and all four profile groups fail at each original
finite-difference scale. [Independent saved verification](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-saved-verification.json)
confirms those failures; candidate-specific conditioning diagnosis remains. The finite score improvement is retained; the
original stop-before-fit rule remains in force.


The [independently verified hourly boundary campaign](../../benchmarks/results/optimization-continuation/native-finite-energy-boundary-verification-v1.json)
passes physical checks at four predicted strict-side amplitudes, 24 finite-
difference groups and two complete transposes. An independent implicit-root
calculation supports those local products. The inherited limited-branch factor
includes a `1e-10` safety margin, so exact continuity or a unique derivative at
the boundary is not established. This remains a discrete-map result, with the
original temporal and physical-scope limitations.


The independently verified [120-step extended baseline](../../benchmarks/results/optimization-continuation/annual-extended-baseline-prefix-saved-v1.json)
passes all daily original observation tolerances, including the day-120 boundary,
and preserves five full checkpoints. The audit reconstructs selected raw linear
systems and checkpoint inventories; daily budget and full solver records are
verified as source-audited monitors because raw daily states were not retained.
This baseline prefix does not verify annual perturbed responses or admit fitting.


The [saved candidate conditioning diagnosis](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-conditioning-diagnosis.json)
reconstructs selected neutral coefficients and local products across the saved
trajectory and records linearized convection and ice margins. It does not
causally isolate the global profile discrepancy or establish a global
differentiability radius. That diagnosis alone admitted no additional scales.

The separately specified [candidate local-radius test](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-radius-v1-specification.json)
uses `3e-7` and `1e-7`, below one tenth of its smallest sampled neutral-taper
scale. [Independent reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-radius-v1-verification-v2.json)
passes the unchanged scalar and all four profile tolerances at day 30, with
maximum scalar relative error `0.0661%` against the `0.2%` tolerance. All daily
profile checks pass and convection signs/ice masks match the saved baseline.
The smaller scale retains auxiliary scalar misses on days 6–8, so uniform
scalar accuracy throughout the trajectory is not established.
The [finite-change comparison and decision](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-radius-v1-decision.json)
retains a wrong-direction prediction for the feasible `+0.01` change: predicted
score increase `0.000470`, achieved decrease `0.000253`. This verifies a small
local derivative radius while useful-step prediction remains failed. Grid
optimization is parked until a quantitatively justified method can predict
useful feasible changes under the original criteria. The original failures,
5.62% finite target improvement and stop-before-fit rule remain unchanged.
The batch used 120 ordinary steps, 107.12 guarded seconds and 1466.65 MiB peak
host memory. Independent V2 verification used 11.45 guarded seconds and
157.39 MiB; the preserved V1 verifier took another 8.84 seconds.

An [independently checked finite-prediction comparison](../../benchmarks/results/optimization-continuation/fixed-grid-finite-prediction-v1-verification.json)
uses archived smaller positive steps to predict `+0.003` and `+0.01`. At the
lower bound, the quadratic predicts a `0.001567` score decrease at `+0.01`,
about 6.2 times the observed decrease. At the original audit point it
predicts decreases for both steps, and the score increases. For each of the
four profile groups at both points and steps, even the best rescaling of its
local tangent exceeds a relaxed comparison allowance. The saved responses
therefore exclude a scalar rescaling of the local tangent as a correction to
these finite-profile predictions. The stop-before-fit gate still applies.


The separately budgeted [day-120 to day-240 baseline continuation](../../benchmarks/results/optimization-continuation/annual-extended-baseline-continuation-saved-v1.json)
passed 4,072 saved-data checks, including exact restart, all original daily
observation tolerances, four full checkpoints and selected raw solver systems.
It cost 215.90 guarded seconds at 349.84 MiB. Daily budget evidence remains
recorded monitors; no annual perturbed response or fit is admitted.


The [final day-240 to day-360 extended baseline segment](../../benchmarks/results/optimization-continuation/annual-extended-baseline-continuation-saved-v2.json)
passed 4,075 saved-data checks, including exact restart, original daily and
day-360 observation tolerances, full checkpoints and selected raw solver systems.
A [separate saved comparison](../../benchmarks/results/optimization-continuation/annual-extended-wind-lineage-v1.json)
finds no differences in convection signs on the archived owned wet interfaces
across 360 days against the native wind-tangent baseline. It does not establish
ice, neutral or perturbed branch identity or an annual derivative gate.


The [subsequent evidence reconciliation](../../benchmarks/results/optimization-continuation/goal-campaign-oct31-continuation-reconciliation-v1.json)
adds the candidate, boundary and extended-baseline reports while preserving all
35 case records and 44 ledger commitments. Its 734.80 additional guarded seconds
cover 13 unique workers and do not represent aggregate project time.


A separately budgeted [original-wind first-step preflight](../../benchmarks/results/optimization-continuation/annual-extended-wind-firststep-saved-v1.json)
independently verifies the saved control fields, cyclic halos, native stress
increments, physical projections and tracer budgets for baseline and original
`±3e-6`/`±1e-6` amplitudes. Solver residuals are recorded runtime monitors in
this audit. This does not establish full-year perturbations, tangent agreement
or fitting admission. The unrun V1 guard-path error remains recorded in the V2
specification.


The independently verified [`±3e-6` wind pair at day 120](../../benchmarks/results/optimization-continuation/annual-extended-wind-day120-pair-saved-v1.json)
passes the unchanged tolerances for all four profile groups using the extended
ordinary reference and native tangent. Each path independently passes the
archived day-120 primal criterion and its saved convection/ice comparison. This
one-scale, one-time result does not pass the twelve-group annual, adjacent-scale
or Taylor gates, and the original binary64 failures remain.


At day 120, the independently verified [original ±1e-6 pair](../../benchmarks/results/optimization-continuation/annual-extended-wind-day120-pair-1e6-saved-v1.json)
also passes all four profile-group tolerances against the native wind tangent.
Together with the ±3e-6 result this covers two adjacent original scales at one
observation time only. The remaining eight groups, annual Taylor test, full
response and fitting gates remain open.


The independently verified [±3e-6 comparison through day 240](../../benchmarks/results/optimization-continuation/annual-extended-wind-day240-pair-saved-v1.json)
passes the unchanged criterion for all eight available profile groups, retaining
the original temporal covariance. The second scale at day 240, all day-360
groups, annual Taylor gate and fitting remain open.


The independently verified [±1e-6 comparison through day 240](../../benchmarks/results/optimization-continuation/annual-extended-wind-day240-pair-1e6-saved-v1.json)
also passes the unchanged criterion for all eight available profile groups.
The last four day-360 groups and annual Taylor gate remain open; original
binary64 failures and the reference arithmetic distinction remain.


The [wind evidence reconciliation](../../benchmarks/results/optimization-continuation/goal-campaign-oct31-wind240-reconciliation-v2.json)
indexes 13 verified reports through day 240 and records 1,693.53 additional
guarded seconds across 26 unique workers. It preserves all 35 case records and
44 ledger commitments; these incremental worker times are not total project time.


At the original ±3e-6 scale, the independently verified [full-year extended
comparison](../../benchmarks/results/optimization-continuation/annual-extended-wind-day360-pair-saved-v1.json)
passes all twelve profile groups with the original temporal covariance. The
adjacent ±1e-6 full-year scale and annual Taylor rule remain open. This separate
wider ordinary reference does not erase native binary64 failures or establish
production support, full-objective reverse or fitting admission.


A separately specified [saved coupled-rate screen](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-rate-verification-v1.json)
reconstructs a positive unsheared linear-EOS root and energy budgets. Its
frozen-rate one-hour work and heat differ from the finest saved trajectory by
0.501% of the initial bank, within the predeclared 1% screen. Four converged
starting points do not prove global uniqueness, and the finest trajectory is not
an exact solution. Native implementation, derivatives, broader physics and the
original hourly failure remain separate.


The [independently verified full-year wind reconstruction](../../benchmarks/results/optimization-continuation/annual-extended-wind-full-response-saved-v1.json)
passes all twelve profile groups at both original scales using the extended
ordinary reference and native increment tangent. Its original Taylor decision
still fails: remainders `6.25e-10` and `6.94e-11` straddle the `1e-10`
order-resolution floor and absolute threshold, so the declared rule supplies
no accepted order. Stored convection and ice activity match on compared owned
wet support across all four perturbations, both against native paths and the
extended baseline. Neutral branch identity remains open. This does not repair
the original binary64 failure or admit inference, and all original criteria and
failed checks remain unchanged.


A [saved checkpoint ice-margin diagnosis](../../benchmarks/results/optimization-continuation/annual-extended-wind-ice-margins-v2.json)
finds no linearized ±6e-6 temperature or heat crossing at the twelve sampled
checkpoints; this does not bound intervening days or neutral branches. It also
reconstructs the six previously recorded native ice cell-step differences at
±1e-5. Its first saved-data attempt completed processing but failed JSON
serialization; the corrected version and original failure are retained. No
wider-scale ocean run or change to the original Taylor decision follows
automatically.


The process-local [native coupled-rate primal](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-primal-saved-v1.json)
passes one unsheared stable linear-EOS step with independent dense tracer, root,
bank, energy and inventory reconstruction. Its initial tracing attempt failed
before a step and is preserved. JAX products, temporal refinement, global root
uniqueness and broader physics remain open; no production support follows.


The separate [native coupled-rate derivative test](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-derivatives-saved-v1.json)
passes two JVPs, a complete VJP and both declared finite-difference scales, with
nine physical endpoints independently reconstructed. An initial JVP failed
because `jacfwd` batched the native tdma primitive; a sequential-map Jacobian
corrected that failure while preserving bitwise primal replay. The earlier
admission and tracing failures remain archived. This covers only the unsheared
stable linear-EOS tile; temporal convergence, boundary and broader-physics
checks and production adoption remain open.


The independently reconstructed [revised wind branch failure](../../benchmarks/results/optimization-continuation/annual-extended-wind6-branch-failure-saved-v1.json)
records one ice switch at cell `[14, 6]` on input day 172 for the separately
specified `-6e-6` path. The revised case fails its branch gate.

The [revised-scale crossing reconstruction](../../benchmarks/results/optimization-continuation/annual-ice-crossing-decision-v1.json)
now recovers the missing baseline state with only 21 native calls from its verified
day-150 checkpoint. Daily extended observations replay bitwise; archived branch
predicates match through input day 172. Independent reconstruction checks all
21 T/S inventories, complete surface forcing, owned ice/eligibility and regional
T/S profiles. Convection and remaining transport observations retain their
frozen-source runtime/archived-array monitor scope.

At the crossing, baseline temperature is 2.617e-7 K below the original freezing
threshold and the negative path is 5.400e-9 K above it. Both unmasked fluxes cool.
The mask suppresses only baseline cooling, creating an isolated surface-source
difference of 0.05095 K/day, about 190741 times the 2.671e-7 K temperature separation.
This source impulse is not a full coupled forecast. During the latest completed
day, both paths warm by about 0.011008 K through advection, neutral/skew and vertical/
surface terms. The negative path was already warmer; its final warming increment
is 7.89e-9 K smaller. Independent staged balances close below 1e-18 K. The local
scalar switch is established, without uniquely attributing the earlier temperature
offset, establishing neutral-branch identity or explaining the original smaller-
scale Taylor floor. Both original and revised failures remain.

A separately specified frozen sensible-heat cap limits cooling to heat above the
same freezing threshold over one timestep and scales raw salinity restoring by
the same fraction. Twelve scalar cases agree with an independent 80-digit energy-
withdrawal calculation; stock/sign limits and local temperature continuity pass.
On the saved pair the isolated impulse falls to 5.400e-9 K, a 9.43-million-fold
reduction. This changes five/six owned cells and reduces outgoing ocean heat by
23.61/34.80 TW relative to the original masks. It changes source physics and does
not represent a latent-heat/sea-ice reservoir. Capacity kinks remain; the later
joint-source test below identifies a finite cold/zero-heat salt discontinuity.
No model, annual response, derivative or inference admission follows.

The [coupled heat-cap/source-limit decision](../../benchmarks/results/optimization-continuation/annual-ice-heat-cap-coupled-decision-v1.json)
now verifies the separate process-local coupled step from each saved pre-day172
state. Only the three original ice-source assignments are replaced, with an
independent AST round-trip check; core source remains unchanged. Both 172-field
outputs retain the frozen numerical reference, clocks and status. Independent
global heat/salt inventories, isolated sensible-heat limits, local staged
thermal budgets, complete weighted observations and all 40 saved linear samples
pass. These include both full pressure systems, both island systems and 36
selected TDMA profiles. Full unsaved TDMA residual/pivot limits were asserted
at runtime, but shared monitor lists were cleared afterward; numerical per-system
values are not retained. This coverage limit requires no unchanged pilot rerun.

The incoming local temperature separation of 2.671e-7 K becomes 2.534e-7 K after
one day. Amplification 0.949 passes the separately declared mechanism bound of
10. The source-only temperature improvement survives this coupled update. No
annual response or original acceptance gate is certified by this local result.

A separate frozen joint-source check evaluates the actual cold incoming temperature
with nonzero restoring salt flux as raw heat approaches zero. Any negative heat
suppresses salt, whereas zero/positive heat gives the full restoring flux. The
salt jump is 3.698e-6 salinity-flux units and does not shrink with the heat probe.
This is a finite discontinuity, correcting the earlier shorthand of a zero-heat
kink. It does not establish that the selected annual wind trajectory reaches
that corner. Temperature continuity at fixed negative heat remains valid.

A separately specified [prescribed-salt local pilot](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-products-decision-v1.json)
retains the sensible-heat cap and treats climatological salinity restoring as an
imposed boundary source independent of cooling. The two shrinking heat probes
now have zero salt jump. An independent 80-digit scalar oracle and full frozen
source applications verify the cooling-stock bound. The saved pair changes
29–30 salt cells, with additional input equivalent to -2.27/-2.49e-7 g/kg global
mean salinity per day. The prior heat-input changes of 23.61/34.80 TW remain.
This formulation has a jointly continuous source in this scope, with derivative
kinks, and does not represent a latent-heat or freshwater reservoir.

Actual GPU forward products cover the existing isopycnal, vertical-mixing and
wind controls through one and two days at original 3e-6/1e-6 radii. An independent
63-mantissa-bit NumPy reference uses the exact original GPU pressure operator and
losslessly promoted actual GPU inputs. All 60 derivative groups pass the original
1e-8 + 0.002 norm bound using the original covariance. All six profile Taylor
checks fall below the original 1e-10 floor. The one-step reverse check passes,
with full 172-field bitwise replay. Inventories, source, local temperature,
64-feature observations and 520 selected linear systems verify for all 26
reference steps. Native binary64 finite differences pass 56/60 groups; their
failures remain recorded separately.

The [two-step reverse decision](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-reverse-decision-v1.json)
closes the remaining local reverse gate. Saved input/cotangent signatures and
6.26 MB lowered graphs match exactly. A process-local harness compiles each
existing forward/reverse/terminal graph once and reuses it during replay and
memory profiling. The original checkpoint schedule and reverse compiler option
remain. Independent verification finds all 172 endpoint fields bitwise equal,
all 153 initial floating cotangents finite, and three control gradients within
2.14e-15 of their forward contractions. The successful run takes 154.86 guarded
seconds, with 0.63 s checkpoint replay. No core edit, unique attribution of the
earlier timeout, or general performance adoption follows.

The [actual crossing-pair decision](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-crossing-pair-decision-v1.json)
then verifies two changed-policy days from each original saved extended incoming
state, with no EOS/control reset. Local temperature separation changes from
2.671e-7 K to 2.534e-7 K after one day and -8.076e-9 K after two days. Magnitude
amplifications 0.949 and 0.0302 pass the separately declared bound of 10.
Independent source, global heat/salt inventories, local staged temperature,
positive wet salinity, full observations and all 80 selected linear systems pass.
This is a local mechanism bound, not a full-state conditioning certificate.

The [conditional finite-pair prediction](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-finite-pair-decision-v1.json)
now tests a baseline tangent along the full saved incoming difference, divided by
the existing -6e-6 coordinate. Initialization, parameters and history are preserved.
Extended subtraction precedes rounding the baseline/direction to binary64.
All ten one/two-day observation-group comparisons pass their existing budgets;
the largest error uses 2.01% of its allowance. The original first-window covariance
and separate scalar block remain. The observer differential is independently
reconstructed by its exact polynomial identity at fixed geometry. Full native
primal/tangent schemas and the original primal/inventory budgets pass. The four
ordinary endpoints are reused. This is a conditional finite-pair result, not an
annual wind derivative or an original central-difference/Taylor certificate.

The local temperature prediction gets both change signs right but misses by
5.397e-9 K after one day and 3.164e-11 K after two. Independent staged budgets
close within the original recovery bounds. On day one, finite activation of
capped cooling produces an isolated -5.400e-9 K source increment that the cold-side
tangent predicts as zero. Vertical/surface dynamics account for nearly all the
5.397e-9 K local miss. On day two, the source term cancels the incoming local
mismatch; the remaining 3.164e-11 K residual is dominated by neutral/skew mixing.
This does not establish a changed neutral branch or unique upstream wind cause.
No local relative-error threshold is introduced.

The [changed-source annual baseline decision](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-year-baseline-decision-v1.json)
now extends this case to the original 360-day response from the exact archived
annual preparation. The native baseline and all three forward columns are finite
at days 120/240/360. Complete controlled inputs at both original radii, parameters,
restart states, daily source/predicate witnesses and 153 floating fields per
control column are retained. Nine independently reconstructed observer
differentials pass. This verifies the observation map applied to the propagated
columns, not the model derivatives themselves.

An independent 63-mantissa-bit ordinary baseline, using the exact original GPU
pressure operator and frozen extended solver helper, now covers all 360 days.
Every daily 64-feature native/reference comparison meets the original rtol1e-10,
atol1e-9 criterion. Maximum absolute difference is 2.068e-10 in normalized units.
Independent reconstruction covers all daily source fields, local temperature
budgets and 7200 selected pressure/island/TDMA systems. Captured source/convection
predicates match on owned support; full neutral-branch identity is unverified.
Complete global tracer inventories are independently reconstructed at four native
and five reference adjacent-state transitions. Other global inventories and
unsaved full TDMA systems retain their frozen-source runtime-monitor scope.

The changed annual profiles differ from the archived original native baseline
by 0.0293 noise units RMS under the unchanged covariance. This is a diagnostic
model contrast, with no adequacy threshold or original-case promotion.

The [annual wind comparison](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-wind3-year-decision-v1.json) now passes all
twelve original whitened profile groups and all three separate scalar groups
at the original +/-3e-6 radius and days 120/240/360. Worst group error uses
2.23% of its unchanged budget. The complete 180x180 original covariance
is applied across the annual profile vector; scalar blocks remain separate.
Both independent 63-mantissa-bit ordinary paths verify through day 360, including
all 14400 selected linear systems, daily source/local-temperature checks and
lossless day-120 restarts. Captured source/convection predicates match the native
baseline on owned support. Full neutral-branch identity remains unverified.
Complete global inventories are independently reconstructed at five adjacent
transitions per path; other global inventories and unsaved full TDMA systems
retain their frozen-source runtime-monitor scope. Perturbed native ordinary
trajectories were not run, and differences from the native baseline describe
the perturbation rather than verifying perturbed primal accuracy.

This verifies one annual control comparison at one original radius. The fixed
first-order remainder is 1.987e-10. A separate saved-data proof shows that the
unchanged Taylor rule cannot pass for any nonnegative second-radius remainder.
If that remainder is at/below 1e-10, the maximum remains above the floor; if it
is above the floor, the convergence order is below 0.625 rather than at least
1.7. No second-radius trajectory is needed to determine this failed admission.
The excluded first-radius interval is (1e-10, 6.473e-10).

Independent decomposition gives an even-response norm of 1.984e-10 versus an
odd central-derivative mismatch of 3.106e-13. The day-360 Southern temperature
block contains 98.14% of the even component's squared norm in the original
ordered whitening coordinates. This identifies a response component, not a
physical mechanism or asymptotic quadratic law. A separate
[saved burst investigation](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-wind3-even-response-decision-v1.json) now resolves one local mechanism.
Daily physical profiles show excursions near days 124/255, with a maximum
4.298e-11 K profile norm versus 2.549e-12 K at day 360. All 360 daily heat maps
share the captured active sets and their even flux matches the affine response
to incoming even temperature, excluding a new heat-cap switch.

Exact 17-day replay of all three paths from verified day-240 full172 checkpoints
reproduces every archived observation. Independent thermal-stage and 1020 selected
system reconstructions locate the day-255 burst in isopycnal mixing near
58S,58E,65m. All sixteen raw neutral-slope calls, four tensors and K11/K22/K33
reconstruct on days 254–257. Captured face-supported stability, slope-sign and
lateral steep-floor choices match; full annual neutral identity remains unverified.

Ten tracer-substep calculations reproduce the actual isopycnal output and
intervene on its coefficients. Holding only K33 at baseline reduces the even
Southern temperature profile increment from 2.435e-11 K to 5.207e-14 K
(99.79%). Explicit fluxes and right-hand sides are identical. Independent
finite-volume divergence and full wet-column matrix actions verify all ten
calculations, maximum backward error 1.886e-19. All thirty selected TDMA systems
pass, and the direct even-input identity verifies the fixed-coefficient linear
map. This isolates coefficient dependence and tracer interaction in one event,
not every annual contribution. Freezing K33 remains a diagnostic intervention.

The fixed Taylor obstruction and parked second-radius admission run remain.
Reopen only for corrected evidence changing the fixed remainder or a separately
justified scientific response/source. Remaining
controls, full-objective reverse and useful changes remain unverified. No fitting.
Original source/model, criteria, noise/priors and annual failures remain unchanged.
The burst investigation used 87.46 guarded seconds, 1009.62 MiB peak,
51 complete ordinary steps, one retained partial failed step and ten tracer-only
evaluations. Two capture/reporting failures remain preserved. The preceding wind
cycle used 681.22 guarded seconds, 891.97 MiB peak and 720 ordinary steps.
Neither cycle added AD/GPU calls. All earlier evidence remains retained.

The annual baseline cycle used 562.90 guarded seconds, 2070.25 MiB peak, with
360 independent ordinary steps. Native work comprised 360 ordinary primal steps,
360 shared primal linearizations and 1080 streamed tangent columns. The preceding
finite-pair cycle used 104.64 guarded seconds, the reverse/pair cycle 525.28,
and the forward/source cycle 962.55. All stopped and failed attempts remain.


The coupled/joint cycle used 6.43 guarded seconds, 598.30 MiB peak, two changed-
policy native steps and six frozen source calls, with zero AD/GPU calls. The
preceding crossing cycle used 27.98 guarded seconds, 476.09 MiB peak and 21
baseline calls, with zero AD/GPU calls. This includes a retained saved-audit constant-precision failure;
the corrected audit preserves the original binary64 salinity reciprocal before
long-double promotion and changes no tolerance. The native replay ran once.
The original Taylor and revised branch gates remain failed.

[Independent coupled-pilot reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-saved-v1.json)
verifies all 32 saved states/transitions, dense tracer solves, roots and budgets.
The separately specified [common-hour coupled-rate reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-verification-v1.json)
then verifies all 1792 pairs at 14.0625/7.03125/3.515625 seconds and passes the
unchanged allocation/recovery gates. The fine-pair heat difference is 42.6 J and
PE difference is 296.3 J against a `3.2768e10 J` initial bank. Both are below the
714061 J recovery floor, so convergence order remains unresolved. The coupled
hourly allocation agrees within recovery bounds; the original hourly 62.16%
over-allocation and signed-energy failures remain preserved.

The weak coupled case changes stratification by only `1.13e-6` relative. Its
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
took 19.20 seconds at 47.68 MiB. Original signed-energy and hourly failures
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

The separate [shear-funded primal reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-saved-v1.json)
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
admitted by the conservative one-step result.

A separate [continuous-production column reconstruction](../../benchmarks/results/optimization-continuation/continuous-production-column-saved-v2.json)
verifies 1793 candidate pairs with independent dense solves, matrix exponentials
and full energy recovery. Its joint mean-energy viscosity/diffusivity convention
reduces fine-pair PE/heat changes to 0.489%/1.503% of initial bank. Heat still
fails the unchanged 1% gate; the added source-transfer screen fails at 1.987%.
Resolved orders are near one, with no internal length caps (maximum 45.99%).
The 3600-second comparison remains inaccurate. Native binding is deferred.

The [scalar primitive](../../benchmarks/results/optimization-continuation/continuous-production-scalar-v1.json)
passes 14 independent endpoint/mean and derivative cases, including zero energy,
zero production/loss and stiff decay. The column control reproduces all 256
saved native source-ordered steps and the source-free physical endpoint. The
production mean may exceed incoming energy; this is a separate convention from
the original bounded sink-only factor. Scalar products establish no column or
native derivative support. The [decision](../../benchmarks/results/optimization-continuation/continuous-production-decision-v1.json)
requires local time-error attribution before another full-hour formulation test.
The cycle used no new native calls, 28 scalar AD transforms and 9.58 guarded
seconds, including the preserved report serialization failure; peak was 635.76 MiB.

A [saved-anchor local-error calculation](../../benchmarks/results/optimization-continuation/continuous-production-local-defect-v1.json)
resolves both incoming-rate and backward-Euler gradient timing contributions
against two continuous-column solvers. The separate [midpoint pilots](../../benchmarks/results/optimization-continuation/centered-production-column-saved-v1.json)
verify CN momentum/tracer equations, midpoint physical shear, constant-production
moments and a zero-source control; six local bank errors improve 88.5–99.7%.

The separately specified [midpoint column hour](../../benchmarks/results/optimization-continuation/centered-production-hour-saved-v1.json)
now passes the unchanged temporal and added source-transfer gates at the original
resolutions. Independent reconstruction verifies all 1793 pairs. Fine-pair PE/heat
changes are 0.000287%/0.001006% of initial bank, with resolved orders near two;
shear transfer changes 0.000958%. Internal lengths stay below 46.06% of caps.
CN kinetic work has zero BE numerical heat, verified by the energy identity.
This separate integrator preserves the original BE failures and bounded-factor
semantics. Its 3600-second PE/heat still differ by 36.23%/126.81% of initial bank
from the finest result. No coarse-step accuracy claim follows.

The [decision](../../benchmarks/results/optimization-continuation/centered-production-decision-v1.json)
admits a smallest native midpoint binding with independent full-carry equations,
source and budget checks. Native carry, derivatives and physical adoption remain
open. This cycle used 5.41 guarded seconds at 84.64 MiB peak, 1805 new column
steps, one reused prefix and 18 continuous-reference solves. No native or AD calls.

The separate [native midpoint mechanism](../../benchmarks/results/optimization-continuation/native-midpoint-production-saved-v1.json)
now verifies two 14.0625-second cases with zero and declared shear. Complete
145-field carries are saved. Independent dense CN equations, midpoint staggered
source/interpolation, bank moments, diagnostics and full KE/PE/TKE/heat recovery
pass in all four columns. Physical endpoints match the verified column to
roundoff. The sheared residual is 20.6 J against a 6805.7 J bound; zero shear
has no production or KE change. An endpoint-gradient source clock would
undercredit 20.759 billion J, over three million recovery bounds.

This process-local policy selects common mean coefficients during native
friction with native masked TDMA, then uses the native pressure and tracer stages.
The independent audit excludes extra advection/pressure work in the homogeneous
fixture. The inactive boundary coefficient uses the established native
constitutive relative tolerance of 1e-12 for its floating-point product ordering;
active root, dense-equation, physical-budget and original temporal criteria are
unchanged. No default source file changes or broader-flow support follow.

The [decision](../../benchmarks/results/optimization-continuation/native-midpoint-production-decision-v1.json)
admits native-hour preparation, including a small coarse solver check before the
original-resolution batch. Native full-hour accuracy and AD remain unverified.
This cycle used two native steps, no AD, 10.66 guarded seconds and 1072.44 MiB
peak. All previous failures remain preserved.

The [coarse native solver check](../../benchmarks/results/optimization-continuation/native-midpoint-coarse-solver-v1.json)
independently confirms a 32-iteration root truncation, distinct from coarse time
inaccuracy. Its root/bank relative errors are 6.6e-4/1.4e-4, while CN equations,
source and bank moments are faithful at the supplied coefficient. A saved
fixed-point replay reproduces the native coefficient and reaches 1e-14 after
about 204 iterations. The predeclared selection rule chooses 512 coarse iterations.

The [repair verification](../../benchmarks/results/optimization-continuation/native-midpoint-solver-saved-v3.json)
passes unchanged native root/equation/source/budget criteria, with a 7 J coarse
energy residual against 7062 J and a root residual of 5.4e-16. All 145 fine-step
endpoint fields replay bitwise; fine levels retain 32 iterations. No equations,
physical parameters or original accuracy criteria change. The converged
3600-second step still fails temporal accuracy. A missing verifier-loader import
is preserved separately; the corrected verifier uses the same saved arrays.

The [decision](../../benchmarks/results/optimization-continuation/native-midpoint-coarse-decision-v1.json)
admits the original-resolution native-hour batch using policy V2 and both verified
prefix/comparison pairs. It needs at most 1791 new native steps. Native full-hour
accuracy and AD remain open. The coarse check/repair used three native steps,
17.07 guarded seconds at 1058.23 MiB peak and no AD, including the preserved
verifier-loader failure.

The [native midpoint common-hour reconstruction](../../benchmarks/results/optimization-continuation/native-midpoint-production-hour-saved-v1.json)
now verifies all 1792 fine pairs plus the reused coarse pair and passes the
unchanged temporal and added source/KE-transfer gates at original resolutions.
Every step retains all 145 carry fields and matches the saved independent column
trajectory within the original tolerances. Fine-pair PE/heat differences are
0.000287%/0.001006% of initial bank, with resolved orders near two; shear transfer
changes 0.000958%. Independent native momentum/tracer equations, midpoint source,
matrix-exponential bank moments and full KE/PE/TKE/heat recovery pass. Stratification
changes 20.59%; no internal cap engages, with maximum fraction 46.06%.

This is refined-hour numerical support for the homogeneous stable positive-bank
linear-EOS research tile. CN kinetic work has zero BE numerical heat. The
converged 3600-second PE/heat still differ by 36.23%/126.81% of initial bank from
the finest response. Original BE/source-order/signed-energy failures and bounded
sink-only semantics remain. This primal comparison alone establishes no
midpoint derivatives, transported-bank, nonlinear-EOS or default/global adoption.

The [decision](../../benchmarks/results/optimization-continuation/native-midpoint-hour-decision-v1.json)
admits a separately specified one-step native JVP/VJP/FD preflight with original
energy/stratification controls and scales, extended to shear/momentum coupling.
The native batch used 1791 new steps and two verified reused pairs in 70.73 guarded
seconds at 1128.12 MiB peak. Saved-only independent reconstruction took 25.88
seconds at 79.69 MiB, with no additional native or AD calls.

The [native midpoint sensitivity preflight](../../benchmarks/results/optimization-continuation/native-midpoint-ad-preflight-saved-v1.json)
now verifies three initial log controls (TKE, stratification, zonal shear) and
92 physical features, retaining the original first 60 response semantics and
adding U/V. Three individual JVPs and a complete VJP pass, with maximum transpose
error 6.8e-13. All 36 feature-group FD checks pass at original 1e-3/3e-4 scales
and tolerances. Independent reconstruction verifies every one of 13 physical
pairs, all 145-field captures, exact baseline replay and analytic control/EOS
inputs. Tracer coefficients use incoming nominal viscosity as their denominator;
the current native `kappaM` is time-mean. Production factors can exceed one under
this separate formulation; original bounded sink-only semantics remain intact.

Derived one-step mixing, physical production and heat sensitivities also pass
18 comparisons using the original FD criterion. Initial-stratification effects
are subtracted when deriving PE-gain derivatives. At the tested small shear
perturbations, production and mixing increase; about 94% of marginal extra
production remains in TKE during the first 14.0625-second step. This local
partition does not establish its later one-hour allocation.

The local preflight used 17 model evaluations including four AD products in
23.07 guarded seconds at 1387.66 MiB peak; saved reconstruction took 0.62 seconds.

The [complete native midpoint hour](../../benchmarks/results/optimization-continuation/native-midpoint-ad-hour-saved-v1.json)
now verifies three initial controls and 92 features at the original FD scales
and tolerances. All 36 final feature groups, full-carry checkpoint contractions
and 24 derived allocation checks pass. Independent reconstruction verifies all
3072 perturbed physical transitions. The 16-RAM binomial hour records 256 forward,
636 recomputed and 256 reverse steps, including primal work inside reverse. The
scoped reverse compiler workaround remains. Marginal extra shear production
funds 22.12% mixing, 77.43% heat and 0.45% remaining TKE over the hour; the mixing
sensitivity to stratification changes sign from the first step. The
[decision/costs](../../benchmarks/results/optimization-continuation/native-midpoint-ad-hour-decision-v1.json)
record 218.66 guarded seconds and 2152.18 MiB maximum sampled process-tree memory.

A separate [finite initial-shear trial](../../benchmarks/results/optimization-continuation/native-midpoint-finite-shear-saved-v2.json)
passes its explicitly declared 10% finite-effect budget at +0.005/+0.01 log shear.
Mixing prediction errors are 1.98%/3.91%, and Taylor remainder order is 1.98.
The larger trial passes the original 256/512/1024 temporal/source gates; refinement
changes its mixing effect by 0.0022% of the predicted signal. All 2048 physical
pairs independently verify. This budget is local to the new trial and changes no
historical criterion. The [decision/costs](../../benchmarks/results/optimization-continuation/native-midpoint-finite-shear-decision-v2.json)
record 110.03 guarded seconds, including a preserved zero-step CPU-affinity
admission failure, and 1120.26 MiB maximum sampled process-tree memory. No fitted
optimizer or uncertainty-scale claim follows.

A separate [all-zero-bank preflight](../../benchmarks/results/optimization-continuation/native-midpoint-zero-bank-saved-v1.json)
identifies removable normalization at the original 14.0625-second step. Candidate
V3 solves for absolute mean viscosity, preserving the original positive endpoint
within 5.6e-17 across 145 fields and recovering an exact absorbing zero-energy
state. The old nonfinite endpoint is retained. Strict-side energy/viscosity ratios
approach the independent matrix-moment limit to 2.9e-10. Fine feedback gain is
below 0.06. At the saved initial N/shear, the separate 3600-second infinitesimal
equation has gain 1.0446 at two interfaces, with a critical step near 1628.67
seconds. This discrete-clock limit does not uniquely attribute the original
finite-bank coarse failure.

The [physical boundary products](../../benchmarks/results/optimization-continuation/native-midpoint-boundary-products-saved-v1.json)
verify one nonnegative initial-energy amplitude and 140 physical features with
fixed positive-reference normalization. The JVP agrees with independent
scalar-moment/dense-flux limits within 5.1e-12; cotangent error is 8.6e-13. Both
ordinary positive differences pass all 18 original numeric group budgets at
1e-3/3e-4. Seven strictly positive physical pairs and one exact zero identity
independently verify across both batches. This establishes a physical right
derivative along the stated ray, with no full-carry Frechet derivative of
square-root diagnostics. The [decision/costs](../../benchmarks/results/optimization-continuation/native-midpoint-boundary-decision-v1.json)
record 12 timestep/product evaluations, 29.65 guarded seconds and 1276.03 MiB
maximum sampled process-tree memory. Existing V2/V3 evidence retains its scope.

A [coupled native-stencil transport column](../../benchmarks/results/optimization-continuation/native-wbank-transport-column-saved-v1.json)
now verifies vertical TKE import into an empty interior bank at fixed total initial
energy. It uses native default `alpha_tke=1`, neighboring-viscosity/`dzt`
conductance and the half surface W volume. All four mean viscosities are coupled,
including the surface coefficient that now enters transport. Independent
face-flux, dense CN, forced-linear Radau moments and complete energy checks pass.
Local energy error order is 2.97, versus 2.05 for endpoint-only transport, against
independent continuous bank responses agreeing within one joule. Endpoint-only
transport conserves total bank but misses mixing at the initially empty interface.
This local-order discriminator changes no original common-hour accuracy gate.

The [native transport mechanism](../../benchmarks/results/optimization-continuation/native-wbank-transport-saved-v1.json)
now verifies three 14.0625-second cases with full 145-field captures. Imported
energy of 221.06 billion J at the empty interface supports 2.90 billion J of actual
mixing work; total energy residual is 7.9 J against 6805 J. Original source/root,
native dense equations, diagnostics, inventories and PE/work/bank criteria pass.
The no-transport physical control and exact all-zero state are preserved. The
[decision/costs](../../benchmarks/results/optimization-continuation/native-wbank-transport-decision-v1.json)
record six column steps, three native steps, no AD, 17.21 guarded seconds and
1158.11 MiB maximum sampled process-tree memory.

The [native transported-bank common hour](../../benchmarks/results/optimization-continuation/native-wbank-hour-saved-v2.json)
now passes the original 256/512/1024-step temporal and source-transfer gates.
Fine-pair mixing-work/heat differences are 0.00161%/0.00557% of initial bank against
the 1% limit. Shear transfer differs by 0.00712%; all resolved orders are near two.
Independent coverage includes all 1792 full-carry transitions, with 17 verified
prefix pairs reused. Stratification changes 14.97%, and internal lengths stay
below 42.7% of caps. Actual source, native equations, transport moments, PE/work,
bank/heat recovery, clocks and diagnostics pass unchanged checks. The initially
empty interface receives energy early but has a net outward integrated transfer
by the end of this trajectory.

The [decision/costs](../../benchmarks/results/optimization-continuation/native-wbank-hour-decision-v1.json)
record 1791 new native steps this cycle, one prior native pair reused, no AD,
137.55 incremental guarded seconds and 1194.08 MiB maximum sampled process-tree
memory. Costs include spectral calibration, timing admission, independent checks
and the preserved verifier JSON-serialization failure. The corrected verifier
changes NumPy-scalar reporting only; no model data or criteria were changed.
No single 3600-second comparison was rerun; earlier policy/coarse evidence retains
its scope.

The [local transported-bank product preflight](../../benchmarks/results/optimization-continuation/native-wbank-ad-preflight-saved-v1.json)
now verifies initial logenergy, logstratification and logshear for 156 physical
features, including source/work/heat/import observations with fixed positive
reference scales. Three JVPs, a complete seeded VJP and all 60 original numeric
group checks pass at 1e-3/3e-4. Independent reconstruction verifies 13 full-carry
physical pairs, initial controls/EOS, observer meanings and 36 allocation/import
comparisons. Transpose error is 1.5e-12; global transport-gradient conservation
also passes. Local imported-energy log sensitivities are 1.9994, -0.6211 and
0.2073 for energy, stratification and shear. These establish local feedback
sensitivities along the stated family, without a useful finite-step claim.

The [decision/costs](../../benchmarks/results/optimization-continuation/native-wbank-ad-preflight-decision-v1.json)
record 17 native/program-product evaluations, four AD calls, 28.00 guarded seconds
and 1560.09 MiB maximum sampled process-tree memory.

The [exact 256-step transported-bank products](../../benchmarks/results/optimization-continuation/native-wbank-ad-hour-saved-v1.json)
now verify three initial log controls and 156 terminal physical features.
Complete 145-field checkpoint contractions pass at one step and the hour. The
16-RAM binomial hour records 256 forward, 636 recomputed and 256 reverse steps,
including primal work inside reverse. The scoped reverse-only compiler setting
is retained and validated in this composition. All 60 final feature-group checks
pass at original 1e-3/3e-4 scales and budgets, as do 24 cumulative global allocation
checks. Independent physics covers all 3072 ordinary perturbed transitions.
The stratification sensitivity of mixing changes from +0.01187 initial banks per
log control at the first step to -15.6337 over the hour.

Auxiliary imported-energy checks for logshear at 1e-3 remain failed at steps
101-108, or 23.67-25.31 minutes; 3e-4 passes there. The worst miss is 1.66 times
the original group budget. A [saved-vector discriminator](../../benchmarks/results/optimization-continuation/native-wbank-import-curvature-v1.json)
finds quadratic scale dependence and a Richardson discrepancy below 0.004% of
the original budget, supporting finite-difference truncation near a small
transient sensitivity. This diagnostic replaces no original gate or failure.
Passing the final hour gate does not establish accurate linear predictions at
all intermediate times for the larger perturbation.

The [decision/costs](../../benchmarks/results/optimization-continuation/native-wbank-ad-hour-decision-v1.json)
record 5247 timestep/product evaluations, 276.03 guarded seconds and 2273.16 MiB
maximum sampled process-tree memory, including independent reconstruction and the
saved-only diagnostic. Terminal source/work/heat/import observations remain distinct
from cumulative global endpoint-budget allocations; cumulative per-interface
import derivatives are not established.

The separately specified [finite shear trials](../../benchmarks/results/optimization-continuation/native-wbank-finite-decision-v1.json)
admit one useful exact-hour mixing prediction at +0.005 initial log shear. Its
5.86% error passes the new trial's 10% prediction budget, and its own original
256/512/1024 refinement passes unchanged physical, 1% bank and order 0.8
temporal/source gates. Numerical contamination is 0.0222% of the predicted effect
against the declared 1% limit. The +0.01 point fails prediction at 11.25%, despite
passing physical and numerical-effect checks; the original joint trial stays
failed. Taylor remainder order is 1.941 against 1.8. All 3584 new ordinary physical
pairs independently reconstruct, including the separately declared smaller-point
refinement that reuses its 256-step data. Cost is 231.68 guarded seconds and
1158.96 MiB maximum sampled process-tree memory, with no AD calls.

This establishes one finite point in this fixture, without certifying an interval
or the failed transient import windows. Broader mixed-zero states, signed deficits,
horizontal transport/advection, nonlinear EOS and default/global adoption remain open.

The [saved global source discriminator](../../benchmarks/results/optimization-continuation/global-work-funding-decision-v1.json)
reconstructs prescribed diffusivity and nonlinear dynamic-enthalpy diagnostics
from archived fields in both matched first-day geometries. All incoming TKE is
zero and all tracer diffusivity is prescribed. Dense independent solves match
all 4638 owned wet columns within 5.43e-20. Funding positive interior background
work removes about 99.5% of negative-energy inventory, but leaves 2412 negative
cells in 1173 columns per geometry. All remaining interior sources are nonnegative.
Every residual column has negative surface RHS; independent tridiagonal solves
with consuming surface work funded also have no negative values before any
clipping. Interior background funding alone is insufficient for this frozen step.

This locates a boundary-work requirement without selecting a physical reservoir
or validating a coupled trajectory. Nonlinear diagnostic work is not an exact
finite ocean PE reconstruction. The native replacement study must distinguish
surface tracer energy input from turbulent work before adding a finite background
bank. Cost is 3.31 guarded seconds,
294.56 MiB maximum sampled process-tree memory, and zero ocean/AD calls, including
the retained V1 inventory-mask failure. V2 corrects only wet surface support;
original criteria and failed global outcomes remain unchanged.


The [native boundary-input test](../../benchmarks/results/optimization-continuation/native-surface-boundary-decision-v1.json)
now verifies six isolated 1800s native linear-EOS compositions, combining zero or
prescribed interior mixing with heating, cooling and zero forcing. Independent
dense tracer/TKE equations, analytic EOS and finite PE accounting distinguish
internal mixing work from prescribed tracer boundary PE input. The surface
diagnostic equals the latter. With no interior mixing, heating supplies
966.29 billion J of PE; the legacy source charges that amount to TKE, clips
966.25 billion J at the surface and retains a small interior deficit. Cooling
instead creates TKE through that source classification.

A separate research candidate charges only interior work to TKE and records
signed boundary PE input explicitly. Its no-mixing TKE and clipping are exactly
zero for all forcing signs. Across all six cases its maximum explicit-boundary
PE-budget defect is 27.4 J, below the unchanged 464.9 J recovery bound. Background
deficits remain visible, so the candidate supplies no background-work remedy.
This selects an accounting convention for the stable fixed-volume linear-EOS
replacement study. It does not settle convective or nonlinear thermodynamics.

The test costs 37 native operator calls, 3.95 guarded seconds and 684.17 MiB
maximum sampled process-tree memory. It contains no full model steps or AD and
does not clear full-integrator, temporal, derivative or global gates.

The separate [native V5 background-bank pilot](../../benchmarks/results/optimization-continuation/native-background-bank-decision-v1.json)
now verifies seven complete 14.0625s native steps with 150 captured fields.
Six cases begin at zero physical TKE and velocity with signed surface heat input
and zero, ample or limiting background banks. A seventh restores the exact
mixed-empty sheared V4 input with background funding disabled. The new carried
W bank pays centered internal PE work from the actual selected tracer flux;
signed boundary PE input remains separate. No bank recharge or transport is modeled.

Empty banks select zero background flux and ample banks the full requested
diffusivity. Limiting banks select about 14.47% and fund 65.536 million J, exhausting
interface 2 within roundoff while other interfaces retain funds. Both reservoirs
remain nonnegative, physical TKE is exactly zero in all six background cases,
and no clipping occurs. Independent long-double dense centered tracer equations,
analytic finite PE, bank debits, tracer inventories and maximal feasible factors
pass the original physical criteria. The largest background-case energy residual
is 57.3 J against the unchanged 464.9 J PE recovery bound; maximum relative bank
error is 2.06e-16. The 145 shared V4 control fields retain parity and the original
independent transported-bank/source/friction/energy audit passes.

The pilot costs 7 native steps, 9.14 guarded seconds and 1038.88 MiB maximum
sampled process-tree memory, with no AD calls. This admits the zero-physical-TKE
background mechanism and preserves V4. One column-wide factor can leave unused
funds after an interface exhausts.

The separate [concurrent native-bank test](../../benchmarks/results/optimization-continuation/native-background-concurrent-decision-v1.json)
now independently verifies four 14.0625s steps on the exact mixed-empty sheared
input, with heating/cooling and ample/limiting background banks. Actual centered
mixing work splits into physical and background contributions with separate signed
boundary PE input. Physical TKE funds about 8.84 trillion J; limiting background
banks fund 65.59 million J at about 14.487% of requested background diffusivity.
Both reservoirs remain nonnegative and no clipping occurs.

Independent dense tracer/friction equations, staggered midpoint source, weighted
spectral physical-bank endpoint and mean, per-interface physical/background
balances, maximal feasible flux and tracer inventories pass original criteria.
Transport imports about 221.06 billion J to the initially empty physical interface.
The largest finite PE-work discrepancy is 83.6 J against 464.9 J; the total energy
residual is at most 86.4 J against the unchanged 500eps construction, about
6805.4 J here. Physical-bank relative errors remain below 1.55e-16 and background
errors below 9e-17. This verifies concurrent short-step funding without a duplicate
mixing-work charge in the recorded stable linear-EOS composition.

Cost is 4 native steps, 8.48 guarded seconds and 1035.18 MiB maximum sampled
process-tree memory, with no AD. Repeated depletion/active-set transitions, time
accuracy, background source interpretation and nonlinear/global support remain open.

The [limiter product discriminator and repair](../../benchmarks/results/optimization-continuation/background-limiter-products-decision-v1.json)
now identifies suppressed active budget sensitivity in V5. Feasible bisection
returns a zero selected-factor derivative with respect to log background funds,
while independent implicit CN gives about 0.144875. Ample branches pass, but active
branches retain 22 failed analytic groups, 44 failed original-scale FD groups and
two failed independent reverse contractions. JVP/VJP self-consistency alone does
not detect the incorrect derivative.

A separate V6 policy adds scalar implicit differentiation to the same primal
search. All 144 feature-group checks at original 1e-3/3e-4 scales and budgets,
72 independently linearized dense-CN groups and independent reverse contractions
pass for 84 features and three log controls of background funds, physical
diffusivity and signed surface-flux amplitude. Four saved concurrent cases cover
strictly active and ample branches. Maximum FD error uses 0.627% of its original
group budget; maximum independent reverse error is 1.29e-14. The same verifier
reconstructs all 52 ordinary observations for each policy version.

Four V6 native primal replays preserve all 150 endpoint fields bitwise relative
to V5, and independent source/transport/work/heat, both reservoirs, full energy
and inventory audits pass original criteria. This separates a derivative repair
from a physics change. Physical diffusivity remains an input in the suboperator
test; it does not by itself certify the coupled physical root or full timestep.

Total cost is 34.22 guarded seconds, 1032.63 MiB maximum sampled process-tree
memory, 136 suboperator evaluations including 32 AD calls, four native primal
steps and independent verification. The initial module-loader failure had zero
operator calls and is retained.

The [full-native V6 one-step product preflight](../../benchmarks/results/optimization-continuation/native-background-ad-preflight-decision-v1.json)
now verifies the exact limited-heating coupled map for four fixed-pattern initial
log controls of physical energy, stratification, zonal shear and background funds.
All 120 original-scale feature-group checks pass for 208 physical/background
features, as do 64 derived allocation comparisons using the original initial-
physical-bank normalization. Fixed positive physical/background observer references
remain distinct from actual empty-interface values. The largest response-group
error uses 23.3% of its unchanged budget.

Independent reconstruction covers all 17 ordinary baseline/perturbed pairs:
four-control/EOS family, centered native tracer/friction equations, physical
moment root, midpoint source, transported endpoint/mean, both reservoir debits,
actual work split, signed boundary PE input, heat, full energy and inventories.
The complete 150-field checkpoint contraction passes with one forward, one
recomputed and one reverse step. All floating cotangents are finite, and independent
control composition agrees with the reverse result. Maximum forward/reverse
contraction error is 1.63e-12; control-composition error is 6.47e-13. The reverse-only
backend optimization option 0 is retained and validated in this composition.
The full-native background-factor log-budget sensitivity is 0.144875.

Total cost is 56.19 guarded seconds and 2437.94 MiB maximum sampled process-tree
memory, including a retained syntax-failed verifier launch and corrected saved-only
verification. There were 22 requested native evaluations, including four JVPs,
one checkpoint reverse request and the 17 ordinary physical pairs; checkpoint work
counts are reported separately. No native rerun was needed for the verifier repair.

This clears the local derivative gate for the declared fixed family, with no
all-input Frechet, composed-hour derivative or global claim.

The [native V6 one-hour accuracy test](../../benchmarks/results/optimization-continuation/native-background-hour-decision-v1.json)
now verifies finite-bank physics through background depletion at the original
256/512/1024 resolutions. A 56.25s matched prefix first passed independent physical
and background screens. The hour continuation reuses all 28 hash-identical prefix
pairs and independently reconstructs 1764 new transitions, giving complete 150-field
coverage for all 1792 pairs. The audit permits nonuniform remaining background
funds, zero background work and later import direction without changing any
physical equation or numerical threshold.

Both reservoirs remain nonnegative and no clipping occurs. The limiting background
interface exhausts within original initial-bank roundoff on the first step at
each resolution, and background flux is exactly zero thereafter. Physical TKE
continues funding mixing for the remaining hour; finest post-depletion physical
work is 501.47 trillion J. A common column factor leaves about 16.37 million J
of background funds unused at other interfaces. Internal length caps stay below
42.7% of their limits.

Original physical-bank allocation/source gates pass: fine internally funded mixing,
heat and shear-source differences are 0.00160%, 0.00557% and 0.00712% of initial
physical bank against 1%, with resolved orders near two. The separately declared
background-work/remaining-bank screen passes at 0.0176% of its own initial funds
against 1%, with resolved order 0.973 against 0.8. Background allocation has its
own first-order refinement evidence; the physical near-second-order result does
not extend that claim to every component. Recovery floors pass their declared bounds.

Total cycle cost is 165.18 guarded seconds, 1228.84 MiB maximum sampled process-tree
memory and 1791 new native steps, with one prior coarse step reused and no AD calls.
This includes the retained zero-step restore-import failure, prefix and hour runs
and independent verification. The hour continuation itself used 110.95 guarded
seconds against its 300s cap, below the conservative 232.43s forecast.

The [exact-hour V6 product decision](../../benchmarks/results/optimization-continuation/native-background-ad-hour-decision-v1.json)
now retains a failed four-control hour gate. The physical TKE response to initial
background funds disagrees with ordinary finite differences by 0.688% and 3.092%
at the original 0.001 and 0.0003 log perturbations. Errors are 3.43 and 15.44 times
the original absolute-plus-relative budget. All other 118 terminal feature groups,
both complete floating-carry checkpoint contractions and all 56 cumulative global
energy-allocation checks pass. The independent audit reconstructs all 4096 ordinary
perturbed transitions and their complete 150-field states. The 16-RAM checkpoint
schedule reproduces canonical endpoints; reverse compilation remains scoped to
optimization level 0. Terminal source/work/heat/import features remain distinct
from cumulative allocations recovered through endpoint energy budgets.

Auxiliary shear/import failures remain at steps 101–108 for the 0.001 scale,
with worst error/budget ratio 1.664. Background/TKE failures begin at step 112
for 0.001 and step 93 for 0.0003; both persist to the final hour. A separately
declared 0.01 background perturbation reduces terminal TKE disagreement to
0.0980%, below the same numerical budget and to 14.3%/3.17% of the original
errors. Its 512 physical pairs, 15 terminal groups and seven cumulative
allocation comparisons independently verify. This supports precision-limited
ordinary differences, without identifying the exact error source or clearing
the original two-scale gate. That decision did not admit a useful finite update.

The exact-hour batch used 383.88 guarded seconds against 600 seconds and
2489.65 MiB against 3000 MiB. Including independent verification, the separate
diagnostic and its preserved archive-path/zip-metadata audit failures, this cycle
used 509.01 guarded seconds and 7039 timestep/product evaluations. Native batches
ran once each. Corrected diagnostic audit V3 compares all 142 archived source
member names/content hashes and all other provenance entries exactly.

The [independent precision reference](../../benchmarks/results/optimization-continuation/native-background-precision-decision-v1.json)
now attributes the weak-response failure to ordinary coupled-trajectory precision
limits. Replacing final frozen-moment arithmetic at saved steps 93 and 256 changes
the discrepancy by less than 0.07%. Independent analytic moment derivatives
reconstruct local error within 0.1%, with about 90% carried by incoming TKE and
most of the remainder by shear production. No final-moment repair is justified.

A separate homogeneous high-precision coupled column matches seven saved native
transitions at 50/70 digits before hour admission. It retains the same CN tracer/
momentum equations, linear EOS, 32-iteration physical moment root, 48-bisection
background limiter, midpoint shear production and conservative transport. The
50-digit baseline and both original perturbation pairs, plus a 70-digit smaller
pair, give 1792 reduced transitions. Independent reconstruction verifies every
CN/EOS/source equation, spectral endpoint/mean, per-interface physical/background
bank and complete boundary/KE/PE/TKE/background/heat budget.

All 15 terminal feature groups pass at both original background-control scales,
with TKE disagreement 0.0000166%/0.00000145%. The smaller pair converges between
50 and 70 digits. The intended-equation sensitivity is verified independently;
the original native binary64 finite-difference gate remains failed. The reduced
reference is not full native replay: U differs by up to 1.12e-13, and a near-zero
value differs by 3.79e-14, exceeding its local pointwise comparison budget by
20.63. No fullstate native primal certificate follows from the reduced reference.

The saved audit retained two failures: an auditor transport-sign error, then a
producer terminal-observer mismatch. The final verifier explicitly reconstructs
four total-work coordinates as native-defined zero at the top interface and
independently checks all 208 observations and numerical decisions. Reduced/native
trajectories were not rerun. Total precision-cycle cost, including these failures,
is 267.92 guarded seconds, 54.34 MiB maximum sampled process-tree memory and 1806
reduced steps, with zero native or library AD calls. The hour itself used 261.50
seconds against 600, below its measured-cost forecast of 566.56 seconds.

The [V6 finite/boundary decision](../../benchmarks/results/optimization-continuation/native-background-finite-boundary-decision-v1.json)
now admits the separately declared +0.005 initial log-shear point with fixed
background funds. Predicted physical mixing increases by 53.455 trillion J;
actual coarse-hour change is 56.586 trillion J. Prediction error is 5.86% against
10%. Numerical contamination is 0.0222% of predicted effect against 1%. Cached
original +0.0003/+0.001 trajectories give Taylor orders 1.997 and 1.984 against
1.8, without new smaller-radius runs. All 1792 new 150-field physical transitions
independently verify; 512 previously verified pairs are reused by frozen identity.

Original temporal/source gates pass at 256/512/1024 steps. Fine physical mixing,
heat and shear differences are 0.00233%, 0.00810% and 0.01020% of initial physical
bank, resolving near order two. The separate background screen passes at 0.0176%
of its own initial funds and order 0.973. Internal caps remain below 43.5%.
Other bank-allocation predictions are reported without extending the accepted
mixing target to an inference or optimization claim.

A separate ten-evaluation native suboperator test examines exactly zero funds
at all three interior background interfaces. With physical diffusivity fixed,
the physical factor right derivative is the minimum of funding increments divided
by positive work capacities. Directions (1,0,1) and (0,1,0) each give zero; their
sum gives 0.144875 per column. Native JVPs give 0.124091, 0.062046 and 0.186137,
and predict negative remaining-bank increments. Independent dense CN and both
original one-sided scales verify every physical right-direction group.

The funding-cone derivative is nonadditive, ruling out a single Frechet Jacobian
or adjoint at this corner. A different linear custom rule cannot remove that
mathematical obstruction. Ordinary products are unsupported there; reopening
requires a strictly positive smooth funding family or an explicitly chosen
physical one-sided direction. This exact-all-zero corner is distinct from the
verified hour's single exhausted interface with funds remaining elsewhere.
Strict active/ample derivatives and the accepted finite point retain their scope.

The [mixed-zero funding decision](../../benchmarks/results/optimization-continuation/background-mixed-zero-decision-v1.json) distinguishes a single depleted internal
W-interface bank from the all-zero corner. Native V6 suboperator JVPs and VJPs
match independent physical right derivatives for each of three single-empty
patterns and a positive control. The coupled test exposes a numerical funding
limit: its fixed 48-step bracket leaves relative unused funds up to 4.55e-11,
above the unchanged 500-epsilon criterion (1.11e-13). Refinement alone then
exposes a tiny negative bank from later-stage rounding; both failures remain.

A separate research V9 candidate uses a verified bank-scaled refinement bracket
and an eight-epsilon conservative reserve only for unresolved columns. All
physical equations and implicit derivative rules remain unchanged. The complete
14.0625 s native map now passes all 26 independent physical pairs, 300 original
feature-group and 160 energy-allocation checks, and four complete 150-field
checkpoint contractions. The positive control retains all state values and its
common-fund derivative. Maximum transpose error is 1.27e-16. Source restoration
checks isolate the numerical selection change, and every original criterion is
retained. A 1e-22 specific-energy probe verifies root arithmetic only, extending
no PE/heat signal-recoverability claim.

The cycle costs 183.63 guarded seconds at 2398.34 MiB peak, including failed
candidates and reporting checks. It uses 120 full one-step/product requests,
42 associated AD requests, 40 suboperator requests with 14 AD calls, and seven
small root probes. This admits only tested one-step feasible-cone sensitivities
with one depleted bank. The all-zero mathematical exclusion, other tied limits,
original hour/finite failures, source interpretation and nonlinear/global limits
remain.

The [depletion propagation decision](../../benchmarks/results/optimization-continuation/background-depletion-decision-v1.json) verifies two local 28.125 s sensitivity maps, including the actual zero transition at step 21, and an ordinary physical trajectory through step 22 (309.375 s). The later [depletion-history decision](../../benchmarks/results/optimization-continuation/background-depletion-history-decision-v1.json) verifies sensitivity from the original three interface funds through all 22 steps. Stepwise differentiation propagates the separately evaluated ordinary state exactly. Its products match both admitted local references within 2.71e-20. A retained attempt that propagated the fused AD primal directly fails exact replay by one bit in TKE and its dissipation diagnostic.

All 264 new finite-difference physical pairs pass, with 22 verified baseline pairs reused. The original 90 final-feature comparisons and 48 whole-window allocation comparisons pass, covering PE, physical shear, heat, final physical energy, integrated interface-1 transport, physical work, background work and final background energy. Complete checkpoint reverse uses 22 forward, 50 replay and 22 reverse steps with four RAM slots. Every floating carry cotangent is finite; maximum transpose discrepancy is 1.80e-17. Cumulative allocations are forward-verified; their reverse objectives are untested.

Useful physical mixing change remains unadmitted. At the existing +0.001 limiting-fund point, the coarse derivative predicts 743.10 J additional physical mixing work and the coarse run gives 742.52 J (0.079% prediction error). Halving the timestep gives 767.75 J, a 3.40% effect change against the unchanged 1% contamination screen. All 88 finer physical pairs pass. This first-refinement discriminator does not replace a finest-reference or complete finite-point/Taylor/range gate. The target remains physical mixing work, distinct from direct background work.

The cycle costs 168.23 guarded seconds at 2449.82 MiB peak, including the failed exact-replay attempt. It records 532 native step/checkpoint-product requests with 80 associated AD requests; control and observer AD calls are counted separately in the decision. No core/default change follows. The [funding-timing decision](../../benchmarks/results/optimization-continuation/background-funding-timing-decision-v1.json) localizes this discrepancy with a matched-time intervention. Using the finer two-step first interval, then 21 coarse steps, gives a 768.49 J effect, only 0.74 J from the full half-step result of 767.75 J. All 42 new physical pairs pass. Initial-interval refinement contributes +25.97 J and later refinement contributes -0.74 J along this path. The physical source/heat/final-TKE identity accounts for the original gap with a 0.29 J differential residual. The first-interval timing explanation is supported at the tested 7.43 J tolerance; the half-step reference and selective-prefix schedule are not yet converged or admitted. This diagnostic costs 12.70 guarded seconds at 1064.46 MiB peak and adds no AD calls. The [initial-interval convergence decision](../../benchmarks/results/optimization-continuation/background-funding-prefix-convergence-decision-v1.json) selects a research candidate with 16 initial 0.87890625 s steps and the same 21-step coarse remainder. Physical mixing effects for 4, 8, 16 and 32 initial subdivisions are 781.06, 773.67, 778.06 and 775.69 J. The first fully funded steps number zero, one, two and four, respectively; all branches and all 288 new physical pairs pass independent checks. The direction reversals invalidate the earlier monotone first-order extrapolation. The direct 16-to-32 effect difference is 2.37 J, or 0.3195% of the original predicted effect, below the unchanged 1% screen. This selects derivative validation only. The 32-subdivision result retains the coarse remainder and is not a full uniform-time or certified continuum reference. Candidate full-response/Taylor/checkpoint and remaining time/range gates are open. The cycle costs 75.61 guarded seconds at 1264.26 MiB peak with no AD or core/default change. The [candidate precision decision](../../benchmarks/results/optimization-continuation/background-prefix-precision-decision-v1.json) verifies the selected candidate's 481 physical step reconstructions, 90 grouped final-response and 48 cumulative-allocation comparisons. Its positive physical mixing-work Taylor order is 0.352, below the unchanged 1.8 requirement. The reverse test is stopped. An independent product-rule derivative matches the work observer within 1.4e-9 J per funding unit. The symmetric residual stays near 0.66 J at both original radii. Same-branch diagnostic contrasts at 0.05 and 0.1 improve central-slope agreement with AD by at least 51-fold; these additional scales diagnose conditioning and do not clear the failed original gate.

Salinity, which should remain constant here, drifts by up to 5.68e-14 and accounts for 88–99% of the signed buoyancy slope error in the saved comparison. A separate research V10 arithmetic repair solves salinity relative to a column reference. Source restoration isolates that wrapper and its two salt callsites. The same CN equation, independent nonconstant-profile solution, inventory and constant-shift derivative pass. Constant salinity and its zero funding tangent are exact, and first-limiting-step buoyancy errors fall about ninefold.

The full V10 candidate again passes all 481 physical pairs and the original grouped-response/allocation comparisons. Taylor residuals shrink, but the positive order remains 0.283, so the candidate is still unadmitted and no reverse is run. This is an arithmetic invariant repair, not a default physics change or a completed Taylor/time/range gate. The cycle costs 197.97 guarded seconds at 1779.71 MiB peak, including a retained operator-harness failure repaired without repeating native trajectories. The [higher-precision response decision](../../benchmarks/results/optimization-continuation/background-prefix-decimal-reference-decision-v1.json) resolves the mathematical-versus-execution question on the selected physical column. A 70-digit coupled reference is independently replayed with 90-digit augmented moments. Baseline native profiles agree throughout all 37 steps, and the saved native physical mixing derivative agrees with the central reference derivative within 7.90e-15 relative discrepancy. Ideal original-radius Taylor orders are two; using actual stored initial funding values gives orders 1.958–2.018. The maximum per-step work discrepancy between the two reference calculations is 3.48e-50 J.

Native response error reaches 0.1764 J while the largest resolved reference Taylor remainder is 4.55e-9 J, a ratio of 3.88e7. Exact reaggregation of stored native fields still fails the Taylor gate. The dominant full-window error partition lies in carried-state and stored-coefficient differences, with a smaller within-step tracer/EOS contribution. This is evidence of numerical resolution in the tested composition, not a new derivative or physical-law defect. The reference uses ideal active constraints and does not replace native finite reserves, all 150 carry fields or the failed native gate.

The cycle costs 20.56 guarded seconds at 54.40 MiB peak, with no native timesteps or AD calls. Further ordinary small-radius reruns are parked. The [compensated local response](../../benchmarks/results/optimization-continuation/background-compensated-local-decision-v1.json) now verifies CN and finite-moment primitives plus eight coupled increment roots against independent 90-digit calculations. At the original radii, local Taylor orders are 1.983–2.038, maximum coupled work error is 4.84e-16 J, and every error is below 0.03% of its resolved curvature. The native positive limiting reserve is retained. This local mechanism costs 1.66 guarded seconds at 63.93 MiB peak with no native steps or new AD calls; a failed audit assertion is preserved and corrected with explicit coefficient-defect accounting. The [compensated full-horizon response](../../benchmarks/results/optimization-continuation/background-compensated-history-decision-v1.json) now passes through all 37 steps, including tiny native fractions, depletion and the empty branch. Original-radius Taylor orders are 1.958–2.018, independently recovered by 90-digit absolute-root replay. Maximum work-response error is 4.35e-13 J, and every error is below 0.081% of the resolved curvature. Finite physical fields agree within 1.36e-15 relative discrepancy; conservation, constant salt and native retained bank reserves pass. This cycle costs 9.14 guarded seconds at 80.13 MiB peak, with no new native steps or AD calls. The result verifies the residual-preserving physical-column representation. The original ordinary-native Taylor gate remains failed. The [full observers and cumulative adjoint](../../benchmarks/results/optimization-continuation/background-compensated-observers-reverse-decision-v1.json) now verifies all 208 observations and eight cumulative allocations for all three funds at unchanged grouped tolerances, with independent 90-digit observer discrepancies below 1.32e-14 relative. The native cumulative physical-work checkpoint adjoint passes all 37 steps with exact 150-field replay; its funding gradient differs from direct forward products by at most 6.78e-17 in the objective scaled by 1e6 J. The initial cross-template cotangent failure is preserved; an exact schema-checked transfer resumes only the fine segment from the saved coarse adjoint. This cycle costs 164.43 guarded seconds at 2588.20 MiB peak, including that failure. The [full matched-time screen](../../benchmarks/results/optimization-continuation/background-matched-time-decision-v1.json) now compares that 37-step response with 74 steps at half both timesteps. The same +0.001 funding change gives 777.747915 J and 779.001585 J, a 1.253670 J shift or 0.1612% of the frozen prediction, below the original 1% limit. All 74 native physical pairs and 74 independent 90-digit roots pass; finer response error is below 6.72e-13 J. The paired screen costs 51.31 guarded seconds at 1684.69 MiB peak. It is not a continuum error bound. The homogeneous candidate now passes its scoped numerical/useful-point time prerequisites. The [nonuniform spatial energy study](../../benchmarks/results/optimization-continuation/background-spatial-energy-decision-v1.json) now verifies that contrast at one fine step. Face stress and the mapped TKE source agree within 1.71e-16 relative; global energy residual is -4.63 J against the original 6948.99 J recovery bound, with positive banks and inactive caps. Independent column-energy and total-energy-preserving transfer controls pass 13 physical pairs, 90 original observer-group differences, 48 allocation checks and complete-carry transpose. Physical-work Taylor orders are 1.9996–1.9998; worst positive prediction error is 0.0251%, below 10%. The cycle costs 72.20 guarded seconds at 2375.11 MiB peak. Additional pressure/advection work is negligible in this one-step fixture. The [pressure-stage source repair](../../benchmarks/results/optimization-continuation/background-stage-source-decision-v1.json) identifies a V10source mismatch after pressure updates interior velocities but before cyclic halo exchange: mechanical credit differs by 847.23 J against the original 0.634 J bound, and physical-bank/moment gates fail. V11credits stored CNfriction work. At the exact saved input, the error falls to 0.001 J, all original stage gates pass and only TKE/dissipation change; the other 148 fields are bitwise identical. The global residual after resolved work is -2.39 J within its original 6946.78 J bound. The cycle costs 21.83 guarded seconds at 1083.47 MiB peak. V10failure and all prior versioned results are retained. Tracer advection was zero in that pressure-source case. The [resolved-tracer stage and circulation response](../../benchmarks/results/optimization-continuation/background-tracer-transport-decision-v1.json) now exposes a V11incoming-tracer trial mismatch under a continuity-consistent circulation. The old trial converges, while actual root residual8.23e-7exceeds1e-10and reduced energy residual-817897Jexceeds6954Jrecovery. Separate V12predicts native ABadvection and uses actual pre/post-mixing stratification consistently in root, rates and work. At the identical150field input, all original gates pass: root1.84e-16and energy residual6.02J. A normalized circulation-strength control then passes five independently reconstructed physical pairs,30observer-group/16allocation checks and complete reverse, with exact150field checkpoint replay. Physical-work Taylor orders1.9997–2.0010exceed1.8; the+.001effect is8943.14Jversus8938.40Jpredicted,0.0531%error against10%. The energy-import observer is corrected to the same mixing stage, reusing the native forward and four ordinary rays and recomputing only the affected reverse. The full line costs 129.55 guarded seconds at 2393.20MiBpeak, including two retained setup failures. This verifies one fine step and one circulation control under V12. The [successive transport and boundary-bank repair](../../benchmarks/results/optimization-continuation/background-transport-continuation-decision-v1.json) verifies two successive physical stages through 2.63671875 s, including tracer and pressure history and the first limiting background debit. Native free-surface motion and its energy contribution are reconstructed explicitly. Two inherited audit assumptions, a fixed surface and equality of an unused outer velocity copy, are retained as failed checks. The second stage passes physical budgets but fails strict positivity because four periodic background-bank copies reach -5.99e-16. A separate V13 variant refreshes those copies. At identical input, every physical cell and the other 149 endpoint fields remain bitwise unchanged, strict positivity passes, and the energy residual including surface change is 15.54 J against a 6950.04 J recovery bound. No clipping, physical supply, or acceptance threshold changes. This cycle costs 29.22 guarded seconds at 1110.45 MiB peak, with three native steps and no derivative calls. The [coherent circulation response and paired time screen](../../benchmarks/results/optimization-continuation/background-three-step-circulation-decision-v1.json) now verifies a complete three-step V13 trajectory through the first limiting background debit. All historical physical interiors remain bitwise unchanged. Fifteen independent ordinary pairs pass the original physical and native free-surface checks. All 208 observations, 90 grouped differences, 48 step allocations, 16 cumulative allocations, and the complete reverse contraction pass; the final 150-field checkpoint state replays exactly. Cumulative mixing-work Taylor orders are 1.9997–2.0001. A +0.001 circulation change produces 82,407.63 J against 82,365.16 J predicted, a 0.0516% error against the original 10% limit. Twelve additional half-step physical pairs pass. At the same 2.63671875 s horizon, the finer effect is 82,938.53 J, a 530.90 J shift or 0.6446% of the original prediction, below the 1% numerical limit. This is a paired screen, not a continuum bound. The cycle costs 94.13 guarded seconds at 2821.99 MiB peak. Longer horizons, other controls, physical source/heat feedback, nonlinear physics, and global adoption remain unverified. The [joint transport through limiting energy and the paired time screen](../../benchmarks/results/optimization-continuation/background-joint-transport-horizon-decision-v1.json) extends the verified native conservative turbulence-transport interval through 2.63671875 s and its first limiting finite-background debit. Independent donor-face operators, funded CN/source calculations, joint exponential/ODE moments and scalar feasible-limit roots retain all original physical checks. On the third interval, background mixing falls to 31.55–31.73% of the requested rate while every energy store remains nonnegative. Fifteen actual physical pairs verify the three-interval circulation sensitivity, including three reused baseline pairs. All 208 observations, 90 grouped differences, 48 step allocations, 16 cumulative allocations and the complete reverse contraction pass; the final 150-field checkpoint replays exactly. The original +0.001 circulation change produces 80225.57 J against 80183.10 J predicted, a 0.053% error against 10%. Taylor orders 2.0000–2.0006 exceed 1.8. Twelve half-step pairs also pass all physical checks. At the same horizon, the finer effect is 80756.57 J, a 531.01 J shift or 0.6622% of the frozen prediction, below the original 1% limit. This is a paired screen, not a continuum bound. Exact joint energy moments remain a distinct research time formulation from native explicit advection. The three cycles cost 126.79 guarded seconds at 2869.75 MiB peak, with 30 new native requests and four derivative calls. The [fixed-domain spatial decision](../../benchmarks/results/optimization-continuation/background-joint-transport-spatial-decision-v1.json) now parks spatial interpretation of this two-cell fixture. A nonnegative smooth energy field reproduces the actual 1:5 coarse averages, total initial TKE and exactly empty vertical energy level; a fixed smooth circulation reproduces the original face velocities. Independent roots first reproduce both saved coarse states, operators and work. Under two-to-four-cell refinement, the original useful response falls from 8696.93 J to 3984.27 J, a 54.22% shift of the frozen original prediction against the declared 1% spatial budget. Separate quadrature, direct face fluxes and ODE roots confirm the result while all original physical gates pass. Omitting only turbulent-energy advection leaves 99.9845% of the spatial discrepancy, so that added generator is not its main cause. The two-cell grid represents twice the circulation-mode kinetic energy of the finer grids; the control is not renormalized. Four and eight cells agree on that energy, yet their useful responses differ by 7.82% of the frozen four-cell effect, also above a separately declared 1% reference screen. The eight-cell response is 3672.61 J. All eight new local roots retain the original physical criteria and independent moment checks. The three cycles cost 2.07 guarded seconds at 87.88 MiB peak, with no native model steps or automatic differentiation. Discrete derivative and paired-time successes remain valid in their recorded scopes. This one smooth continuation neither identifies a unique continuum problem nor establishes spatial convergence. The [continuum cap and capped-moment reference](../../benchmarks/results/optimization-continuation/background-capped-transport-decision-v1.json) now rules out further refinement of that fixed continuation under the uncapped law. Its exact initial free-length/cap maximum is 1.0061155, exceeding the original strict limit of 1 at the lowest interface. Independent quadrature and conditional CN reconstruct the saved two- and eight-cell initial-or-mean cap measures. The field, control and criterion are retained. Exact isolated capped energy/work/heat moments agree with independent integration through cap release; the old viscosity-from-mean-energy formula is invalid in that regime. A separate coupled reference integrates energy, viscosity and heat moments with the actual capped/floored constitutive law and saved dissipation flag. It reproduces the earlier eight-cell uncapped root and work, then converges at both original circulation inputs on 32 cells, where the cap is active. All trajectories remain nonnegative, including the initially empty energy cells. The original root, bank, source, mixing-work, inventory and global recovery criteria pass; independent DOP853 and RK45 moment differences are below 5.4e-15. This is a new capped-regime research time formulation, not a passing replacement for the original inactive-cap gate or native TKE time stepping. The first-interval finite effect is 3596.06 J, with no derivative prediction claimed. The three decisions cost 2.89 guarded seconds at 88.52 MiB peak, with two local roots and no native steps or automatic differentiation. The [capped spatial and reference-sensitivity decision](../../benchmarks/results/optimization-continuation/background-capped-spatial-sensitivity-decision-v1.json) now passes the separately declared 32-to-64-cell capped-reference screen. The original useful circulation effect changes from 3596.06 J to 3587.96 J, a 0.2252% shift of the frozen coarse effect against 1%. Independent point-work discrepancies stay below 0.00012 J against a 0.01 J budget, with the original physical criteria retained. This remains a paired screen. An implicit reference sensitivity through the capped moments and coupled mean coefficients then passes the original signed radii, coefficient/work finite-difference tolerances, Taylor threshold and useful-prediction criterion. The +0.001 effect is 3587.96 J against 3585.76 J predicted, a 0.0615% error against 10%; Taylor orders 1.9992–2.0008 exceed 1.8. Advected-tracer changes enter both the CN predictor and its incoming stratification. The failed incomplete reference control chain is retained; the correction reuses the unaffected coefficient Jacobian and saved ordinary states. Scalar root-adjoint agreement is reference evidence, not a native full-state adjoint claim. The three decisions cost 10.34 guarded seconds at 411.02 MiB peak, including failure and repair, with five new local roots and no native model steps or automatic differentiation. The [symmetric spatial and first-limit result](../../benchmarks/results/optimization-continuation/native-symmetric-spatial-first-limit-decision-v1.json), earlier zero-V/meridional linear-EOS records, [zero-forcing quadratic result](../../benchmarks/results/optimization-continuation/quadratic-native-decision-v1.json), [nonlinear refinement](../../benchmarks/results/optimization-continuation/quadratic-refinement-decision-v1.json) and [signed boundary correction](../../benchmarks/results/optimization-continuation/quadratic-surface-decision-v1.json) retain their scopes and original failures. The [heated nonlinear decision](../../benchmarks/results/optimization-continuation/quadratic-heated-decision-v1.json) now verifies the corrected positive-heated quadratic-EOS2 composition through one H. All 163 physical-field differences, independent centered-boundary/conversion/source/CN/funding derivatives and four new physical audits pass at the original signed scales. Predicted/actual useful changes are 2,037.37411/2,038.41777 J, a 0.05123% error below 10%; both Taylor orders exceed 2.0002 against 1.8. A fresh heated-case reverse has 164 finite input cotangents, exact 176-field replay and a 4.71e-11 J contraction discrepancy. Its own finer native response is 2,032.18707 J, a -6.23070 J shift with a separate 0.04 J point allowance, below the frozen 20.37374 J budget. It agrees with the independent reference within 0.00015 J. Uniform time halving at the identical duration gives 2,038.65965 J, a +0.24189 J shift with a separate 0.06 J allowance. Original startup/subsequent momentum phases, complete histories, strict stores, signed-boundary finite enthalpy recovery, pressure, continuity and free surface pass all six finer physical audits. These are paired screens, not continuum bounds. The five decisions cost 220.79 guarded seconds; combined active effort across the continuation gap is not reliably measured. This completes the promised bounded heated investigation. Stop further short-fixture controls and doublings. The [wind-stage energy decision](../../benchmarks/results/optimization-continuation/quadratic-wind-stage-decision-v1.json) now passes that isolated mechanical boundary test. A designed stress of ±123.779 Pa is an amplified component discriminator, not representative ocean forcing. Native resolved wind work agrees with its independent quadratic calculation. Total mechanical residuals stay within 2.28 J against original component bounds above 6269 J. Stored friction credit passes; post-wind recomputation would misassign about 1.583 billion J. Nine component kernels cost 5.18 guarded seconds, with no new root or complete interval. The [coupled wind decision](../../benchmarks/results/optimization-continuation/quadratic-wind-coupled-decision-v1.json) now verifies two original intervals with constant positive designed stress. The first retains accepted friction/source/thermodynamics; wind changes resolved velocity and the second friction transfer. Extra source of 3.17325 billion J funds 3.75532 million J extra mixing and 13.1447 million J dissipation; 3.15635 billion J remains physical TKE. All 128 background columns limit in the second interval with strict nonnegative stores. Independent full physical audits and separate wind/other-momentum/pressure work pass. Three missing intervals cost 38.22 guarded seconds with no AD. This completes the short wind/source composition, without a wind sensitivity or numerical-accuracy claim for that effect. Stop synthetic-fixture extensions. The [saved global demand decision](../../benchmarks/results/optimization-continuation/global-saved-tke-demand-decision-v1.json) identifies a relevant global demand: 99.9385% of retained endpoint negative-energy deficit lies in incoming-stable/nonpositive-TKE cells, where vertical mixing supplies 99.9892% of positive debits. Exact archived source branches, phase, W volumes and original TKE/EKE budgets pass independent reconstruction. Captured credits include surface correction and nonlinear conversion; neither is adopted as a replacement physical supply. The diagnostic costs 0.41 guarded seconds with no ocean steps. It does not establish accumulated cause or a valid initialization. The [actual-column EOS5 energy decision](../../benchmarks/results/optimization-continuation/eos5-column-increment-decision-v1.json) verifies that prescribed floors set both coefficients on all 13,364 qualifying wet nodes. In one actual 14-level EOS5 column, ordinary enthalpy subtraction, rounded endpoints and a quadratic-style centered conversion miss the original 464.88 J bound by 16.87 million, 11,450 and 6,242 J respectively. A separate preserved-increment/high-low-carry and path-integrated conversion mechanism reduces finite-energy error to 0.0056 J; independent buoyancy-work error is 0.000043 J against 0.01 J. All original recovery, inventory and point-work criteria pass for that isolated demand calculation. Three decisions cost 6.00 guarded seconds including a retained missing-dependency failure. No funded rollout, portable native implementation or derivative claim follows. The [actual-column funding decision](../../benchmarks/results/optimization-continuation/eos5-column-funding-decision-v1.json) now verifies that operator-level funding with exact resolved-KE withdrawal and finite EKE debit. The selected common heat-profile fraction is 0.11834% at the 86400 s consumer clock and 5.68023% at 1800 s, with the same 1800 s source. Their factor of 48 follows the fixed-operator coefficient-times-clock identity. Strict stores and all original energy/precision gates pass. Finite source credit is only 0.46757% of full-profile work; granting all captured positive legacy credits, including unadopted correction/conversion, raises the accounting bound to only 4.82349%. Internal redistribution alone cannot supply that full demand under fixed powers. These two decisions cost 4.76 guarded seconds, with no native integration or AD. The [prognostic-column decision](../../benchmarks/results/optimization-continuation/eos5-column-prognostic-decision-v1.json) now verifies one prognostic actual-column EOS5 root with concurrent energy transport/dissipation and explicit clocks. Root residual is 1.23e-15; finite-energy error 0.000019 J and independent point-work error 0.000001 J meet original bounds. Viscosity remains at its floor; a checked frozen-system comparison bounds raw viscosity below 1.8% of activation, so that result does not establish changing friction production. An unchanged positive-energy 170E/54S profile supplies active viscosity, but its bounded solve exhausts 64 conditionals before the original 1e-13 root-iteration criterion. All completed stages remain nonnegative; no active-feedback physical pass follows. Three decisions cost 12.63 guarded seconds. The [active-friction reference decision](../../benchmarks/results/optimization-continuation/eos5-active-feedback-decision-v1.json) now resolves that obstacle. Independent integration exposed mean-viscosity mapping error at floor crossings. Event-resolved propagation of the same law, with certified branches and independent 80-digit checks, reduces relative mapping error to 4.01e-17. The active-profile root converges within 64 completed maps at residual 1.94e-16. Reusing its saved state completes all original physical, moment, bank, finite-energy and point-work checks. Viscosity-excess friction credit is 124.23 million J; global energy residual is -0.000383 J against 464.88 J and work-reference error is 0.000059 J against 0.01 J. Observer and recovery failures are retained; no energy, forcing, criterion or evaluation-cap change was made. Six decisions in this activation cost 36.65 guarded seconds. This is one coupled actual-column reference, not native/global or time-accuracy support. The [native-history decision](../../benchmarks/results/optimization-continuation/eos5-prandtl-history-decision-v1.json) identifies one intermediate native Prandtl branch after carrying generated friction history. The exact added branches match 161 archived-native coefficient cases, with maximum heat-coefficient discrepancy below 2e-19. History-aware events agree with independent 80-digit propagation to 4.08e-17 relative mapping error and retain the zero-history result. The source-limited heat coefficient changes 5.51% at one endpoint depth; this is a constitutive diagnostic, not a new trajectory or temporal error. Three decisions cost 2.49 guarded seconds with no new root, ODE or AD. The [actual-column temporal decision](../../benchmarks/results/optimization-continuation/eos5-column-temporal-decision-v1.json) passes that paired screen with the native histories carried forward. Two 900 s/43200 s halves differ in mixing by 1.95583 billion J, or 0.07319% of initial physical TKE, below the frozen 26.72195 billion J limit. Heat, friction, conversion, finite enthalpy and final TKE also pass. All original physical, bank, root, moment, finite-energy and point-work checks pass independently at both halves. Adapter/cache-selection failures are retained; the converged first root was reused with immutable state/residual checks. The temporal experiment costs 15.74 guarded seconds including failures, within its original 120 s cap. This is a reference paired screen, not a convergence-order, continuum or native capability claim. The [native conditional decision](../../benchmarks/results/optimization-continuation/eos5-native-conditional-decision-v1.json) reproduces the accepted actual-column mixing means with a fully native conditional calculation and original root, independent moment, event, energy-source, conservation and work-precision criteria. A direction through all mean coefficients includes native diffusion, EOS5 stratification, shear, transport and background funding. Its forward and reverse variations pass original finite-difference and Taylor requirements and independent 80-digit variational equations. The reverse mixing-work discrepancy is 0.000195 J against 0.01 J. The [native preparation decision](../../benchmarks/results/optimization-continuation/eos5-native-preparation-decision-v1.json) retains the direct-density-subtraction failure and successful density-path repair. The [finite physical-response decision](../../benchmarks/results/optimization-continuation/eos5-native-finite-response-decision-v1.json) now verifies that local implicit response against four self-consistent physical roots at the original signed trial sizes. Independent physical and precision checks pass, the predicted mixing change has 0.0500% error, and a matched-duration half-step comparison with updated energy stores and generated source history passes its separately frozen response and inherited allocation criteria. This reaches the declared short-column milestone. It provides neither a continuum error bound nor a longer-term or representative global response. The [published response example](../../benchmarks/results/optimization-continuation/eos5-response-package-decision-v1.json) saves that experimental mean solve and explicit incoming-energy response in draft PR910 at fff4a917. Independent-reference and rejection checks pass on both supported JAX runtimes with fallback/compiled column solvers. The [native energy-response decision](../../benchmarks/results/optimization-continuation/eos5-native-energy-response-decision-v1.json) now verifies finite dynamic-enthalpy and nonlinear-conversion observations through that physical mean adjustment. Native forward and complete implicit adjoint responses agree with independent actual-pressure variations; original signed physical prediction and separately specified matched-time energy-response screens pass. All 16 remote checks passed for the energy calculation at c63b288c in draft PR910. The [native zero-start decision](../../benchmarks/results/optimization-continuation/eos5-zero-start-decision-v1.json) now verifies a separate actual fresh column from exactly zero incoming turbulent energy and source history, using unchanged finite sources. An independent bound accounts for the minimum mixing length within the original moment, work and energy-bank criteria; native physical reconstruction and the original mean residual pass. The [fresh-history time and normalization decision](../../benchmarks/results/optimization-continuation/eos5-fresh-history-decision-v1.json) now advances generated history through both physical half-steps, but the declared time screen fails with a 1.79% mixing change against 1%. A diagnostic history-only counterfactual attributes more than 99.99% of that discrepancy to the history update. Independent shear reconstruction identifies normalization by raw viscosity below its physical floor. The separately defined [native physical-floor-history candidate](../../benchmarks/results/optimization-continuation/eos5-physical-floor-history-decision-v1.json) now passes a direct native conditional with actual generated history, independent propagation and interval barriers, original root/source/bank/energy/work checks, and the same paired time-allocation screens. Exact CN/carry lineage preserves pressure references; changed intermediate diagnostics are independently propagated and included in the energy checks. This completes the scoped physical startup/history milestone for the candidate. The [fresh-column circulation prediction](../../benchmarks/results/optimization-continuation/eos5-fresh-circulation-prediction-decision-v1.json) now passes the complete carried forward/reverse calculation, all original signed physical trials, and the 1% matched-time physical mixing-response screen. Finite predictions err by about 0.1% at the larger perturbation and have resolved second-order Taylor remainders. A near-root trial exposed a combined startup/energy acceptance failure; requiring the original energy bound before acceptance repairs it within the existing iteration cap. The scoped prediction milestone is complete for this candidate. The [guarded empty-column solve](../../benchmarks/results/optimization-continuation/eos5-startup-physical-solve-decision-v1.json) is saved at 856a3f6a in draft PR910 and reproduces independently audited signed physical trials on the supported JAX versions. It rejects the saved energy-invalid near-root before acceptance; startup moments are unchanged. Full remote CI is pending. The [active-column candidate response](../../benchmarks/results/optimization-continuation/eos5-active-candidate-decision-v1.json) now verifies the changed law on the previously tested active column. A new physical root, independent full-law trajectories and coupled variational calculations, complete native adjoint, original signed finite predictions, and unchanged frozen matched-time screens pass. The larger prediction errs by about 0.05%. The [explicit friction-history experiment](../../benchmarks/results/optimization-continuation/eos5-floored-history-public-decision-v1.json) is saved at e4bc54fb in draft PR910. Independent actual-column moments, energy variations and an analytic below-floor intermediate-Prandtl branch pass on the supported JAX variants; existing native base/negative outputs remain bitwise unchanged. Full CI passed at e4bc54fb after a forcing-download retry. The [friction-history interpretation](../../benchmarks/results/optimization-continuation/eos5-historical-shear-decision-v1.json) now verifies the preceding shear and its friction source. The current-viscosity estimate is a lagged surrogate, but Prandtl number ten applies throughout the tested interval and makes thermal mixing identical to using the recorded shear. This case therefore cannot distinguish the physical interpretations. The [unclipped physical-column admission](../../benchmarks/results/optimization-continuation/eos5-unclamped-admission-decision-v1.json) identifies an unchanged 98°E/66°S four-level profile and aligns its water state with stored friction. Its first physical step passes the original independent checks and creates causal column history. At the next start, using current viscosity or the reconstructed preceding shear gives different Prandtl numbers, so a physical comparison is now informative. The [physical friction-history comparison](../../benchmarks/results/optimization-continuation/eos5-unclamped-history-comparison-decision-v1.json) now verifies both energy-balanced solutions from that same incoming state: retaining preceding shear reduces mixing work by 13.13%. A research event repair handles the independently confirmed upward crossing of the background-diffusivity threshold. The [matched-time friction-history decision](../../benchmarks/results/optimization-continuation/eos5-unclamped-time-and-prediction-decision-v1.json) finds a 7.26% matched-time miss when the stored power is divided by current viscosity. A controlled replay identifies the midpoint power refresh as the main cause. Carrying preceding shear passes with normally updated history, a 0.11% baseline shift and a 0.30% shift in the signed response to incoming turbulent energy. Full-step finite predictions pass. The conclusion applies to the tested column and clocks. The [differentiation through upward crossings](../../benchmarks/results/optimization-continuation/eos5-upward-crossings-public-decision-v1.json) verifies independent forward and reverse derivatives and saves the crossing repair in draft PR910 at 0c919055, with all 16 remote checks passing. The preceding-shear formulation still needs an embedded step. The [staggered friction and work reconstruction](../../benchmarks/results/optimization-continuation/eos5-staggered-friction-history-decision-v1.json) independently recovers native friction on the actual coastal velocity faces and finds that the stored diagnostic exceeds resolved kinetic work by 6.40% in this column. The [native momentum work handoff](../../benchmarks/results/optimization-continuation/eos5-native-friction-handoff-decision-v1.json) independently verifies that mapped friction credit equals resolved kinetic loss. The archived diagnostic credits 10.19% more across this isolated momentum stage. The [staged mixing with measured friction work](../../benchmarks/results/optimization-continuation/eos5-staged-funded-mixing-decision-v1.json) verifies one staged vertical tracer and turbulence step with finite eddy energy, measured momentum work and separate preceding shear. The [two-interval staged mixing and shared-face admission](../../benchmarks/results/optimization-continuation/eos5-carried-funded-mixing-decision-v1.json) passes both intervals and their combined energy budget. Neighboring columns at 98°E fail the original domain requirements. The [two-column shared-face energy verification](../../benchmarks/results/optimization-continuation/eos5-shared-face-two-interval-decision-v1.json) advances the archived 110°E/114°E pair through two intervals, with both evolving viscosities affecting the shared momentum face. Independent individual and cumulative energy checks pass. The [cross-column prediction and time accuracy](../../benchmarks/results/optimization-continuation/eos5-shared-face-response-decision-v1.json) verifies all four original signed responses at the coarse step. The positive fraction changes by 33.52%, exceeding the 1% matched-time criterion after halving the step. A midpoint replay identifies attenuation of the western viscosity change as the dominant cause of the missing shared friction work. The [causal timing of shared friction work](../../benchmarks/results/optimization-continuation/eos5-shared-face-causal-time-decision-v1.json) finds that averaging viscosity alone corrects work but still misses mixing by 12.46%. Assigning early work from a causal half-step predictor and the remainder later passes the original signed time comparison in the eastern receiver. The [bilateral work and midpoint sensitivity](../../benchmarks/results/optimization-continuation/eos5-shared-causal-bilateral-predictor-decision-v1.json) verifies both columns’ combined energy budget at zero and signed ±0.001, and independently checks the initial-to-midpoint viscosity sensitivity. The [corrected bilateral sensitivity](../../benchmarks/results/optimization-continuation/eos5-shared-causal-scheduled-tangent-decision-v1.json) passes independent momentum, scheduled mixing and original ±0.001 finite checks. The [original finite controls and reusable event stages](../../benchmarks/results/optimization-continuation/eos5-shared-causal-finite-and-reuse-decision-v1.json) pass all original signed finite and Taylor checks through both columns and preserve the phase moments and chained reverse mixing work. The [reusable forward pair and carried energy](../../benchmarks/results/optimization-continuation/eos5-shared-pair-advance-decision-v1.json) reproduces the corrected pair from initial data and verifies a second interval with live carry. The [paired time-refinement decision](../../benchmarks/results/optimization-continuation/eos5-shared-pair-refinement-decision-v1.json) uses independent density work, pressure and turbulence budgets for the two-interval observation. The half-step trajectories pass the physical and observer checks, but the cumulative eastern response is about 30% smaller. Almost the entire work discrepancy arises at the shared momentum face. The [causal quarter work and tracer timing](../../benchmarks/results/optimization-continuation/eos5-shared-pair-quarter-timing-decision-v1.json) recovers the first-interval signed response against that saved finer reference, conserving the same work in four phases. The [within-step viscosity and matched-time mixing](../../benchmarks/results/optimization-continuation/eos5-shared-pair-integrated-viscosity-decision-v1.json) finds an 18% first-interval response miss when the four-phase endpoint-sampled method is applied at both resolutions. Exact within-step viscosity averages remove nearly all of the momentum mismatch in a diagnostic. The prescribed integrated-viscosity replay closes the energy budgets and reduces the mixing discrepancy to 0.37%. The tighter original allowance still fails. The remaining difference is almost entirely in thermal diffusivity; changing the carried shear would leave the clipped Prandtl number unchanged in these states. The [chronological work and paired response](../../benchmarks/results/optimization-continuation/eos5-shared-pair-work-timing-decision-v1.json) passes the original response tests when both clocks use identical mechanical forcing. The more finely integrated work predicted separately at each clock lets the paired tracer replay pass both original limits. The fine replay uses its recomputed carry; the provisional turbulence forecast comes from saved cold-start outputs. The [prospective paired time response](../../benchmarks/results/optimization-continuation/eos5-shared-pair-prospective-response-decision-v1.json) regenerates every forecast from the actual starting or corrected state and passes both original first-interval response limits. The positive perturbation passes the cumulative time limit through both intervals. Independent original-to-final budgets pass at both clocks after reconciling native work against the exact carried velocities. The [native viscosity windows](../../benchmarks/results/optimization-continuation/eos5-native-viscosity-windows-decision-v1.json) reproduce mechanical work through the frozen forecasts and verify conditional forward and reverse directions. The [first carried quarter sensitivity](../../benchmarks/results/optimization-continuation/eos5-shared-pair-first-carried-tangent-decision-v1.json) verifies the opening quarter’s full work, shear, tracer and turbulence tangent. The [three carried forecast sensitivities](../../benchmarks/results/optimization-continuation/eos5-shared-pair-three-lead-tangent-decision-v1.json) verify incoming velocity, tracer and shear variations through the second and third forecast quarters. The complete opening forecast also passes independent derivative checks with the original ordered work and tracer clocks. The [complete first corrected derivative](../../benchmarks/results/optimization-continuation/eos5-shared-pair-first-corrected-tangent-decision-v1.json) verifies the transfer through all eight momentum updates and final heat, salt and turbulence budgets. The [two-interval mixing derivative](../../benchmarks/results/optimization-continuation/eos5-shared-pair-two-interval-tangent-decision-v1.json) carries the positive response through both corrected intervals and agrees with independent density work. The [original negative and centered response](../../benchmarks/results/optimization-continuation/eos5-shared-pair-negative-response-decision-v1.json) passes original time refinement and energy allowances at both horizons and the large-radius centered checks. The [original centered and Taylor tests](../../benchmarks/results/optimization-continuation/eos5-shared-pair-original-controls-decision-v1.json) verify both original small signs and cumulative work through two corrected intervals. The [reusable baseline advance](../../benchmarks/results/optimization-continuation/eos5-prepared-pair-prospective-baseline-decision-v1.json) reproduces the complete two-interval energy and state for zero perturbation. The [reusable signed advance](../../benchmarks/results/optimization-continuation/eos5-prepared-pair-prospective-signed-decision-v2.json) reproduces both large signs with exact live state and independent work and moment checks. The archived representation difference is retained. The [reusable tracer derivative](../../benchmarks/results/optimization-continuation/eos5-prepared-pair-prospective-tracer-tangent-decision-v1.json) reproduces the independently checked eastern tracer variation in the second interval. The [reusable momentum derivative](../../benchmarks/results/optimization-continuation/eos5-prepared-pair-prospective-momentum-tangent-decision-v1.json) reproduces velocity, work and shear with inherited velocities. The [first reusable coupled derivative](../../benchmarks/results/optimization-continuation/eos5-prepared-pair-prospective-coupled-tangent-decision-v1.json) verifies the complete first interval. The [complete reusable two-interval derivative](../../benchmarks/results/optimization-continuation/eos5-prepared-pair-prospective-two-interval-tangent-decision-v1.json) matches independent physical variations over both intervals and the original signed and Taylor tests. The [native insertion and paired eddy work](../../benchmarks/results/optimization-continuation/eos5-embedded-native-boundary-decision-v1.json) verify the actual insertion terms and close the paired transfer at the native clocks. The [forced prospective pair](../../benchmarks/results/optimization-continuation/eos5-embedded-forced-pair-decision-v1.json) closes the original physical budgets with measured surface fluxes, conservative eddy transfer, and shared work for all exterior owners. The [embedded storage check](../../benchmarks/results/optimization-continuation/eos5-embedded-storage-decision-v1.json) locates the first full-step failure in ordinary tracer storage. Retaining both tracer parts recovers the original pressure-energy accuracy in the saved fields. The [compensated embedded step](../../benchmarks/results/optimization-continuation/eos5-embedded-compensated-carry-decision-v1.json) passes the original independent work and pressure-energy checks with both tracer parts in the returned native state. The [second-opening transport](../../benchmarks/results/optimization-continuation/eos5-embedded-second-opening-decision-v1.json) verifies that the small parts must follow native tracer transport and independently checks their pressure energy at fixed momentum and forcing. The [second-opening feedback and surface correction](../../benchmarks/results/optimization-continuation/eos5-embedded-second-feedback-decision-v1.json) closes the measured eddy and turbulence budgets and identifies material surface restoring and momentum feedback. The surface correction fits the existing input precision. The [second prospective physical check](../../benchmarks/results/optimization-continuation/eos5-embedded-second-prospective-decision-v1.json) separately recovers the native pressure and momentum response. The initial second pair is rejected because transport applied after mixing makes one western layer nonpositive. The [second live corrected step](../../benchmarks/results/optimization-continuation/eos5-embedded-second-live-decision-v1.json) maintains positive turbulence and the original independent budgets when the same transport acts during mixing. Two consecutive native baseline steps pass. The [signed eddy precision check](../../benchmarks/results/optimization-continuation/eos5-embedded-signed-eddy-decision-v1.json) preserves the failed original small positive opening. Exact eddy physics closes, while rounding the implicit system already exceeds the work bound. The [first positive corrected step](../../benchmarks/results/optimization-continuation/eos5-embedded-signed-first-live-decision-v1.json) closes the compensated eddy transfer and original physical budgets for one positive native step. The [positive second opening](../../benchmarks/results/optimization-continuation/eos5-embedded-signed-second-opening-decision-v1.json) carries the small tracer parts through transport at measured forcing and verifies the compensated paired eddy debit. The [two positive corrected steps](../../benchmarks/results/optimization-continuation/eos5-embedded-positive-two-step-decision-v1.json) verify both native intervals with resolved positive-control mixing work. The [first negative opening](../../benchmarks/results/optimization-continuation/eos5-embedded-negative-first-opening-decision-v1.json) verifies the negative small control's native sources and compensated eddy debit. The [negative prospective mixing](../../benchmarks/results/optimization-continuation/eos5-embedded-negative-first-pair-decision-v1.json) passes the original independent checks and decreases mixing work in both columns. The [first corrected negative step](../../benchmarks/results/optimization-continuation/eos5-embedded-negative-first-live-decision-v1.json) passes the original independent native budgets and retains the two-part state. The [two negative corrected steps](../../benchmarks/results/optimization-continuation/eos5-embedded-negative-two-step-decision-v1.json) pass both live intervals and reduce mixing work. The [common zero-control mixing](../../benchmarks/results/optimization-continuation/eos5-embedded-common-zero-first-pair-decision-v1.json) reproduces the first-interval baseline work. A host memory reserve stopped the first live replay. The [common compensated two-step baseline](../../benchmarks/results/optimization-continuation/eos5-embedded-common-zero-two-step-decision-v1.json) passes the original physical gates and reproduces both earlier work observations. The [larger positive two-step control](../../benchmarks/results/optimization-continuation/eos5-embedded-common-large-positive-two-step-decision-v1.json) passes the original native physical checks with resolved mixing work in each column and interval. The [larger signed controls](../../benchmarks/results/optimization-continuation/eos5-embedded-common-larger-signed-two-step-decision-v1.json) now pass both native steps and give the larger-scale centered work observations. The [smaller positive step pair](../../benchmarks/results/optimization-continuation/eos5-embedded-common-small-positive-two-step-decision-v1.json) also passes both steps with resolved mixing work against the matched zero control. The [two-step signed work observations](../../benchmarks/results/optimization-continuation/eos5-embedded-common-signed-observations-v1.json) now cover the common zero and both original signed scales with resolved work in both columns. The [native donor direction and work accuracy](../../benchmarks/results/optimization-continuation/eos5-embedded-first-native-direction-decision-v1.json) establish a first-opening eddy supply derivative and rule out reusing the reduced derivative for the embedded response. The [first embedded mixing derivative](../../benchmarks/results/optimization-continuation/eos5-embedded-first-forced-tangent-decision-v1.json) passes both original signed scales and Taylor checks. Holding eddy supply fixed fails. The [native first-step carry](../../benchmarks/results/optimization-continuation/eos5-embedded-first-native-carry-decision-v1.json) independently verifies the explicit turbulence transport derivative at the first rotation. The [first-step inputs to the second opening](../../benchmarks/results/optimization-continuation/eos5-embedded-second-opening-inputs-decision-v1.json) verify exterior turbulence, rotated prognostic fields, density and stratification. Two absolute enthalpy diagnostics miss their baseline reconstruction bound. The [second-opening pressure and tracer directions](../../benchmarks/results/optimization-continuation/eos5-embedded-second-pressure-tracers-decision-v1.json) pass the signed work checks using an independent higher-precision transport replay and retain the binary64 failure. Absolute enthalpy reconstruction alters the original baseline work, with directional change below the work floor. The [original two-step embedded response](../../benchmarks/results/optimization-continuation/eos5-embedded-two-step-response-decision-v1.json) passes original centered response and Taylor criteria for both native intervals and their sum in both columns. The withheld archived state falls outside the verified free-length branch before the native opening. Transfer and physical adoption remain open. All16current-head PR910 checks passed after one forcing-download retry; the original failure is retained. The original native time failure remains negative. A conservative source-rounding bound repair is saved at a5fa19e5 in draft PR910, with all physical outputs preserved; new-head CI is pending. Full-state and broader-control derivatives remain unverified. Representative source/initialization and global preparation remain open. The [numerical continuity repair](../../benchmarks/results/optimization-continuation/continuity-prefix-ci-repair-decision-v1.json) remains in open PR #887 at cc35f539. Its [terminal CI record](../../benchmarks/results/optimization-continuation/continuity-production-ci-v7.json) confirms all 16 checks succeeded, including both JAX runtimes; nothing was merged. Research physics is not deployed. All protected sources, original cases and failures remain preserved. No broader-control, inference, boundary-continuity or adoption claim follows. No prior funding/time, nonlinear or global claim transfers automatically. Ordinary-native Taylor failure and physical adoption remain open. No Taylor threshold, scheme or useful-point admission changes. All-zero/multiple-empty exclusions, original hour failures, tiny-signal precision floors and nonlinear/global limits remain.

The combined cycle costs 142.25 guarded seconds, 1214.87 MiB peak, 1792 new native
steps and ten suboperator evaluations including three JVPs. All original binary64,
finite-trial, physical and transient failures remain. Global/nonlinear adoption,
background-source interpretation and repeated fitting remain open. The next
campaign question is I2's day-172 wind/ice crossing. The [crossing reconstruction](../../benchmarks/results/optimization-continuation/annual-ice-crossing-decision-v1.json)
now identifies the local scalar switch and separately tests a frozen source cap;
its coupled preflight remains open. No rejected original annual continuation or
new wind radius is admitted. Core/V4/V5/V6 and original criteria remain unchanged.





