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

### Global adjustment and sampling

[Steady-map preparation](../../benchmarks/results/optimization-continuation/global-equilibrium-forward-preparation-deterministic-gpu/result.json)
reduces the state residual from `13.8350` to `0.418631`, above the archived root
threshold below `1e-12`. Negative TKE persists. Subsequent
[native and polynomial linear trials](../../benchmarks/results/optimization-continuation/global-equilibrium-prepared-linear-gpu/result.json)
reach residuals `0.117523` and `0.152919`, both above Newton admission `0.1`.
[Independent reconstruction](../../benchmarks/results/optimization-continuation/prepared-linear-verification.json)
confirms those values and distinguishes the root threshold from its tolerance
parameter. No accepted root, stable branch, or global implicit sensitivity follows.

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

Defer unchanged grid fitting pending a discriminating explanation of
the finite-response failure. These separate-model results promote no original
matrix classification and establish no continuum accuracy.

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


### Native finite-bank research formulation

The [actual native multilevel primal study](../../benchmarks/results/optimization-continuation/native-finite-energy-primal-v1-verification.json)
passes20 research steps, including16 consecutive funded steps, an active flux limit,
resolved shear and conservative two-column W transport. Independent dense solves,
actual potential/kinetic energy increments, positive heat ledgers and per-W bank
balances pass. Its original unfunded native control retains negative TKE.
Physical new-gradient shear funds the bank; backward-Euler numerical damping is
a separate heat ledger. The historical native work diagnostic contains twice
that damping and cannot be credited unchanged. This research policy is restricted
to a flat four-layer linear-EOS tile without background mixing or external work.
Native root/transport products, active-boundary and temporal checks remain
required before broader claims, with no production or global adoption.

The [independent saved-product reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-derivatives-v1-saved-verification.json)
verifies three native JVPs, complete VJP and36 FDgroups in a strictly limited,
shear-driven, transporting tile. All14 saved physical endpoints pass native
systems and energy balances. Unique active-interface gaps exceed 0.0994 of the
bank scale and positive logfactor slopes exceed 0.99998 across the tested pairs.
The exact-zero endpoint is physical and finite; only four reported 0/0 ratios
are undefined. Its failed driver is preserved. The missing near-zero endpoint
and active-boundary/temporal stages remain, with no derivative claimed at a kink.


The [saved passage transport decomposition](../../benchmarks/results/optimization-continuation/passage-smooth-transport-diagnosis.json)
finds matching whole-cell apertures and no paired-flux loss under conservative
y aggregation. Depth-uniform storage contributes algebraically 34.03% of the
smooth paired-flux difference, while 84.49% of weighted velocity disagreement
lies in vertical shear. Removing each column mean still leaves 15.69% shear
transport mismatch. Thus neither aperture mismatch nor storage alone explains
the retained 23.72% refinement failure. This is a diagnostic decomposition,
not a causal intervention; terminal hydrostatic/advection reconstruction is next.


The [native annual salinity-advection trial](../../benchmarks/results/optimization-continuation/annual-salt-advection-verification.json)
retains all172original inputs, exact tangent-primal observations and agreement
with the old wind product. Nevertheless the weak first North Atlantic groups
fail at both3e-6and1e-6, with no convection or ice-mask changes. Better sampled
source arithmetic is insufficient for the full response. Close this stand-alone
candidate without scale, prior or noise tuning; no fit or adoption follows.

The [saved grid-input diagnosis](../../benchmarks/results/optimization-continuation/fixed-grid-saved-activity-diagnosis-v2.json)
finds no exactly-zero Nsqr among785340owned wet internal interface-steps. This
excludes exact input-convection ties in those saved samples, not neutral slope
branches computed from separate EOS/gradient quadrature. The original and
frozen-convection failures remain. An initial whole-manifest equality assertion
fails before array analysis; the corrected version verifies all139original
hashes and records only later-added benchmark-helper manifest entries.

The [independent passage terminal force reconstruction](../../benchmarks/results/optimization-continuation/passage-terminal-force-partition-v2.json)
reproduces hydrostatic/advection histories and complete AB, mixing and surface
pressure increments to below6e-19m/s². In the smooth case, hydrostatic differences
project103.65% onto the shear-acceleration difference, with advection−3.54% and
small compensating mixing. These are signed projections, not additive norm
fractions. The sharp case has a different balance. This narrows the density
feedback investigation without changing the failed spatial gate or proving
whole-trajectory causality.


The [missing native near-zero endpoint](../../benchmarks/results/optimization-continuation/native-finite-energy-corner-v1-verification.json)
passes positivity, independent roots and per-W balance (relative residual
1.95e-16). Its0.038Jmixing work is smaller than the inherited590.6Jbulk-state
recovery bound, so it does not establish relative PE/KE accuracy at that scale.
The exact-zero projection failure remains preserved. [Saved coefficient rates](../../benchmarks/results/optimization-continuation/native-finite-energy-timescales-v1.json)
give damping times129–158s and one-hourdtγ≈27.93. Closed budgets and positivity
therefore leave temporal adequacy unresolved. A frozen initial-rate rule selects
14.0625/7.03125/3.515625s over one hour. Its1792native evaluations need a measured,
reusable64step cost pilot before full campaign admission. No global adoption follows.
