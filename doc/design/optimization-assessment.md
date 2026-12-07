# Optimization evidence and feasibility assessment

This assessment records feasibility findings, measured costs, and supporting
investigations for the [implementation and research plan](optimization-implementation-plan.md).
The [support status and decision gates](optimization-completion-gates.md) are the
authoritative current summary. The [continuation](optimization-continuation.md)
retains detailed experiment history, and the
[paper evidence index](../paper/veros-experiment-evidence.json) binds the selected
per-cell reports used in the experimental draft.

These are historical measurements on their recorded sources and configurations,
including verified staged completions. They are not a fresh acceptance run of
all current sources. Basin adjustment, periodic statistics, native component
fixtures, and global finite responses retain their separate physical scopes.
The original global acceptance lane remains open.

The plan uses these findings to choose bounded experiments and decide whether
to continue, reformulate, or defer. A completed target miss can conclude an
unchanged scientific experiment while leaving its original check failed. An
unresolved numerical gate remains an unsupported capability. Consult the current
support summary before repeating an investigation or interpreting a resource
stop as an active job.

## What can actually be achieved

A scoped support baseline can report verified capabilities alongside unresolved
research risks. Several original targets are excluded within their specified
families. Their checks remain failed even when the scientific investigation is
complete.

* Local buoyancy forcing enters after the one-step overturning diagnostic's
  tracer dependence. This control/observation pairing has zero immediate
  constraint gradient. More optimizer iterations cannot reach its target.
* In the corrected same-domain local closure dataset, an independently
  reconstructed dual bound for arbitrary nonnegative face diffusivities is
  0.526558, against a required threshold about 0.09999. Increasing the fitted
  law's expressiveness while
  retaining this transport family cannot meet that target.
* The equilibrium observation model's all-candidate information bound limits
  variance reduction to 19.18%, below the required 20%. A different greedy
  search cannot overcome this bound within that local Gaussian model.
* Statistical observation design's all-candidate Gaussian information bound
  limits variance reduction to 17.53%, below the required 20%, even without the
  twelve-observation budget. The source-matched gradient and covariance inverse
  checks pass. Staged completion retains its failed target and all twenty
  original checks, then passes the nonlinear ensemble variance check with all
  64 climates. No extra sensor search within that local model can overcome
  the information bound.
* In the original four-level adjusted-basin geometry coordinates, every allowed
  channel opening rounds to the closed endpoint. Its maximum is 164.87 m,
  while even a relaxed lower bound on half the top layer is 185.20 m. This
  prevents demonstrating an actually open discrete passage in that study
  configuration. It does not prove failure of a transport test that is
  insensitive to the passage, or exclude the global grid.
* The basin geometry objective is signed flow across a whole closed-basin
  section. Native continuity checks show that it measures free-surface storage
  change plus solver defect. Its exact equilibrium and complete periodic means
  vanish, so it cannot demonstrate increased sustained exchange in this setup.
  The global observable and finite transients have different scope. A separate
  saved-grid preflight also finds a `1.52e-4` native-area mismatch under uniform
  spherical refinement; the reference needs an explicit common-measure policy.
  Both measurements are retained in the
  [geometry preflight](../../benchmarks/results/optimization-continuation/geometry-preflight-corrected/products.json).
* Converged equilibrium/seasonal/statistical perturbation searches miss the 10% target.
  This is useful evidence but lacks a global infeasibility certificate.
* Default global startup is not positivity-preserving for TKE/EKE. Both midpoint
  partial cells and the matched full-cell limit develop active negative energies
  on day one. The worst TKE column begins at zero, receives negative net buoyancy
  work, and has zero advective tendency. An independent implicit column solve
  reproduces its negative value within `7e-21`. Finite fields and CFL below one
  do not establish energetic admissibility. The
  [sign audit](../../benchmarks/results/optimization-continuation/global-partial-energy-sign-verification.json)
  preserves the states, source terms, physical volumes and reconstruction. No
  positivity remedy or unique ten-year derivative explanation is established.

Finite trajectory derivatives follow a product of timestep Jacobians. Local
product agreement does not control the accumulated effect of conditioning,
switching branches, or floating-point perturbations. A central difference trades
truncation error against evaluation error divided by perturbation size. The
useful perturbation interval can become too narrow to resolve. The ten-year
discrepancy therefore remains an open numerical limitation. Neither matching
tangents/adjoints nor switching to shadowing establishes the fixed-initial-state
ten-year derivative.

Adjusted derivatives solve an equation involving `I - A`, where `A` is the
adjusted map Jacobian. A small state residual does not establish a resolved
sensitivity or a stable branch. Near-unit, clustered, or nonnormal modes can
make both solves and stability estimation difficult. The refined equilibrium
reference has 76,032 coordinates. A sparse local block plus a rank-at-most-320
pressure coupling gives a verified 20,224-coordinate representation. Its full
computed spectrum has radius `0.9982546811077017`; the dominant values match
independently checked native full-state modes within `1.31e-14`. Omitted-history
and continuity checks support the reduction. The
[combined certificate](../../benchmarks/results/optimization-continuation/fine-spectrum-certificate.json)
retains source archives, matrix hashes, all eigenvalues, and original residuals.
The complete fresh equilibrium closure case verifies native operator agreement
within `2.52e-14`, state residual `9.87e-13`, eigenpair residual below `1.03e-12`,
and sensitivity residual `1.10e-6`. Thirty-five of its thirty-six original checks
pass. Circulation transfer remains a scientific failure, with normalized loss
changing from `0.950000` to `0.949788`. The
[case audit](../../benchmarks/results/optimization-continuation/closure-equilibrium-verification.json)
checks the full evidence chain and rejects eighteen damaged copies without
repeating ocean integrations. Earlier failed inverse and shifted methods remain
in their [method index](../../benchmarks/results/optimization-continuation/fine-stability-methods-verified-index.json).
These results concern the declared basin state and provider; they do not
establish global equilibrium support or a fresh rerun of every recorded case.

Statistical response requires an appropriate invariant distribution and a
validated derivative estimator. The existing expanding-map control demonstrates
that a bounded shadowing solution can omit part of the full response. The
[full-response benchmark](chaotic-response-feasibility.md) now resolves nonzero
analytic density responses missed by bounded shadowing, with independent
forward ensembles at two sampling budgets. Forty checks and ten regressions
pass in seconds without ocean work. This clears a small-system reference gate;
ocean chaos, differentiable statistical response, and affordable estimation
remain unestablished. Geometry has a separate physical restriction: differentiating
within a fixed wet topology does not differentiate the discrete opening of a
channel. A continuous relaxation still needs conservative operators and an
independently evaluated discrete realization.

## Cheap experiments executed in this continuation

The geometry control-map investigation reduces a global derivative failure to
an irregular-width constant-tracer remap counterexample in 4.8 guarded seconds.
The continuous cumulative-primitive correction passes eleven remap and thirty-
five energy/reference/setup tests. Default global AMOC and ACC products then
match finite differences at all three scales, while heat/profile products still
fail. Under the separately declared opt-in nonstable neutral-slope policy, the
one-step global study passes full-vector and scalar finite differences,
checkpoint replay and the adjoint contraction (`4.93e-14` relative error).
That worker takes 170.4 seconds and peaks at 7621 MiB. The
[combined audit](../../benchmarks/results/optimization-continuation/remap-coincident-completion.json)
preserves both policies. It does not establish full geometry or ten-year
acceptance. Keep native default-policy and positivity limitations visible.

The new `benchmarks.ad_demos.triage` command reads saved evidence and takes about
half a second locally. It performs no ocean integrations.

The local closure analysis on the corrected same-domain dataset independently
reproduces its positive-flux bound and solves progressively relaxed column
problems. All losses use the parent training normalization, including its zero halo entries.

| Allowed correction | Best column-fit loss |
| --- | ---: |
| Shared positive T/S face diffusivity | 0.526558 |
| Shared signed T/S face transport | 0.396874 |
| Separate positive T and S face diffusivities | 0.329005 |
| Separate arbitrary signed conservative T and S fluxes | 4.19487e-30 |

Removing positivity alone or allowing separate positive tracer diffusivities
still misses the original target in these relaxed fits. Column conservation
alone does not prevent matching the tendencies. This narrows the modeling
question to the transport restrictions. It does not justify adopting negative
diffusion, establish a stable closure, or predict rollout improvement.

The saved native global derivative series first loses the required two scalar
finite-difference matches at sampled day 1080 for AMOC, after day 960 passes.
For heat, the first loss is at sampled day 1440, after day 1320 passes.
Agreement sometimes recovers, so these are useful investigation windows rather
than causal brackets. The field TKE discrepancy is visible much earlier.

Annual-phase comparisons also expose continuing forward drift. Across the
last recorded year, the phase-zero AMOC changes by -0.29454 Sv and regional
heat by -0.88781 in units of 1e21 J. These sparse records do not support a
stationarity test, but they give no basis for treating the ten-year startup
trajectory as established invariant sampling.

A new [incoming-secant experiment](../../benchmarks/results/optimization-triage/incoming-secant.json)
advances the saved day-1200 baseline and both signed perturbations by one CPU
timestep. It also propagates each incoming secant through the baseline
linearization. At perturbations `1e-5` and `3e-6`, both scalar heat and AMOC
products match the outgoing secants under the existing tolerances. The largest
TKE field relative defect is `2.33e-4`; tracer defects are below `1.31e-6`.
This supports transport of the already accumulated finite perturbations at that
state. It directs investigation toward earlier accumulation and perturbation
scale, without identifying a unique cause or resolving ten-year acceptance.
The guarded experiment took 42.2 seconds and peaked at 2706 MiB, with a
180-second/6500-MiB cap. It reuses saved GPU states and measures their subsequent
CPU timestep, so it does not certify a full CPU/GPU trajectory comparison.

## Cost and execution decisions

The [updated audit](../../benchmarks/results/optimization-triage/assessment-initial-audit-full-response-and-physical-budgets.json)
totals **66.17 guarded worker-hours** at its recorded snapshot, excluding copied
guard budgets and unverified nested summaries. It includes thin guard reports
with matching logs, which the earlier 53.12-hour tally omitted when provenance
was written separately. The increase therefore includes previously uncounted
work as well as subsequent experiments. This is a
sum of worker elapsed times, not project elapsed time, CPU/GPU utilization,
energy, monetary cost, or a complete execution ledger. A redundant unguarded
targeted test run was interrupted after 151.46 reported pytest seconds; it is
indexed separately and excluded from the guarded total. Failed scientific
experiments can be informative; their durations are not automatically waste.
Resource-stopped work, unmodified solver retries, and repeated fits after an
exclusion bound deserve particular scrutiny.

The successful refined-stability route assembles its verified sparse-plus-pressure
operator in 57.4 guarded seconds, resolves and checks eight shift-invert modes
in 19.3 seconds plus native verification, and computes the complete spectrum in
23.3 minutes without additional ocean calls. The independent complete closure
case then takes 15.1 minutes on its recorded shifted reference. Correcting the
physical domain changes the forcing and reference state. Reuse the sparse
assembly and reduction algorithms, and test saved states as warm starts; the
old spectrum cannot certify the corrected operator without fresh checks.
The corrected local and trajectory cases now clear their numerical and
reference gates. Continue with corrected adjusted references before further
closure expressiveness or optimizer searches. Preserve all original scientific thresholds.

The corrected equilibrium candidate clears its original production `1e-12`
state gate after centered density-anomaly evaluation. Primitive tests retain the
original rational EOS and analytic derivatives. Three fresh native evaluations
give `5.1263e-13`; the [state report](../../benchmarks/results/optimization-continuation/aligned-fine-equilibrium-density-root.json)
binds the inputs, alignment, source archive and prototype warm start. A fresh
sparse-plus-pressure assembly and eight full-state eigenpairs pass. The native
arbitrary-RHS inverse residual is `2.14e-10`. The corrected full spectrum
establishes dominant coverage with radius `0.9982547135818121`. The original
case independently clears its fine state, stability and sensitivity gates,
then retains a final Taylor-scale failure. A source-bound continuation reuses
that prefix and fresh coarser probes, completing all 36 numerical/scientific
checks with circulation transfer as the sole failure. Its verifier rejects 36
damaged copies. Earlier nonlinear failures at `1.0864e-12` remain evidence for
the previous quotient-subtraction arithmetic.

The corrected fine seasonal state clears its independent `1e-10` gate. A retained
random Krylov space, refreshed old mode directions and residual expansions
resolve four largest-modulus pairs; fresh native residuals are below `8.64e-6`
against the original `1e-5` gate. The final stage reuses 48 native products and
adds ten basis products. The whole three-stage stability investigation costs
1223.3 guarded seconds, including its initial timeout. The full seasonal program
then independently solves the held-out fine starting state to `3.99e-11`, checks
the requested operator to `6.12e-12` relative error and resolves its sensitivity
to `1.71e-8`. Its circulation loss changes only from `0.900179` to `0.900145`,
failing the original 50% improvement target. These timings do not establish a
matched whole-case speedup over the earlier shifted-domain run.
The finite geometry reference separately clears its eight prepared-local
reference/derivative checks in 158.8 guarded seconds. Its scalar control gradient
uses one streamed JVP per input. Earlier global fine-state checkpoint VJPs
retain two memory-reserve stops; a later process-local GPU allocation clears
one native fine step and three independently checked pullback directions. The complete local geometry case and thirty-day inverse
subsequently pass; the fitted thirty-day grid objective retains its failed
finite-difference gate.

The frozen early midpoint diagnostics add 74.9 guarded seconds. They reproduce
saved primal and tangent states, distinguish transported errors from local
secant defects, and retain the ten-year gate. The completed advection stage
adds 75.1 guarded seconds across native tests and fresh PyOM comparisons;
forty-six guard and inventory regressions also pass.

Energy stratification, conservative energy/history remapping, public full-cell
coupled replay, and allocated partial-cell preflights add 311.1 guarded seconds
including failed fixtures and harness calls. Expanded nonlinear-EOS/neutral/skew
preflights add 191.5 seconds; forty-six guard and inventory regressions pass.
Coupled new-wet/discrete-channel tests and fresh public setup checks subsequently
pass, permitting removal of only the TKE/EKE guards. Source/state/settings
equivalence retains derivative evidence without repeating the expensive adjoint
cases. Those workers, policy tests, and the thirteen-day global primal probe
total 258.7 guarded seconds including the subsecond harness error. A further
16.9-second paired sign probe exposes the retained global energy limitation.
No matrix cell clears.

The audit also indexes ten retained long-window M1 experiments with hashed
reports and recomputed endpoint derivative checks. Donor-form advection,
surface-energy cleanup, altered mixing length, upwind advection, and Prandtl
variants already retain failed ten-year checks. A subsequent donor-form CPU
candidate improves early field products and completes a 120-day small-scale
diagnostic, but supplies no full-horizon remedy. Its 359.1 guarded seconds,
including a timed-out optional PyOM comparison, should have been screened out by
the existing full-horizon evidence before repeating this hypothesis. Production
advection is unchanged. A different device, preparation, or algebraic grouping
does not alone justify another long experiment.

Statistical perturbation completes all sixty-seven original checks on frozen
physical sources after the preserved two-hour stop and an intentional optimizer
handoff. Its continuation lineage verifies. Sixty-five checks pass, including
independent derivative and selected-branch gates. All three feasibility searches
converge near a 5.53% overturning reduction, below the required 10%. The target
and complementarity failures remain; this is not a global infeasibility proof.

The hierarchical reverse-checkpoint pilot subsequently matches an annual basin
pullback's carry and parameter cotangents within `6.48e-16` scaled error. It uses
at most sixty-three stored carries within the same sixty-four-slot budget and
takes 5.55/5.63 seconds against the existing driver's 33.18 seconds. This is a
promising measured pullback saving, with 4112 MiB peak in the full pilot. It is
now integrated for eligible CPU cycle segments, with conservative carry-sized
slots for the reverse tape included in its budget. An annual implicit-gradient
audit reproduces the independent parent heat and event VJPs and current JVPs.
The earlier nonhierarchical compilation stop and the first whole-gradient
5000-MiB stop remain preserved. These timings do not establish a whole-case
speedup.

Several complete adjusted cases cost 30–60 minutes. Equilibrium and seasonal
perturbation cost about 1.6 and 3.1 hours respectively. The preserved native
GPU ten-year diagnostic costs about 14 minutes; a ten-year checkpoint audit
costs about 94 minutes. Repeated full optimizations multiply those costs before
answering the prerequisite question of derivative reliability.

The thirty-day geometry inverse illustrates a cheaper optimizer prerequisite.
Its cold fit spends 558.7 guarded seconds before an inadmissible trial aborts a
stalled search. A 141.0-second diagnostic verifies the Jacobian and constrained
quadratic solver, while ordinary negative-gradient trials reveal a much better
nonlinear starting point. Rejecting invalid geometry before model execution and
using that bounded start lets the inverse stage pass all 17 checks in 530.0
guarded seconds. This is a completed stage rather than a complete geometry case.
Future fits should check admissibility and a few inexpensive ordinary trials
against the local model before committing to repeated optimizer starts.

Use the measured CPU path for the small basin and consider the measured GPU
path for large global experiments when a device is available. Preserve
compilation caches. Allocate checkpoint slots from measured carry size and
available memory, accounting separately for executables and observation
boundaries. The measured 64-slot basin schedule reduces replay substantially.
Operator speedups do not by themselves establish end-to-end solver savings.

Two bounded execution pilots illustrate that distinction. A four-member CPU
batch matches moment arrays but is about ten times slower and fails a strict
complete-state comparison in one dissipation diagnostic. Its experimental
batching code was removed. A scalar compiled sampling loop passes a full-budget
state/moment comparison and measures a 13.6% repeated speedup in one paired run.
Compiling only observations saves 14–16% in three short paired repeats, but its
full-budget first run does not establish a repeatable end-to-end saving. Neither
execution change was adopted. Reusing exact evidence and stopping excluded
scientific trajectories currently provide clearer savings.


## Using these findings

The [plan's execution order](optimization-implementation-plan.md#execution-order-and-dependencies)
sets the next commitments. Its experiment admission rules require a hypothesis,
a discriminating outcome, prior-evidence review, and explicit compute and
stopping budgets. The [current gates](optimization-completion-gates.md#evidence-governing-the-next-decisions)
link the latest derivative, physics, prediction, adjustment, sampling, and
formulation evidence. Use those records before a new experiment; this assessment
preserves the narrower scope and cost of earlier measurements.

Support synthesis can proceed while research gates remain open. Refresh only
affected evidence when an implementation or specification changes. Scientific
pilots require their applicable numerical and physical prerequisites, without
requiring unrelated matrix cells to complete.

## Reproduction

```sh
env/veros-verification/bin/python -m benchmarks.ad_demos.triage \
  --output /tmp/veros-optimization-assessment.json
env/veros-verification/bin/python -m pytest \
  test/ad_triage_test.py test/ad_feasibility_test.py -q
```

The focused tests cover continuation rejection after parent/source changes
or failed checks, output-specific derivative losses and recoveries, seasonal
phase comparisons, analytical closure restrictions, the existing statistical and projection controls, and refusal to promote
resource-stopped or differently configured statistical runs. Individual numerical
workers retain their own source snapshots and verification scope.
