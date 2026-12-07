# M0 optimization baseline

Measurements from 2026-10-12 establish the starting point for the
[optimization implementation plan](optimization-implementation-plan.md).
All 35 ACC smoke cases completed. Four passed and 31 failed, with no execution
errors or timeouts. Twenty-five cases stopped at missing interfaces; six
executing cases failed scientific checks. Original checks and tolerances remain
intact. These results describe numerical fixtures and startup responses.

The [matrix summary](../../benchmarks/results/optimization-m0/smoke/summary.json)
retains every check. The
[dependency checklist](../../benchmarks/results/optimization-m0/dependency-checklist.json)
indexes all 35 cases by missing interfaces, scientific failures, and additional
physical or validation blockers. Per-case reports retain configurations,
source hashes and snapshots, dependency/build metadata, seeds, settings,
timing, and memory evidence.

## Configuration and costs

The serial CPU runs use four logical CPUs of an AMD Ryzen 5 5600, Python 3.14,
JAX/jaxlib 0.11.2, SciPy 1.18.1, float64, native CPU TDMA, and the `scipy_jax`
pressure solver. ACC uses 8 × 8 × 15 cells and 600-second timesteps. Local cases
prepare for 12 steps, then differentiate one step at four forcing phases.
Trajectory smoke cases start without preparation and span six steps, or one hour.
The withheld trajectory doubles that length and changes forcing phase.

Elapsed times include cold-process setup and compilation. The complete first
matrix traversal peaked at 3476 MiB of sampled process-tree RSS. The
[resource record](../../benchmarks/results/optimization-m0/matrix-resource-budget.json)
retains the 5500 MiB process-tree limit, 3000 MiB available-memory reserve,
600-second per-case timeout, and CPU affinity. The worker RSS measurements below
include its compilation and differentiation high-water mark.

| Executing case | Smoke result | Seconds | Peak RSS, MiB | Scientific failure |
| --- | --- | ---: | ---: | --- |
| `sensitivity_local` | passed | 49.9 | 2026 | None |
| `sensitivity_trajectory` | passed | 128.5 | 3235 | None |
| `estimation_local` | failed | 73.4 | 1984 | Recovery; withheld transport |
| `estimation_trajectory` | failed | 131.7 | 3222 | Recovery; withheld transport |
| `calibration_local` | passed | 71.1 | 2035 | None |
| `calibration_trajectory` | failed | 133.6 | 3215 | Training, withheld response, recovery |
| `perturbation_local` | failed | 63.7 | 2066 | Overturning target |
| `perturbation_trajectory` | failed | 142.8 | 3282 | Target, stationarity, complementarity |
| `observation_local` | failed | 56.0 | 2061 | Resolved future-transport variance |
| `observation_trajectory` | passed | 132.1 | 3473 | None |

The remaining 25 cases terminate at their API gates in roughly one second each.
The [reused-evidence index](../../benchmarks/results/optimization-m0/reused-verification.json)
records fingerprints for existing
[CPU, GPU, and MPI verification](compiled-compatibility-validation.md) and the
neutral-slope investigations. Their small-grid and short-horizon limits continue
to apply. The new global experiments use CPU execution.

## Inverse failures

The [supporting investigations](../../benchmarks/results/optimization-m0/diagnosis/summary.json)
keep training observations, residual normalization, prior, and the unit control
ball fixed across starts. They compare the existing 24-step optimizer with
96-step runs from zero, a seeded perturbation, and the known synthetic truth.
M0 adds diagnostic metadata without replacing the optimizer or response APIs.

**Local estimation.** The 24-step optimizer exhausts its budget with loss
0.009404 and projected gradient norm 0.06635. A 96-step zero-start run lowers
loss to 0.004114, but observable recovery error remains 0.686, above 0.15.
The truth is admissible and has loss 0.0003293. Starting there retains exact
recovery but exhausts backtracking with a nonzero gradient. This supplies
evidence for stopping and poor scaling. The observation Jacobian has numerical
rank eight, with singular values ranging from 105.94 to 0.0001544. Numerical
resolution alone does not imply useful information at the specified errors.

**Trajectory estimation.** Both zero-start budgets stop at loss 0.0004712 and
observable error 0.695. The truth-start run attains the lower loss 0.0003293 and
exact recovery. The baseline Jacobian has numerical rank seven, but only two
singular values exceed one in observation-error units. Short-window forcing
combinations remain weakly informed. These same-model twins have an admissible
truth with zero observation residual. Scaling and convergence therefore need
attention before failed recovery is interpreted as an identifiability result.

**Trajectory calibration.** Zero-start runs stop at loss 0.0001480 regardless of
the 24/96 budget. Random and truth starts reach approximately 0.00004124, so
increased budget alone does not explore the better basin. Observable recovery
still fails. At the baseline, singular values are 6.294e-5, 7.899e-7, and
3.750e-15, giving numerical rank one under the existing cutoff. Fits from the
better starts retain vertical-mixing controls near 0.254 but shrink wind from
its truth value 0.4 to about 0.031. The observation scaling and prior expose a
tradeoff. These local measurements do not certify global nonidentifiability.

**Prepared local calibration.** Its scientific checks pass. Its optimizer still
reaches the 24-step budget with projected gradient norm 0.0009793. A 96-step
zero-start run reduces observable error from 0.139 to 0.062. One isopycnal
combination is numerically null in this fixture. Scientific success, solver
stopping, and local information strength remain separate report entries.

## Perturbation and observation failures

**Local overturning.** The buoyancy-control gradient is exactly zero. All 16
sampled unit-norm controls give the same negative slack, -0.018855 Sv. Three
bounded feasibility searches also leave it unchanged. Momentum and the GM
transport response use the tracer state before new surface tracer forcing is
applied in the timestep. The measurements and ordering explain the failure
for this one-step control family. They do not determine ten-year feasibility.

**Trajectory overturning.** Baseline transport is 0.044672 Sv and the target
is 0.040204 Sv. The original minimum-cost solve returns an inadmissible iterate
and fails its scientific checks. Independent bounded searches from three starts
converge near unit norm, but their best slack remains approximately
-0.00445764 Sv. Linearized best slack is -0.00445758 Sv; all sampled controls
also miss the target. This supports a very weak one-hour response within the
stated budget. The searches do not certify global infeasibility, and the smoke
window does not answer the ten-year research question.

**Local observation design.** Predicted prior future-transport variance is
1.972e-14 Sv², below the required 1e-10 floor. Selected observations reduce
it to 5.149e-18 Sv². Using every candidate gives 1.770e-18 Sv², about 8.97e-5 of
the prior variance. The failed check concerns the unresolved target variance
floor, despite strong relative reduction. The all-candidate comparison supports
this diagnosis without changing the original check or establishing long-window
predictive information.

## Global finite-window baseline

Global runs retain the 90 × 40 × 15 setup and one-day tracer timestep.
Both forcing assets pass their configured MD5 checks; reports also retain SHA256
hashes. Objectives are North Atlantic upper-1000-m heat content in units of
1e21 J and depth-coordinate overturning at 26°N in Sv. The joint direction spans
balanced initial temperature, mean heat flux, mean wind stress, and log-scaled
isopycnal/vertical mixing. Preparation is held fixed during differentiation.

The [default-physics profiles](../../benchmarks/results/optimization-m0/global-default/summary.json)
measure 1-, 7-, and 30-day responses from the stock state and repeat the 30-day
window after 30 preparation days. Five forward traversals per two-scale
experiment include the baseline and two central-difference pairs. Cold-process
totals are about 21–27 seconds without preparation and 35 seconds with
preparation; sampled process peaks are approximately 1760–2240 MiB.

| Response days | Preparation days | Heat directional FD, 1e-3 / 1e-4 | Overturning directional FD, 1e-3 / 1e-4 |
| ---: | ---: | ---: | ---: |
| 1 | 0 | 14.544460 / 14.544460 | -0.03002297 / -0.03002304 |
| 7 | 0 | 14.321137 / 14.320985 | -0.37254897 / -0.37257678 |
| 30 | 0 | 13.083161 / 13.083469 | -2.26189685 / -2.29908679 |
| 30 | 30 | 13.236724 / 13.236778 | -1.79855101 / -1.79851757 |

Cold-start overturning changes sign between days one and seven. Preparation
changes the 30-day response materially. These startup observations supply no
adjusted-state convergence or branch-stability evidence.

The one-day cold-start initial-temperature tangent is 2.832e12, compared with
finite differences of 107.524. Forcing and parameter directions agree with
finite differences for the same heat objective. The joint cold-start tangent
is 3.819e11 versus finite differences of 14.54446. After 30 preparation days,
one-day joint tangents agree with both finite-difference scales for heat and
transport. The measured scope is directional tangent/FD consistency for those
specified objectives, controls, and starting states.

The [neutral-control experiments](../../benchmarks/results/optimization-m0/neutral-controls/summary.json)
reuse existing surface and nonstable-slope policies within fresh processes.
The surface control leaves the one-day failure unchanged; the nonstable control
restores a joint heat tangent of 14.54446. This implicates nonstable interior
stencils documented in the [unstable-column investigation](tke-gradient-investigation.md).
The stock state has 465 negative wet stratification faces; the prepared state
has 673. Their presence alone is insufficient to predict derivative failure.
No mixing policy is adopted. These objective checks do not supply forward-budget
or circulation validation of a policy change.

Cold 30-day transport differences disagree at 1e-3 and 1e-4. Finer perturbations,
1e-5 and 1e-6, resolve a plateau near -2.29890. The default tangent is 3.328e10.
The nonstable control gives -2.2988955 and agrees at the three smaller scales,
while the original 1e-3 check still fails. Coarse-scale disagreement and the
default-policy derivative failure remain recorded separately.

The global checkpoint experiment stops during its checkpoint call at the available-
memory reserve, with sampled process-tree RSS of 4346 MiB. Its scalar objective
and control-map pullback use the existing checkpoint API directly; M0 does not
connect that API to the matrix adapter. The current resource budget has no
completed global adjoint measurement. Annual and ten-year matrix derivative
costs remain unmeasured.

The [profile index](../../benchmarks/results/optimization-m0/profile-index.json) accounts for all 30 global attempts, including numerical failures, setup errors, and the resource stop.

## Dependencies beyond missing interfaces

The eight absent contracts gate 25 cases. The checklist preserves those gates
and records the following additional requirements:

- Equilibrium and seasonal cases need scaled prognostic residuals, multistep
  histories, conservation/gauge constraints, stability, sensitivity residuals,
  and starting-state/branch independence. None has measured ocean convergence.
- Closure cases need independent refined-model tendencies and projected rollout
  references, a conservative hook, and tracer/energy budget validation.
- Geometry cases retain incompatible partial-cell physics. Actual settings
  checks reject TKE, neutral/skew mixing, energy conservation, and horizontal
  friction for default ACC; global default also rejects EKE. Fixed mixing still
  leaves neutral/skew mixing, energy conservation, and horizontal friction
  unsupported in both setups. Remapping and discrete-realization validation
  remain additional dependencies.
- Statistical cases need a justified invariant-response estimator and independent
  convergence, sampling-error, and ensemble derivative evidence.
- Finite-trajectory cases still use direct AD. Checkpoint response adapters,
  intended-physics derivative scope, and scientific-window resource evidence
  are M1 dependencies.

The [global fixed-mixing attempts](../../benchmarks/results/optimization-m0/global-fixed/summary.json)
fail during setup because `GlobalFourDegreeSetup.set_forcing_kernel` reads
`forc_tke_surface` when TKE is disabled. This configuration implementation
blocker precedes optimization and derivative validation at every attempted
horizon. It requires a setup fix before interpreting a fixed-physics global
comparison.

## Reproduction and verification

The [demo README](../../benchmarks/ad_demos/README.md#m0-baseline-investigations)
describes opt-in profile, diagnosis, and checklist commands. Use separate
processes for checkpoint, tangent, and forward products where compilation peaks
require it. Reports retain resource stops and partial checks. A `measured`
investigation can contain failed numerical checks; it is not an acceptance pass.

Harness verification covers unchanged optimizer updates, stopping diagnostics,
all-cell dependency coverage, timeout/stale-report handling, source snapshot
integrity, and an understood stable recurrence through checkpoint, tangent,
and finite-difference products. Existing demo and matrix contract tests remain
separate from expensive physical acceptance. Source snapshots identify each
measurement's implementation, including diagnostic controls.

The final harness run passed all 27 tests in `ad_baseline_test.py`,
`ad_demo_test.py`, and `ad_matrix_test.py` with the JAX backend. Formatting,
Flake8, Python compilation, whitespace checks, and artifact integrity checks
also pass. The artifact manifest fingerprints retained JSON, source archives,
forcing assets, and logs. Failed scientific and numerical checks remain in
those artifacts.

Download or inspect the
[artifact manifest](../../benchmarks/results/optimization-m0/artifact-manifest.json),
[verification record](../../benchmarks/results/optimization-m0/verification.json),
[forcing assets](../../benchmarks/results/optimization-m0/forcing-assets.zip), and
[logs](../../benchmarks/results/optimization-m0/logs.tar.gz).
