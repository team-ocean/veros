# M1 finite response implementation and verification

This report preserves stage-specific measurements and pending work at those
stages. Use the [support status](optimization-completion-gates.md) for current
gates and the [plan](optimization-implementation-plan.md) for execution priorities.

The shared W-grid transport now uses the half-cell surface energy quadrature
and occupied horizontal faces. Native constant-field and TKE/EKE tests verify
the correction. A source-isolated global four-day pilot still triggers the
early TKE field diagnostic; it supplies no full-horizon derivative remedy.
See the [combined verification](../../benchmarks/results/optimization-continuation/wgrid-transport-current-completion.json).
The subsequent
[midpoint audit](../../benchmarks/results/optimization-continuation/wgrid-midpoint-verification.json)
reproduces the saved corrected trajectory and isolates strong propagation of
already accumulated early TKE errors. One day-two signed pair crosses zero at
about `1e-23` while its accumulated control tangent there is zero. Direct local
perturbations along that tangent agree at three scales without TKE sign
crossings. This is consistent with amplification of tiny numerical differences;
it neither identifies a unique ten-year cause nor establishes a remedy.
The change affects full-cell turbulence advection, so the older global case
measurements below retain their recorded source versions. They are not a new
current-source acceptance batch.

M1 verification is in progress. The global scientific windows and forward-policy
comparisons remain acceptance gates. The implementation and supporting results
below do not by themselves establish milestone completion.

## Finite response execution

The ten local and trajectory matrix cells now use the existing host checkpoint
driver. Each observation boundary supplies a final-carry cotangent, which is
propagated backward through its segment. Runtime-parameter gradients accumulate
across segments, and the control transform pulls both state and parameter
cotangents back to physical controls. Terminal objectives remain available and
compose with prescribed cotangents.

JVPs stream through the same numerical timestep. Local responses process four
independent forcing phases sequentially. Trajectory responses retain three
observation boundaries. Checkpoint slots default to four RAM slots and no disk
slots. Reports also account for boundary carries, replay steps, executable
memory, and product-switch cache releases. Boundary carries and executables are
additional to checkpoint storage.

Finite and adjusted objective audits retain every derivative check and stop
dependent work if any numerical check fails. Scientific target failures remain
recorded separately. Twelve regression checks verify this behavior and the
existing response contracts. The fresh GPU ten-year perturbation audit fails
finite differences: its directional adjoint is `-12.2167`, while the two smallest
central differences are `-4.10237` and `-3.97527`. Its dependent optimization was
stopped with the report and log retained. This numerical discrepancy remains
an acceptance gate.

Small-control Jacobians linearize the public compiled timestep and map their
tangent columns through it. Numerical primitives are called separately for each
column. The tangent workspace grows with control count, independently of
horizon. Individual JVPs remain available for matrix-free analysis. Recurrence
and native default/fixed-mixing ocean tests match direct AD. The annual global
benchmark passes canonical primal, individual-JVP, and checkpoint-adjoint
comparisons for all eight initial-state and forcing controls and 64 observations
at three boundaries. The primal follows the ordinary prepared timestep while
the grouped tangent uses its numerical linearization.

In the preserved benchmark, two grouped calls take 480.1 and 465.2 seconds. Their mean of 472.6 seconds is
24.8% below the preserved individual-JVP reference of 628.6 seconds, with a
sampled process-tree peak of 5538 MiB. The reference has matching numerical
source, runtime, and configuration provenance. This measures the annual global
Jacobian workload; it does not establish the same gain for other control counts
or horizons. The
[benchmark report](../../benchmarks/results/optimization-m1/jacobian-products/jacobian.json)
preserves the comparisons and timings.
That timing benchmark predates the projected surface-forcing controls and does
not measure the current implementation's performance.

The [current GPU production audit](../../benchmarks/results/optimization-m1/completion-verification/production-public-step-jacobian.json)
validates the grouped Jacobian for all eight controls after 360 days of native
preparation and a subsequent 360-day response. Its largest difference from the
independent streamed columns is `8.88e-16`; the adjoint comparison's relative
error is `9.67e-8`. The ordinary observations match the preserved reference.
The public compiled wrapper is part of the numerical product contract. A
preserved [direct-step audit](../../benchmarks/results/optimization-m1/completion-verification/jacobian.json)
records a 3.44% Jacobian discrepancy when that wrapper is bypassed.

At a partially fitted trial point, the
[wrapper comparison](../../benchmarks/results/optimization-m1/completion-verification/public-step-fit-jacobian.json)
also restores agreement with independent columns and the adjoint. Finite
differences at seven scales from `1e-4` to `1e-8` still do not resolve the scalar
directional derivative there. Product consistency and finite-difference
reliability are separate checks; this trial-point limitation remains recorded.

Large global runs release alternate AD executables when switching between
tangent and adjoint products. Persistent JAX compilation caching reduces the
cost of rebuilding those executables. All measured runs use per-step JIT with
host orchestration.

The experimental positive-energy diffusion model completes a staged ten-year
streamed-tangent/forward-difference diagnostic after fresh preparation. Both
retained scales pass terminal heat and overturning gates at day 3600; full
endpoint field relative errors remain below `9.19e-4`. A separate checkpoint
adjoint passes all 25 checks for the average heat observation at response days
1200/2400/3600, with exact canonical replay. That auxiliary functional differs
from the matrix trajectory objective, which selects only the terminal
observation. Its gradient does not certify the terminal case gradient. The
[scope audit](../../benchmarks/results/optimization-continuation/terminal-objective-scope-audit.json)
binds this distinction to the actual `mean_feature` implementation.

The discretization is available through `enable_tke_positive_diffusion` and the
research runners' explicit `--tke-policy positive_diffusion` option. Independent
NumPy/JAX kernel checks and one/two/four-rank products pass. The complete public
GPU timestep exactly matches all saved prototype primal fields and recorded
transpose contractions; its field finite differences pass at two scales.
Fresh public preparation and annual integration reproduce every saved production
field with the default setting and every candidate field with the option enabled.
Full ordinary NumPy/JAX timestep parity and small one/two-rank compiled ocean
and checkpoint tests also pass. These checks preserve recorded scope; they do
not complete the public ten-year matrix program or establish full TKE positivity.
The public [terminal-objective preflight](../../benchmarks/results/optimization-continuation/public-tke-terminal-objective/result.json)
now passes the full 3600-step response with the original four forcing controls.
Both retained complete forcing pairs match terminal heat and overturning
products. The direct terminal loss gradient is
`[-36.76157508, -4.54991367, 2.45378458, 4.28219099]`; its directional contraction
`-3.901844909` agrees with the streamed `-3.901844425` to `1.24e-7` relative.
Every terminal carry field replays exactly. The checkpoint solve takes 732.2
seconds with 84 RAM slots and 7116 recomputed steps; the complete tangent,
forcing-pair and reverse worker takes 1323.8 guarded seconds at 9181 MiB peak.
The separate
[original scale audit](../../benchmarks/results/optimization-continuation/public-tke-terminal-scale-audit/result.json)
now passes all five checks with eleven scales retained. None of the nine default
scales matches; the two additional complete pairs do. Taylor orders include
1.841 and 2.060 near the resolved range. The fresh nine-pair portion costs
1363.9 guarded seconds at 1170 MiB, reusing the verified gradient, tangent and
fine pairs without another AD trajectory.

The [first original heat iteration](../../benchmarks/results/optimization-continuation/public-tke-terminal-heat-first-step/result.json)
then passes all eleven improvement and budget checks using that gradient.
Terminal heat increases by 35.6585 normalized units at forcing norm one.
Overturning is 12.0251 Sv, about 9.47% below baseline and short of the separate
10% constraint target. The stage costs 98.8 guarded seconds at 1269 MiB.
The [accepted-point adjoint](../../benchmarks/results/optimization-continuation/public-tke-terminal-accepted-point-adjoint/result.json)
subsequently passes independent tangent agreement at `5.9e-8` relative and exact
all-field replay. Its selected-scale check retains the failed `1e-7` pair; the
`3e-8` and additional `1e-8` pairs resolve the plateau. The necessary reverse
solve also saves finite physical initial-state and parameter cotangents.
The [second original heat iteration](../../benchmarks/results/optimization-continuation/public-tke-terminal-heat-second-step/result.json)
is accepted and passes all eleven improvement/budget checks. The original loss
history is now `[0, -35.65851827, -35.88294006]`; six heat iterations remain.

The [terminal overturning audit](../../benchmarks/results/optimization-continuation/public-tke-terminal-overturning-audit/result.json)
passes its public checkpoint/tangent/replay checks and all five original
numerical checks. It reuses the retained heat-audit trajectories, adding one
intermediate-scale pair to resolve Taylor convergence. Initial-state
optimization, constrained optimization and physical-policy validation remain.
The [continuation record](optimization-continuation.md) retains the auxiliary
probes separately.

The [initial-control preflight](../../benchmarks/results/optimization-continuation/public-tke-terminal-initial-jacobian/result.json)
passes all eighteen required checks over 3600 steps. The public two-column
Jacobian gives initial heat-loss gradient `[-3.16727873, -8.31127818]`. Its AMOC
components match the saved independent zero-point checkpoint adjoint, canonical
states match every field, and its heat product agrees with a separately streamed
tangent and two complete finite-difference pairs. Terminal initial-control AMOC
finite differences miss their diagnostic tolerance at both small scales; these
are retained and do not certify that additional observation. The grouped
Jacobian takes 473.0 seconds; the complete worker takes 1082.5 guarded seconds at
2800 MiB. The [original initial-heat scale audit](../../benchmarks/results/optimization-continuation/public-tke-terminal-initial-scale-audit/result.json)
subsequently passes all five checks in 1401.4 guarded seconds at 1178 MiB.
All nine original scales remain; `1e-5`, `3e-6` and `1e-6` resolve the derivative,
and the smallest adjacent pair gives Taylor order 1.928. Additional fine pairs
are unnecessary for this family. Its original eight-step optimization remains.

The original SLSQP feasibility step reaches 9.77% overturning reduction but
misses the 10% target by `0.03114` Sv. One separate
[radial feasibility witness](../../benchmarks/results/optimization-continuation/public-tke-terminal-constraint-radial-witness/result.json)
scales that control by `1.05` and reaches 11.92125 Sv, a 10.2477% reduction,
with norm `0.28205` inside radius one. All eleven physical and budget checks
pass. The first trial costs 103.6 guarded seconds and the witness 97.2 seconds,
without another adjoint. This establishes nonlinear feasibility on the tested
positive-diffusion TKE configuration. It is not an optimizer step or a
minimum-cost/KKT certificate; the original constrained program remains open.

The [retained-state budget audit](../../benchmarks/results/optimization-continuation/public-tke-long-budget-validation.json)
closes twelve TKE/EKE source-minus-sink checks through day 3600, including both
accepted heat controls and the feasible AMOC witness. The largest relative
residual is `9.7e-14`, with no new ocean steps. Signed TKE remains negative over
63.8% of weighted volume at the baseline ten-year endpoint. The
[matched current-source forward comparison](../../benchmarks/results/optimization-continuation/public-tke-ten-year-forward-comparison-current/result.json)
adds one ordinary default-policy trajectory, using the same native settings
except the diffusion flag and matching policy-specific preparation. At day
3600, optional-policy heat differs by `-0.00490%` and AMOC by `-0.11705%`.
Temperature's volume-weighted RMS difference is `0.00482` degrees with maximum
wet difference `0.372` degrees. Both policies' sampled turbulence budgets close;
negative TKE persists in both. The 99.3-second comparison measures physical
changes without defining a climate-equivalence tolerance or adopting the policy.

The explicit terminal-feature factory compares validated direct and segmented
forward/replay counts. Four RAM slots favor segmentation; the verified 84-slot
configuration favors a single traversal. This preserves the cheaper modeled
route at the default budget without changing the objectives. Its
[regression batch](../../benchmarks/results/optimization-continuation/terminal-feature-schedule-regressions/result.json)
passes 129 finite-response, native-ocean, matrix and evidence checks in 249.9
guarded seconds at 3632 MiB peak. Native terminal products match direct AD for
default, positive-diffusion and fixed mixing. Held-out recurrence tests verify
state and runtime-parameter pullbacks and RAM/disk replay, and reject a separate
primal traversal during reverse evaluation. A
[source audit](../../benchmarks/results/optimization-continuation/terminal-feature-schedule-source-compatibility.json)
confirms that the original objective dispatch is the only case-program change;
its numerical and scientific checks are unchanged. This does not complete the
global optimization program.

Programmatic response configurations may supply `gradient_finer_scales` for a
diagnosed branch radius narrower than the ordinary sweep. The original samples,
tolerances, Taylor criterion and two-matching-scale requirement remain. Extra
pairs run only when an existing numerical gate fails. Tests verify that narrow
branches can resolve and that consistently wrong AD is still rejected.

## Inverse and uncertainty tools

Scaled Gauss-Newton uses whitened observation residuals, optional physical
control priors, an admissible control-norm ball, and Armijo backtracking. Dense
small-control and matrix-free JVP/VJP variants share the analysis interface.
The latter uses LSMR with column-norm scaling. The dense solve uses the scaled
residual matrix directly. Matrix cases try up to three starts,
and record projected-gradient stopping, objective components, numerical rank, observation
strength, weak combinations, and predictive covariance.
For unregularized exact synthetic observations, an explicit loss tolerance of
`1e-14` certifies proximity to the nonnegative objective's global lower bound.
This is a solver stopping criterion and ends further starts. Other problems
retain projected-gradient stopping.

The constrained solver minimizes squared target violation, trying up to three
starts until a feasible control is found, before minimizing physical control
cost. Reports preserve slack, stationarity,
complementarity, controls, and unsuccessful searches. A missed target is not a
global infeasibility certificate.

Observation selection supports correlated errors and measurement costs. Its
validation retains future transport as the target, a local Gaussian covariance
calculation, and a nonlinear forward ensemble. The small local ensemble does
not establish a full nonlinear posterior.

Identifiable least-squares problems and a feasible constrained problem pass
supporting tests. The original training, withheld-response, recovery, transport,
and physical-budget criteria remain scientific acceptance checks.

## Physics and derivative scope

`enable_neutral_nonstable_zero_slope` is an opt-in setting. It sets the slope
and its derivative to zero where the vertical density gradient is nonnegative,
including surface quadrature stencils. Stable stencils retain their original
formula. The zero-slope taper and horizontal diffusion floor remain unchanged.
The default model setting is false.

Annual global forward checks pass under the default policy, the opt-in policy,
and fixed mixing with the opt-in policy. Each run uses 360 days of preparation
and a subsequent 360-day response. At zero research controls, the default and
opt-in policies produce identical saved field snapshots at days 1, 30, and 360.
The [policy comparison](../../benchmarks/results/optimization-m1/current-verification/physics-policy-comparison.json)
records every field difference. This comparison does not establish parity for
perturbed controls or other horizons.

Regression tests cover stable-slope parity, nonstable derivative products,
neutral/skew tracer conservation, and the corresponding energy exchanges in a
nonlinear-equation-of-state basin. The global forcing kernel also handles
inactive TKE, allowing fixed-mixing configurations to initialize.

Global research forcing redistributes heat and salinity over the currently
ice-free wet surface. Each timestep removes that surface's area-weighted mean.
This defines the applied zero-budget control domain. A direct forcing audit
checks both perturbation signs and the applied integrals.

Tangent and adjoint adapters evaluate their primal through the ordinary prepared
timestep. The annual global audit after 360 days of preparation passes all five
derivative checks. Its streamed directional derivative is 3.135163505 and its
adjoint contraction is 3.135163470. Finite differences from `3e-5` to `1e-6`
agree within the unchanged `rtol=2e-3`, `atol=1e-8` tolerance. Checkpoint replay
reproduces the observations exactly. The
[annual audit](../../benchmarks/results/optimization-m1/balanced-forcing-audit/audit-360.json)
takes 704 seconds with sixteen RAM checkpoints and a sampled peak of 6993 MiB.

Ten-year verification remains pending. The preserved
[forcing diagnosis](../../benchmarks/results/optimization-m1/forcing-audit/ice-controls-original.json)
exposes unequal one-sided control derivatives at zero forcing. Applying a
second ice mask to an already masked physical heat flux created a zero-control
cusp and broke the applied redistribution budget. The
[projected-forcing audit](../../benchmarks/results/optimization-m1/forcing-audit/ice-controls.json)
resolves the one-sided discrepancy and conserves the imposed budgets to
roundoff. The corrected
[ten-year audit](../../benchmarks/results/optimization-m1/balanced-forcing-audit/audit-3600.json)
passes primal replay, tangent/adjoint agreement, finite gradients, and Taylor
convergence. The finite-difference plateau still fails: the directional AD
contraction is 4.960225082, versus 5.025809435 at `1e-5` and 5.014922863 at
`3e-6`. The `1e-6` difference rises to 5.474723935. The run takes 5666 seconds
with a sampled peak of 6433 MiB. The remaining discrepancy is a numerical
verification blocker; the forcing-cusp diagnosis does not resolve it.

The scientific derivative sweep now extends to four smaller scales when the
original five do not resolve agreement. It retains all measurements, the
original-scale match count, and the same required two matches and tolerances.
This establishes a local derivative only over the measured perturbation range.
New audits save both signed objective evaluations after each perturbation pair,
so long-running sweeps expose progress and preserve one-sided measurements.

## Global matrix outcomes

The global series uses the stock 90 × 40 × 15 grid, default enabled physics,
the opt-in nonstable-slope policy, and 360 days of fixed forward preparation.
Failed acceptance checks remain visible, with their causes assessed separately.

The [annual GPU observation case](../../benchmarks/results/optimization-m1/corrected-gpu-verification/observation_trajectory.json)
completes with one failed check: finite T/S observation prediction for a `1e-3`
control update. Its derivative audits and nonlinear future-transport variance
check pass. The finite-update discrepancy still needs a scale investigation;
it is not an all-checks-passing case. The
[current assessment](optimization-assessment.md) includes it in the case tally.

| Cell | Outcome | Seconds | Sampled peak MiB | Evidence |
| --- | --- | ---: | ---: | --- |
| `sensitivity_local` | passed | 199.3 | 6259 | Derivative, diagnostic sensitivity, and withheld-season checks pass. |
| `estimation_local` | passed | 205.7 | 7014 | Exact unregularized recovery converges in three accepted iterations. |
| `calibration_local` | passed | 160.9 | 6243 | Derivatives, recovery, training, and withheld criteria pass. |
| `perturbation_local` | target failed | 336.7 | 6682 | Numerical and budget checks pass; the one-step AMOC response to heat/salt flux controls is zero. |
| `observation_local` | passed | 212.5 | 6250 | Observation products and nonlinear variance validation pass. |

These [current reports](../../benchmarks/results/optimization-m1/current-verification/)
use projected surface-forcing controls. The noise-free local estimation fit
reaches loss `1.65e-21` and observable-control recovery error `4.96e-11`.
The original regularized experiment is retained in
`global-acceptance/resource-attempts/estimation_local-regularized.json`. Its
recovery error of 0.249 exposed a mismatch between the shrinkage objective and
the known-control recovery criterion.

The [annual GPU calibration](../../benchmarks/results/optimization-m1/corrected-gpu-verification/calibration_trajectory.json)
passes all twenty numerical, fitting, withheld-response, recovery, transport,
and budget checks with the corrected grouped product. Nine accepted iterations
recover `(0.15, 0.275, 0.4)` to within `2.80e-8` and reach loss `2.84e-15`.
The unregularized exact-fit criterion certifies that loss against the objective's
zero lower bound. The run takes 1153 seconds with a sampled peak of 3456 MiB.

The [annual GPU estimation](../../benchmarks/results/optimization-m1/corrected-gpu-verification/estimation_trajectory.json)
also passes all twenty checks. Eleven accepted iterations recover all eight
initial-state and forcing controls to within `1.13e-6`, with loss `7.87e-17`.
The run takes 2297 seconds with a sampled peak of 3522 MiB.

The local perturbation controls redistribute surface heat and salinity without
altering the initial tracers, wind, or mixing parameters. Momentum and the GM
transport diagnostic use the initial tracer state before thermodynamics applies
those fluxes. The one-step AMOC observation therefore cannot respond to these
controls. All three constrained starts retain the same AMOC, and the exact
constraint gradient is zero. The unchanged ten-percent target fails. This is
a causal limitation of that one-step control/observation pairing, rather than
evidence from optimizer stopping alone. Longer responses require independent
verification. The
[delay probe](../../benchmarks/results/optimization-m1/current-verification/local-overturning-delay.json)
confirms identical one-step AMOC for both signs of three forcing magnitudes
at all four seasons. At the second step, the directional derivatives range
from `-0.0015752` to `-0.0019945` Sv and match finite differences.

The [fixed-mixing annual profile](../../benchmarks/results/optimization-m1/current-verification/fixed-joint-360.json)
passes all thirteen checks. Its
[ten-year counterpart](../../benchmarks/results/optimization-m1/current-verification/fixed-joint-3600.json)
passes tangent/adjoint agreement but fails all four finite-difference and update
prediction checks. The directional AD product is 25.4401535; measured finite
differences range from 24.4826303 to 25.6948124. Fixed mixing does not resolve
the long-horizon numerical blocker.

A [streamed derivative investigation](../../benchmarks/results/optimization-m1/derivative-path/path.json)
reproduces the default-model ten-year discrepancy. Field comparisons expose a
TKE discrepancy by day seven even while the annual scalar heat audit passes.
Two seven-day controlled tests preserve the same native prepared state and
change only the subsequent response operator. Raising `mxl_min` to 0.1 reduces
the TKE field derivative's relative error at `1e-5` from 0.769 to `4.14e-6`;
switching TKE advection to the existing upwind scheme reduces it to `3.05e-5`.
These short tests do not establish a unique cause or validate either modified
configuration over the required horizons. The
[ten-year floor test](../../benchmarks/results/optimization-m1/derivative-path/long-ablation-floor.json)
rejects that candidate: its mean-heat tangent grows to `3.77e31`, while finite
differences remain between 5.14 and 5.60. The serialized
[ten-year upwind retry](../../benchmarks/results/optimization-m1/derivative-path/long-ablation-upwind.json)
also fails: its mean-heat tangent is -494.60, while three finite differences
range from 4.26 to 4.56. Neither candidate resolves the long-horizon blocker.

A [column reconstruction](../../benchmarks/results/optimization-m1/derivative-path/tke-column.json)
locates the early discrepancy in surface TKE damping. Surface energies near
`1e-23` enter a square root divided by a mixing length of `1e-8`, producing
dimensionless damping near one. Tiny differences in surface energy therefore
change the implicit matrix appreciably. Native and independent NumPy solves
agree within `3e-20`; the matrix condition number is about 7.57. Holding that
surface damping at zero removes the large finite-difference jump in the
reconstructed column. This supports a numerical surface-energy mechanism;
the full-horizon effect remains under investigation.

The [surface cleanup prototype](../../benchmarks/results/optimization-m1/derivative-path/long-ablation-roundoff-7.json)
projects surface energies below 64 float64 epsilons times their column's energy
scale to zero after TKE integration. It changes the prepared surface field by
at most `3.54e-18`. Its seven-day heat product matches three finite differences;
the TKE field product matches at `1e-5` and `1e-6`. The
[ten-year GPU test](../../benchmarks/results/optimization-m1/derivative-path/long-ablation-roundoff-3600-gpu.json)
fails: its mean-heat tangent is 5.69737, versus differences 12.99266, 5.03686,
and 4.89111 at `1e-4`, `1e-5`, and `1e-6`. A
[smaller-scale test](../../benchmarks/results/optimization-m1/derivative-path/long-ablation-roundoff-3600-gpu-fine.json)
also fails at `1e-7`, `1e-8`, and `1e-9`. The prototype remains experimental.

The [donor-form Superbee arithmetic test](../../benchmarks/results/optimization-m1/derivative-path/long-ablation-donor-superbee-3600-gpu.json)
rewrites the same flux formula as an upwind contribution plus a limiter
correction. Its short-run field products improve, but the ten-year test fails:
terminal heat and overturning tangents are 0.07031 and -6.35385, while all four
finite differences remain near 4.1 and -1.2. The experiment takes 864 seconds
with a sampled host-memory peak of 2159 MiB. Production advection is unchanged.
The triage audit's `long_response.experiment_history` indexes this and the other
preserved ten-year variants with hashes and recomputed derivative checks.
A subsequent CPU donor-form candidate also improves early field products and
completes a 120-day small-scale diagnostic, but supplies no full-horizon remedy.
Its [decision record](../../benchmarks/results/optimization-continuation/advection-donor-decision.json)
preserves the measured scope and retains the original production flux.

An [alternative mixing-length test](../../benchmarks/results/optimization-m1/derivative-path/long-ablation-mxl-min-0.001-7-gpu.json)
raises the existing minimum TKE mixing length from `1e-8` m to `1e-3` m,
without projecting or flooring energy. At day seven, TKE directional field
errors are `6.95e-4`, `2.16e-5`, and `3.49e-4` at three finite-difference scales.
After 360 days of preparation, temperature and salinity differ from the native
baseline by at most 0.00167 and 0.00136; the TKE relative field difference is
0.00417. The
[ten-year test](../../benchmarks/results/optimization-m1/derivative-path/long-ablation-mxl-min-0.001-3600-gpu.json)
retains zero net research heat and salinity inputs and positive salinity. It fails
both endpoint derivative checks: heat and overturning tangents are 10.14567 and
-1.78287, against differences near 4.1–4.3 and -1.2–-1.3. Temperature differs
from the native terminal state by at most 0.02284; its relative field difference
is `1.20e-5`. The altered minimum is not adopted.

The [native ten-year GPU audit](../../benchmarks/results/optimization-m1/derivative-path/long-native-gpu.json)
retains complete primal and tangent states at days 1200, 2400, and 3600.
Its terminal heat tangent is 4.05544, versus finite differences from 4.09065 to
4.21555 at four scales. Its terminal overturning tangent is -1.20570, versus
finite differences from -1.28471 to -1.13597. Neither endpoint passes the
multi-scale derivative check. One mean-heat scale agrees, which does not establish
a resolved plateau. The run takes 818 seconds with a sampled host-memory peak
of 2336 MiB.

A [saved-state timestep audit](../../benchmarks/results/optimization-m1/derivative-path/long-state-step.json)
perturbs each saved carry along its accumulated tangent and advances one ordinary
timestep. Heat and overturning products agree with seven finite-difference scales
at each checkpoint. At day 2400, the TKE field error decreases from 0.369 at
`1e-4` to `1.22e-6` at `1e-7`. These tests support the individual timestep
linearizations at those states. They do not validate the accumulated ten-year
response or identify a unique cause of its disagreement. The audit takes 78
seconds with a sampled host-memory peak of 2167 MiB.

A later CPU continuation reuses its saved day-1080 states and accumulated
tangent. The next six-day sampled AMOC check fails at day 1086, while heat
still passes all three tested differences. A daily incoming-secant audit finds
local one-step AMOC defects below `1.09e-7`, versus accumulated errors up to
`1.33e-3`. This directs investigation upstream; the first sampled scalar failure
does not identify the timestep that introduced the error. The restart and
decomposition take 37.1 and 36.1 seconds, respectively, without repeating the
initial 1080 days. The [continuation record](optimization-continuation.md)
retains the full state artifacts and experimental scope.

## Early statistical feasibility

The [statistical benchmark](../../benchmarks/results/optimization-m1/statistical-feasibility-segmented/statistics.json)
passes understood stable and chaotic controls. A stable stochastic AR(1)
process reproduces its analytic mean, variance, and forcing response of 5.
The sampling report includes autocorrelation, block error, effective sample
size, and split-window drift.

For the expanding circle map, bounded tangent and adjoint least-squares
solutions agree and approach a shadowing contribution of 0.25. Segment lengths
4, 8, and 16 reproduce the full least-squares solution. The exact full response
is zero because an unstable contribution cancels the shadowing contribution.
Independent forward ensembles are consistent with zero and distinguish it from
0.25. Transpose agreement alone therefore does not validate this statistical
response. These are one-dimensional full-unstable-subspace prototypes, not a
production ocean NILSS or NILSAS implementation.

The [full-response continuation](chaotic-response-feasibility.md) now resolves
nonzero invariant responses of `-0.5` and `-1` that bounded shadowing misses.
Three density resolutions, analytic formulas, independent adjoint solves and
two forward-ensemble budgets pass forty checks. Ten focused regressions pass.
The 8.6-second worker takes no ocean steps. A separate raw-evidence audit
verifies the density formulas and finer-scale ensemble agreement within three
standard errors. This clears a reference-benchmark gate, not an ocean estimator.

The ocean feasibility lane measures finite transient tangent growth, monthly
sampling diagnostics, and phase ensembles. Its results will size later work.
Stationarity and unstable dimension are separate gates, and no ocean
statistical estimator is selected in M1.

## Early refined-reference pipeline

The [reference run](../../benchmarks/results/optimization-m1/reference-data/reference.json)
uses independent coarse 8 × 10 × 4 and refined 16 × 20 × 8 basin simulations
with the same 160 km × 200 km × 400 m domain and 300-second timestep.
Wet-volume projection conserves initial tracer inventories. Both closed-basin
rollouts conserve tracer inventory over 24 steps.

The saved dataset contains projected tracer fields and tendencies, coarse
tendencies, total resolution discrepancies, training/validation time splits,
and training-only normalization. Its SHA-256 is
`b7cd2d784e204a11bb16a2131dfed5b928d69dcfc7cc127e7d49aa36f73c098f`.
The discrepancy includes state divergence between independent rollouts.
Matched-state process tendencies, momentum projection, circulation targets,
and vertical-flux representability remain M2 work.

## Verification and artifacts

Reports reside in `benchmarks/results/optimization-m1/`. JSON files are ignored
by Git. Reports retain source hashes and snapshots, dependency and native
extension versions, asset hashes, seeds, CPU affinity, settings, elapsed time,
resource limits, completed checks, and stopping reasons.

A [device benchmark](../../benchmarks/results/optimization-m1/gpu-profile/comparison.json)
uses the same complete prepared state and default global physics. The warmed
120-step forward-plus-tangent workload takes 7.26 seconds on an RTX 3060 and
22.20 seconds on CPU with four logical threads, a factor of 3.06. Observations
differ by at most `1.63e-9`; directional observation products differ by at most
`8.11e-9`. The TKE field tangent's relative difference is `6.81e-5`. These results
support GPU timing investigations at longer horizons; they do not establish
long-horizon derivatives or adjoint performance.

A [four-core CPU comparison](../../benchmarks/results/optimization-m1/gpu-profile/four-cores/comparison.json)
allocates four physical cores, improving the CPU time to 19.41 seconds. The
measured GPU advantage for that comparison is a factor of 2.67.

The [annual GPU audit](../../benchmarks/results/optimization-m1/gpu-forcing-audit/audit-360.json)
passes all five derivative checks in 358 seconds, with a sampled host-memory
peak of 4901 MiB. It restores the same complete native CPU-prepared initial
state. Its scalar adjoint contraction is 3.135163593, and all four smaller
finite-difference scales agree. Checkpoint observations replay exactly. This
validates that annual four-forcing-control response on GPU; the ten-year
derivative blocker remains.

The serial CPU verification environment uses Python 3.14.4, JAX/jaxlib 0.11.2,
float64 and native CPU TDMA. Reports record each run's CPU affinity. Current global resource guards
limit process-tree RSS to 8500 MiB and reserve 1200 MiB of available memory.
Initial attempts used 6500 MiB with an 1800 MiB reserve. Resource stops and interrupted
attempts remain separate evidence rather than scientific conclusions.

Current supporting evidence includes direct short-ocean AD comparisons under
default and fixed mixing, streamed/local/withheld response products, RAM/disk
replay, integer cotangents, parameter gradients, terminal-cotangent composition,
and horizon-independent timestep tracing. Global outcomes and final test counts
will be recorded when their verification completes.

The [global GPU sensitivity case](../../benchmarks/results/optimization-m1/current-gpu-verification/sensitivity_trajectory.json)
passes every check in 835 seconds with a sampled host-memory peak of 4656 MiB.
This includes the requested 1-, 7-, 30-, 90-, and 360-day gradient comparisons
and the withheld-season transport derivative. The case retains the native
global grid and turbulent processes.

A [saved-grid scope check](../../benchmarks/results/optimization-continuation/coastal-projection-scope.json)
takes 0.075 seconds without ocean operator calls. The native global grid has
no single-wet-layer columns, including halos, so the new coastal energy
projection factor is identically one there. The early TKE-amplification
maximum lies in a column with bottom index three of fifteen. That correction
alone therefore supplies no reason to repeat the ten-year derivative audit.
This check does not establish equivalence of other source changes or eliminate
trajectory roundoff effects.
