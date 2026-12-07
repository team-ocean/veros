# Experiments in differentiable Veros

*Second paper draft. Experimental record through October 31, 2026.*

## 1. Scope and principal results

The experiments reported here investigate the seven scientific tasks and five
response regimes defined in [the framework draft](differentiable-ocean.md).
They include synthetic inverse problems, constrained forcing experiments,
closure learning against refined Veros simulations, observation selection, and
geometry design. Supporting calculations investigate the numerical and physical
conditions under which those experiments can be interpreted.

The strongest completed results are verified finite-response calculations on a
coarse global ocean, synthetic control recovery, implicit differentiation of
stable basin equilibria and seasonal cycles, and statistical response on a
stable periodic basin attractor. Several completed experiments produce useful
negative results. The tested local positive-diffusivity family cannot represent
its reference tendency target, strong tendency fits fail to deliver the required
circulation improvement, and two observation-design targets exceed conditional
information bounds. Other questions remain numerically unresolved, especially
the original ten-year forcing experiment and global adjusted geometry.

These results have different physical scopes. A global one-year twin experiment
and an equilibrium in a small, strongly damped basin are separate demonstrations.
Neither constitutes inference from observed ocean data. The specific stretch
experiments and coupled Earth-system questions in section 3 of the framework
have not been executed by the programs summarized here. The questions below
describe what the existing experiments actually test.

We apply the reporting distinctions proposed in section 5 of the framework:
response and derivative verification, solve convergence, and scientific outcome.
This is a retrospective interpretation of preserved reports. It does not imply
that every existing program implements the entire proposed protocol.

## 2. Experimental configurations and status conventions

### 2.1. Configurations

| Configuration | Physical and numerical scope | Experiments using it |
| --- | --- | --- |
| Global finite response | Global 4° grid, 90 × 40 × 15 cells. Most retained programs use 360 daily preparation steps. Local differentiation holds preparation fixed. Annual inverse and observation experiments span a further 360 days. The main records declare `physics=default` and explicitly select `neutral_policy=nonstable`. | Local and trajectory sensitivity, estimation, calibration, perturbation, and observation design, except where a separate configuration is identified. |
| Adjusted basin | Cartesian basin, 160 km × 200 km × 2,000 m, with 8 × 10 × 4 cells, nonlinear equation of state, fixed mixing, and neutral/skew transport. Ten-day tracer restoring and one-day Rayleigh momentum damping make this a strongly dissipative study. Tracer and momentum timesteps are six hours and five minutes. Records select `physics=fixed`, `mode=study`, and `neutral_policy=nonstable`. | Equilibrium, seasonal, and statistical experiments outside geometry. All five corrected closure experiments also use this basin, including local and trajectory closure. |
| Global geometry | Global 4° geometry and ordinary physics with the explicit nonstable neutral policy. The completed local case differentiates one step from a 12-day prepared state. The trajectory target is 30 days. Global equilibrium, annual, and statistical calculations remain incomplete. | Cells 31–35 and supporting geometry investigations. |
| Refined references | Independently integrated, conservatively projected Veros configurations, with matched physical boundaries and declared refinement. The corrected closure references use the same basin domain as their coarse model. Geometry comparisons require a common physical measure and observation operator. | Closure training/transfer and geometry accuracy objectives. |
| Experimental TKE policy | A separate global configuration with default-off positive-updated-TKE diffusion and its recorded supporting energy changes. It changes the forward equations and requires its own preparation and validation. | Ten-year continuation studies supporting cell 17. Their outcomes do not replace the original cell's result. |

The two opt-in choices in this table are distinct. Selecting the nonstable
neutral policy sets neutral slopes and their derivatives to zero at nonstable
and surface quadrature stencils, while retaining the original stable-stencil
formula. It does not select positive-updated-TKE diffusion. Consequently,
`physics=default` in a report should not be read as an untouched default model.
Exact settings, source versions, and runtimes are retained in the linked records.

The basin uses domain-relative analogues of the global profile regions and
transport sections. Its diagnostics do not measure the actual North Atlantic,
ACC, or AMOC. References to overturning in basin entries mean the declared
basin diagnostic. Global observations include northern and southern T/S profiles,
upper-ocean North Atlantic heat content, heat transport at 26°N, Drake Passage
transport, and Atlantic depth-coordinate overturning across 1,000 m at 26°N.
These transport operators include the declared GM bolus contribution.

Controls occupy small prescribed families. Their scales include 1 K and
0.1 g/kg for initial tracer modes, 20 W/m² for heat flux, 0.02 N/m² for wind
stress, and positive log coordinates for mixing. Heat and salinity
redistributions are constrained by their wet-surface budgets. Reported inverse
control errors are dimensionless. Observation losses and closure/grid errors
below retain each program's normalization and should not be compared across
experiments as if they were common physical error measures. Full definitions
are in the [matrix specification](../../benchmarks/ad_demos/MATRIX.md).

All completed statistical matrix studies use `invariant_periodic`. They evaluate
means, variances, and smooth exceedance proxies over a stable, seasonally forced
periodic orbit. The sampled phase population is evaluated in full, so it has no
Monte Carlo sampling error. State-solve, sensitivity, and phase-discretization
errors remain. Variance and event frequency can arise entirely from the seasonal
cycle. These studies do not validate a chaotic-ocean response estimator.

### 2.2. Matrix overview

The [preserved inventory](../../benchmarks/results/optimization-triage/assessment-salt-cell-oct26.json)
selects 18 cases passing all recorded checks, 12 completed cases with failed
checks, one incomplete ten-year case, and four geometry cases without full
validation. Subsequent diagnostic evidence further characterizes the unfinished
geometry trajectory. The following table classifies the kind of outcome, while
preserving the original reports and tolerances.

| Scientific task | Local | Trajectory | Equilibrium | Seasonal | Statistics |
| --- | --- | --- | --- | --- | --- |
| Sensitivity | 1. Complete | 2. Complete | 3. Complete | 4. Complete | 5. Complete |
| State/forcing estimation | 6. Complete | 7. Complete | 8. Complete | 9. Complete | 10. Complete |
| Parameter calibration | 11. Complete | 12. Complete | 13. Complete | 14. Complete | 15. Complete |
| Optimal perturbation | 16. Target missed | 17. Verification unresolved | 18. Target missed | 19. Target missed | 20. Target missed |
| Closure learning | 21. Targets missed | 22. Target missed | 23. Target missed | 24. Target missed | 25. Target missed |
| Observation design | 26. Complete | 27. Verification unresolved | 28. Target missed | 29. Complete | 30. Target missed |
| Geometry/discretization | 31. Complete | 32. Verification unresolved | 33. Incomplete | 34. Incomplete | 35. Incomplete |

**Complete** means all checks in the selected program pass within its stated
scope. **Target missed** means the program completes with a scientific criterion
failed. **Verification unresolved** means a failed or unresolved numerical check
limits the intended conclusion. **Incomplete** means no complete experiment at
the intended configuration is available. A solver's recorded convergence is
reported separately below. Passing first-order constrained checks would not by
itself prove a minimum, and a search missing a target does not prove
infeasibility.

The inventory combines historical source versions and verified staged
continuations. This draft does not report a fresh execution of all current
sources. An archived report labeled `running` is an unfinished checkpoint,
rather than evidence that a job is currently active.

## 3. Experiments by matrix cell

### 3.1. Sensitivity and mechanism analysis

#### 1. Local sensitivity: `sensitivity_local`

**Question.** Which prescribed heat, wind, and salinity inputs can change the
four regional heat and circulation diagnostics within one model step?

**Experiment.** Differentiate the prepared global ocean with respect to six
mean/seasonal forcing amplitudes at four forcing phases. Preparation is fixed.
Assemble the 4 × 6 diagnostic Jacobian and compare forward/reverse products,
ordinary differences, Taylor remainders, and a withheld-season transport product.

**Status and findings.** All 13 checks pass. The Jacobian contains resolved
immediate responses and verifies this particular control-to-diagnostic map.
It does not identify a geographical causal pathway or establish that one-step
response predicts adjustment over years.
[Case report](../../benchmarks/results/optimization-m1/current-verification/sensitivity_local.json).

#### 2. Trajectory sensitivity: `sensitivity_trajectory`

**Question.** How does the response to the same six forcing modes change as the
global ocean is integrated from one day to one year, and with starting season?

**Experiment.** Use the prepared global configuration, a nominal 30-day response,
additional horizons of 1, 7, 30, 90, and 360 days, and a withheld starting season.
Differentiate heat content and heat, ACC, and overturning transport diagnostics.

**Status and findings.** All 39 checks pass. The retained horizon gradients
change substantially, including salinity contributions absent at the first
step. These horizon records differentiate the sum of normalized diagnostics,
so their values cannot be read as a physical heat-content sensitivity alone.
The calculation establishes horizon dependence within the tested forcing
family. A mechanism attribution would require additional budgets or controlled
process experiments.
[Case report](../../benchmarks/results/optimization-m1/current-gpu-verification/sensitivity_trajectory.json).

#### 3. Equilibrium sensitivity: `sensitivity_equilibrium`

**Question.** After transient initial-state dependence has decayed, how do three
steady heat, wind, and salinity amplitudes change basin hydrography and transport?

**Experiment.** Solve the phase-zero basin fixed point and its implicit
sensitivities. Check the full-state residual, stability, sensitivity residual,
changed-start agreement, and ordinary perturbed equilibria. Assemble a 4 × 3
diagnostic Jacobian.

**Status and findings.** All 18 checks pass. This is a verified adjusted-basin
response, with a resolved stable branch and sensitivity solve. It demonstrates
that equilibrium dependence can be differentiated without treating an arbitrary
finite spinup as the equilibrium. No global steady-ocean branch is established.
[Case report](../../benchmarks/results/optimization-m2/current-verification/sensitivity_equilibrium.json).

#### 4. Seasonal sensitivity: `sensitivity_seasonal`

**Question.** How do mean and annual-harmonic forcing amplitudes change the
adjusted basin's seasonal response when its starting state also adjusts?

**Experiment.** Solve the 360-day basin Poincaré problem, sample twelve phases,
and differentiate six forcing amplitudes through the annual fixed point.
Check cycle closure, stability, sensitivity residuals, and independent starts
and forward perturbations.

**Status and findings.** All 19 checks pass. The experiment verifies an adjusted
annual response rather than a single year from an unchanged initial state.
The reported 4 × 6 diagnostic Jacobian summarizes the selected diagnostics;
the underlying response is phase resolved. The result remains conditional on
this strongly attracting basin cycle.
[Case report](../../benchmarks/results/optimization-m2/current-verification/sensitivity_seasonal.json).

#### 5. Statistical sensitivity: `sensitivity_statistics`

**Question.** How do the six forcing amplitudes change the means, variances,
and smooth exceedance frequencies of the basin's four diagnostics?

**Experiment.** Evaluate the stable periodic invariant distribution and assemble
a 12 × 6 response Jacobian. Compare with independently evaluated forward
climates at two perturbation sizes and with changed starting states.

**Status and findings.** All 18 checks pass. Mean, variance, and event-proxy
derivatives are resolved for the declared phase population. This is a completed
statistical experiment on a periodic attractor. It provides no measurement of
chaotic variability or response of rare ocean extremes.
[Case report](../../benchmarks/results/optimization-continuation/statistics-sensitivity/result.json).

### 3.2. State and forcing estimation

These experiments generate noiseless observations with the same model used for
inversion and set prior weight to zero. Northern profiles and selected transport
information constrain the fit, while southern profiles, other transports, or
changed rollout conditions are withheld as specified in each report. Recovery
tests whether the numerical inverse workflow can find a known admissible truth.
Practical information strength is assessed separately using the observation
Jacobian in physical observation-error units. A numerically full-rank Jacobian
can have few singular values above one in those units.

#### 6. Local estimation: `estimation_local`

**Question.** Can one-step observations distinguish the two prescribed initial
T/S errors from six mean/seasonal forcing errors in a noiseless twin?

**Experiment.** Jointly estimate all eight amplitudes in the prepared global
ocean and evaluate withheld observations. Check local derivatives, numerical
rank, and convergence of the scaled inverse solve.

**Status and findings.** All 19 checks pass. The solver converges in three
accepted iterations, with maximum control error `4.17e-11` and normalized
observation loss `1.65e-21`. All eight directions are numerically resolved,
but only two combinations exceed the declared observation-noise scale.
Exact noiseless recovery therefore supports numerical separability much more
strongly than practical recovery from noisy measurements.
[Case report](../../benchmarks/results/optimization-m1/current-verification/estimation_local.json).

#### 7. Trajectory estimation: `estimation_trajectory`

**Question.** Does observing an annual trajectory separate initial stratification
and forcing errors more effectively than observing an immediate response?

**Experiment.** Estimate the same eight amplitudes over 360 global days, with
checkpoint derivatives and withheld spatial/temporal predictions.

**Status and findings.** All 20 checks pass. Eleven accepted iterations recover
the truth to maximum control error `1.13e-6`. Training and held-out normalized
losses are `7.87e-17` and `1.17e-10`. The Jacobian has rank eight, with six
combinations above the declared observation-noise scale, compared with two in
the local experiment. This supports improved information in this annual twin,
conditional on its prescribed control patterns and error model.
[Case report](../../benchmarks/results/optimization-m1/corrected-gpu-verification/estimation_trajectory.json).

#### 8. Equilibrium estimation: `estimation_equilibrium`

**Question.** Can adjusted basin observations recover three steady forcing
amplitudes after initial tracer anomalies have ceased to be inferential controls?

**Experiment.** Fit steady heat, wind, and salinity amplitudes through the
implicit equilibrium response and recheck the selected fitted branch.

**Status and findings.** All 28 checks pass. The inverse solver converges and
recovers controls to `2.10e-8`, with held-out loss `8.79e-18`. The observation
Jacobian has numerical rank three, but no combination exceeds the specified
noise scale.
[Case report](../../benchmarks/results/optimization-m2/current-verification/estimation_equilibrium.json).

#### 9. Seasonal estimation: `estimation_seasonal`

**Question.** Can twelve phases of an adjusted annual cycle recover six mean
and seasonal forcing amplitudes in the basin twin?

**Experiment.** Fit the six amplitudes through the annual implicit response,
including dependence of the phase-zero state, and evaluate withheld diagnostics
and the fitted cycle's numerical validity.

**Status and findings.** All 29 checks pass. The converged fit has maximum
control error `6.13e-8` and held-out loss `4.68e-17`. Numerical rank is six,
but only one combination exceeds the declared noise scale.
[Case report](../../benchmarks/results/optimization-m2/current-verification/estimation_seasonal.json).

#### 10. Statistical estimation: `estimation_statistics`

**Question.** Can the basin's distributional observations recover six forcing
amplitudes when the seasonal trajectory is summarized by moments and event proxies?

**Experiment.** Fit through the periodic invariant-response operator and check
independent forward climates, withheld statistics, and the fitted branch.

**Status and findings.** All 33 checks pass. The solver meets its declared
convergence criterion, with maximum control error `1.07e-7` and held-out loss
`7.41e-17`. Numerical rank is six, with no combination above the physical
observation-noise scale.
[Case report](../../benchmarks/results/optimization-continuation/statistics-estimation/result.json).

### 3.3. Physical-parameter calibration

All five calibration experiments jointly estimate positive log-scaled isopycnal
and vertical mixing amplitudes and a wind amplitude. Their synthetic truth is
the scaled control vector `(0.15, 0.275, 0.4)`. They test whether a known joint
mixing/forcing change can be recovered and whether withheld diagnostics improve.
They do not calibrate Veros to an independent observed climatology or establish
that a mixing correction removes a real thermocline bias.

#### 11. Local calibration: `calibration_local`

**Question.** Are immediate tracer and transport responses numerically sufficient
to separate the three prescribed mixing and wind corrections?

**Experiment.** Fit one-step global twin observations at the declared forcing
phases and evaluate withheld diagnostics.

**Status and findings.** All 19 checks pass. The inverse solver converges,
maximum control error is `1.73e-9`, and held-out loss is `8.73e-18`. The
Jacobian has numerical rank three, but none of its combinations exceeds the
declared observation-noise scale.
[Case report](../../benchmarks/results/optimization-m1/current-verification/calibration_local.json).

#### 12. Trajectory calibration: `calibration_trajectory`

**Question.** Can an annual global twin distinguish mixing from wind errors
while improving withheld hydrography and circulation?

**Experiment.** Jointly fit the three controls through a 360-day response and
check withheld transports, profiles, and changed rollout conditions.

**Status and findings.** All 20 checks pass. Nine accepted iterations recover
controls to `2.80e-8`. Training and held-out losses are `2.84e-15` and
`4.08e-14`. Numerical rank is three, with two combinations above the declared
noise scale. Convergence uses the exact-fit loss criterion. Its gradient norm
`1.64e-7` exceeds `1e-7`, so this result should not be described as satisfying
that gradient threshold. The framework's proposed 0.5 K bias/0.05 PW experiment
has not been run here.
[Case report](../../benchmarks/results/optimization-m1/corrected-gpu-verification/calibration_trajectory.json).

#### 13. Equilibrium calibration: `calibration_equilibrium`

**Question.** Can three joint mixing/wind controls be recovered from an adjusted
basin state without spoiling withheld circulation diagnostics?

**Experiment.** Fit the implicit equilibrium response and verify state,
stability, and sensitivity at the selected fitted branch.

**Status and findings.** All 28 checks pass. The solver converges with maximum
control error `7.04e-8` and held-out loss `1.13e-15`. All three directions are
numerically resolved, but none exceeds the observation-noise scale.
[Case report](../../benchmarks/results/optimization-m2/current-verification/calibration_equilibrium.json).

#### 14. Seasonal calibration: `calibration_seasonal`

**Question.** Does the adjusted annual cycle support joint recovery of mixing
and wind corrections while preserving withheld seasonal transport skill?

**Experiment.** Fit the three controls through the twelve-phase basin response
and revalidate the fitted annual branch and withheld observations.

**Status and findings.** All 29 checks pass. The solver converges with maximum
control error `8.55e-8` and held-out loss `1.48e-15`. Numerical rank is three,
with no combination above the declared noise scale.
[Case report](../../benchmarks/results/optimization-m2/current-verification/calibration_seasonal.json).

#### 15. Statistical calibration: `calibration_statistics`

**Question.** Can the periodic basin's means, variances, and event proxies recover
the three mixing/wind controls and predict withheld statistics?

**Experiment.** Fit the invariant-periodic response, compare independent forward
climates, and verify the fitted response and its derivatives.

**Status and findings.** All 33 checks pass. The inverse solve converges,
maximum control error is `8.57e-8`, and held-out loss is `5.01e-16`. Numerical
rank is three, with no combination above the physical observation-noise scale.
[Case report](../../benchmarks/results/optimization-continuation/statistics-calibration/result.json).

### 3.4. Optimal perturbations and constrained experiments

These programs separately seek an admissible heat-content improvement and a
minimum-cost forcing perturbation meeting a 10% overturning-reduction target.
Local and trajectory programs also optimize inventory-balanced initial tracer
perturbations. The shared target check outside the trajectory column tests its
own response regime, rather than reduction within ten years. Heat-descent runs
use a bounded iteration budget and generally establish improvement, not an
optimal heat redistribution.

#### 16. Local perturbation: `perturbation_local`

**Question.** Can budget-balanced buoyancy forcing or an inventory-balanced
initial anomaly improve immediate regional heat content, and can the forcing
reduce the one-step overturning diagnostic by 10%?

**Experiment.** Optimize the global one-step response within a unit control
ball and check actual applied budgets. Attempt the overturning constraint from
three bounded feasibility starts.

**Status and findings.** Forty-six of 47 checks pass. Heat-forcing and initial
perturbations improve their objectives. The overturning target fails, with an
exactly zero constraint gradient and identical infeasibility at the three
starts. Momentum and the relevant transport calculation precede application of
new tracer forcing in this split step. A separate delay experiment finds
nonzero buoyancy derivatives at the second step. This explains the immediate
failure for this control/diagnostic pairing without deciding longer-horizon
feasibility. Heat descent stops through exhausted backtracking.
[Case report](../../benchmarks/results/optimization-m1/current-verification/perturbation_local.json),
[delay experiment](../../benchmarks/results/optimization-m1/current-verification/local-overturning-delay.json).

#### 17. Trajectory perturbation: `perturbation_trajectory`

**Question.** What admissible buoyancy-forcing change reduces global overturning
by 10% at year ten, and what cost is needed?

**Experiment.** Differentiate a 3,600-day response after 360-day preparation,
then perform heat, initial-state, and constrained forcing optimization, subject
to derivative verification before dependent optimization.

**Status and findings.** The original configuration stops at the derivative
gate. Its directional AD value is `-12.2167`, versus `-4.10237` and `-3.97527`
at the two smallest ordinary-difference scales. None of nine scales matches.
The intended optimization therefore remains incomplete. A separate experimental
TKE-policy continuation completes eight heat-descent iterations and initial-state
optimization. Its constrained stage reaches the 10% target, but stationarity
is `0.0078913` against `0.001`. This gives a feasible witness in that modified
model, with no minimum-cost result and no resolution of the original derivative
failure.
[Original report](../../benchmarks/results/optimization-m1/corrected-gpu-verification/perturbation_trajectory.json),
[separate-policy constrained run](../../benchmarks/results/optimization-continuation/public-tke-terminal-constraint-resume/result.json).

#### 18. Equilibrium perturbation: `perturbation_equilibrium`

**Question.** Can two steady budget-balanced heat/salinity modes improve adjusted
basin heat content or reduce its equilibrium overturning by 10% within the
unit forcing budget?

**Experiment.** Optimize through the verified implicit equilibrium, with three
feasibility searches and numerical checks at the selected response branches.

**Status and findings.** Forty-five of 47 checks pass. Heat content improves
during eight descent iterations, which reach their iteration limit. Three
feasibility searches converge to similar controls but miss the constraint.
The attained overturning is about 1.04156 Sv, against a 0.97955 Sv target,
corresponding to approximately 4.30% reduction from baseline. Target and
complementarity checks fail. Small reported stationarity cannot establish
constrained optimality at an infeasible candidate. No global infeasibility
bound has been obtained.
[Case report](../../benchmarks/results/optimization-m2/current-verification/perturbation_equilibrium.json).

#### 19. Seasonal perturbation: `perturbation_seasonal`

**Question.** Can four mean/seasonal buoyancy amplitudes improve annual-mean
basin heat content or reduce annual-mean overturning by 10%?

**Experiment.** Differentiate the adjusted annual cycle, run eight bounded heat
updates, and attempt the overturning constraint from three starts. Recheck the
selected branches rather than relying only on the baseline cycle.

**Status and findings.** Forty-six of 48 checks pass. Heat content improves,
with heat descent reaching its iteration limit. The feasibility searches
converge to similar candidates at about 5.53% overturning reduction. Achieved
transport is about 0.79610 Sv, against a 0.75843 Sv target. Target and
complementarity fail. The extra seasonal controls have not produced a feasible
10% reduction in these searches, but the experiment does not exclude other
solutions in the admissible family.
[Case report](../../benchmarks/results/optimization-m2/current-verification/perturbation_seasonal.json).

#### 20. Statistical perturbation: `perturbation_statistics`

**Question.** Can the same forcing budget improve mean basin heat content,
reduce a smooth warm-event probability, and meet a 10% mean-overturning target?

**Experiment.** Optimize the periodic invariant statistics, use independent
forward comparisons, and verify the selected branches. A source-bound staged
continuation completes the original program after earlier execution stops.

**Status and findings.** Sixty-five of 67 checks pass. Mean-heat and warm-event
objectives improve within their finite update budgets. Three converged
feasibility searches again achieve approximately 5.53% overturning reduction,
leaving target and complementarity failed. The seasonal and statistical mean
outcomes are closely related because both use this periodic attractor.
The event result concerns the declared smoothed seasonal statistic. Neither
global infeasibility nor control of chaotic warm extremes follows.
[Completed report](../../benchmarks/results/optimization-continuation/statistics-perturbation-forward-resume/result.json).

### 3.5. Learning parameterizations

The learned law is a two-weight positive, state-dependent tracer diffusivity,
`1e-5 * exp(w0 + w1 * tanh(Nsqr / 1e-5))` m²/s. It supplies conservative heat
and salt fluxes. Each program fits projected fine-Veros tracer tendencies, then
uses the fitted weights without refitting in a withheld response comparison.
The training target is 90% loss reduction. Withheld tendency and circulation
targets each require 50% improvement.

All five entries below use corrected, physically aligned coarse/fine domains.
Earlier reference datasets were shifted by 10 km in both horizontal directions.
Their earlier numerical results do not supply the physical reference for these
entries. The [alignment audit](../../benchmarks/results/optimization-continuation/reference-domain-alignment-audit.json)
and the linked complete-case verifications preserve that distinction.

#### 21. Local closure: `closure_local`

**Question.** Can a shared positive T/S diffusivity represent the projected
fine-model tendency at local basin states, and do those fitted tendencies
improve withheld circulation?

**Experiment.** Fit the two weights against aligned reference tendencies,
evaluate withheld tendencies and a local response, and compare with larger
column-flux families to separate optimization from representational limits.
The local reference uses a three-day prepared basin state.

**Status and findings.** Twenty-three of 26 checks pass. The optimizer converges,
but training loss falls only from `0.999855` to `0.992968`. Required training,
withheld-tendency, and circulation improvements all fail. An independently
reconstructed lower bound of `0.526558` for arbitrary shared nonnegative face
diffusivities exceeds the target near `0.09999`. Thus a much more expressive
law within that family still cannot meet this local target. Separate signed
conservative T/S fluxes can fit these column targets, which establishes neither
a stable alternative closure nor rollout skill.
[Case report](../../benchmarks/results/optimization-continuation/closure-local-aligned/result.json),
[representability audit](../../benchmarks/results/optimization-continuation/aligned-finite-closure-refined-audit.json).

#### 22. Trajectory closure: `closure_trajectory`

**Question.** Does a tendency-trained positive law improve a full annual basin
trajectory against the independent fine model?

**Experiment.** Fit the aligned reference tendencies and transfer the weights
unchanged into a 1,440-step, 360-day response. Use exact-curvature refinement
after the initial fitting method stalls.

**Status and findings.** Twenty-six of 27 checks pass. Training loss decreases
from `192.874` to `0.255855`, and the fitted gradient norm is `5.70e-13`.
Training and withheld-tendency criteria pass. Circulation error changes only
from `0.900171` to `0.900136`, far short of 50% improvement. This is a converged
tendency fit whose embedded circulation transfer fails its stated target.
[Case report](../../benchmarks/results/optimization-continuation/closure-trajectory-aligned-refined/result.json),
[independent audit](../../benchmarks/results/optimization-continuation/aligned-finite-closure-refined-audit.json).

#### 23. Equilibrium closure: `closure_equilibrium`

**Question.** Does fitting projected fine-model tendencies improve the coarse
basin's adjusted equilibrium circulation?

**Experiment.** Construct an independently checked refined equilibrium and
stability operator, fit tendencies, and evaluate the coarse fitted equilibrium.
A staged completion adds resolved Taylor scales above the state-solve noise
floor while retaining the original numerical criteria.

**Status and findings.** Thirty-five of 36 checks pass. The fit converges with
training loss `342.418` to `0.440261`. State, stability, sensitivity, derivative,
and withheld-tendency gates pass. Circulation error changes from `0.900396` to
`0.900344`, leaving transfer as the sole failed criterion. The aligned fine
reference has a complete represented spectrum with radius `0.998254714` and
native full-state checks. That expensive basin verification supplies no global
ocean stability result.
[Completed report](../../benchmarks/results/optimization-continuation/closure-equilibrium-aligned-resume/result.json),
[deep verification](../../benchmarks/results/optimization-continuation/closure-equilibrium-aligned-deep-verification.json),
[spectrum certificate](../../benchmarks/results/optimization-continuation/aligned-fine-density-spectrum-certificate.json).

#### 24. Seasonal closure: `closure_seasonal`

**Question.** Does the tendency-trained law improve the independently adjusted
annual circulation cycle without seasonal refitting?

**Experiment.** Use aligned annual coarse/fine references, twelve matched
phases, independently relaxed fine states, and implicit annual derivatives.
Transfer the fitted weights into the withheld seasonal response.

**Status and findings.** Thirty-six of 37 checks pass. The tendency fit
converges to `0.255855` from `192.874`. The fine annual state residual is
`3.99e-11`, its sensitivity residual `1.71e-8`, and its measured annual-map
radius `0.00653501`. Circulation error changes from `0.900179` to `0.900145`.
The response and fit are verified within the retained configuration, while
circulation transfer alone misses its required improvement.
[Case report](../../benchmarks/results/optimization-continuation/closure-seasonal-aligned-current/result.json),
[verification](../../benchmarks/results/optimization-continuation/closure-seasonal-aligned-verification.json).

#### 25. Statistical closure: `closure_statistics`

**Question.** Do weights fitted to tendencies improve the basin's invariant
circulation statistics without fitting those statistics directly?

**Experiment.** Evaluate the aligned fine periodic reference, fit the same
positive law, and compare coarse and fine means, variances, and smooth events.
Complete the original checks with source-bound retained stages.

**Status and findings.** Forty of 41 checks pass. The tendency optimizer
converges to loss `0.255855` from `192.874`. Reference, derivative, positivity,
budget, and withheld-tendency checks pass. Statistical circulation error changes
from `0.648302` to `0.648185`, retaining circulation transfer as the sole failure.
Strong tendency fitting therefore does not satisfy the required response
improvement in any of the four longer-response closure experiments.
[Completed report](../../benchmarks/results/optimization-continuation/closure-statistics-aligned-case-current/result.json).

### 3.6. Identifiability and observation design

These experiments greedily select twelve T/S candidate observations to reduce
uncertainty in a withheld overturning response by at least 20%. Local and
trajectory controls include two initial tracer modes and five forcing/mixing
modes. Adjusted controls omit the initial modes. The retained cases use a local
Gaussian control prior and diagonal observation errors. The implementation also
supports costs and correlated errors, but these records do not demonstrate
the effect of a correlated-error observing network.

The nonlinear variance check uses 64 small-amplitude perturbations with
covariance scaled by `1e-4` relative to the predicted local covariance. It tests
the local prediction with nonlinear forward calculations. It is not a
full-amplitude nonlinear posterior calculation.

#### 26. Local observation design: `observation_local`

**Question.** Which twelve available T/S measurements most reduce the declared
uncertainty in a withheld one-step global overturning response?

**Experiment.** Assemble the observation Jacobian, select measurements by
incremental target-variance reduction, and check finite T/S prediction and
nonlinear forward transport variance.

**Status and findings.** All 11 checks pass. Predicted normalized variance
falls from `0.244544` to `2.31e-5`, a 99.9906% reduction, and the nonlinear
variance check passes. The result is conditional on the small prescribed control
family, candidate measurements, local prior, and assumed errors. It does not
specify a deployable ocean observing network.
[Case report](../../benchmarks/results/optimization-m1/current-verification/observation_local.json).

#### 27. Trajectory observation design: `observation_trajectory`

**Question.** Can twelve T/S measurements constrain a withheld annual global
overturning response, with reliable predictions for the finite profile update?

**Experiment.** Select measurements from the annual global observation
Jacobian, check the `1e-3` control-direction profile prediction, and compare
predicted and nonlinear forward transport variance.

**Status and findings.** Eleven of twelve checks pass. Predicted variance falls
from `17.4342` to `0.0625658`, a 99.6411% reduction, and nonlinear transport
variance passes. The finite T/S profile prediction fails. A source-frozen
diagnosis reproduces the failure bitwise. Two smaller scales, `3e-7` and
`1e-7`, match all twelve profile groups, but no clean Taylor plateau or full
Jacobian validation is established. The large predicted information gain
therefore coexists with an unresolved finite-update verification failure.
[Case report](../../benchmarks/results/optimization-m1/corrected-gpu-verification/observation_trajectory.json),
[scale investigation](../../benchmarks/results/optimization-continuation/observation-profile-scale-verification.json).

#### 28. Equilibrium observation design: `observation_equilibrium`

**Question.** Can twelve available T/S observations reduce uncertainty in the
adjusted basin's withheld overturning response by 20%?

**Experiment.** Use the equilibrium Jacobian, greedy selection, finite profile
prediction, and nonlinear transport-variance checks. Compare the selected design
with the information from all candidate observations.

**Status and findings.** Fifteen of sixteen checks pass. Predicted variance
falls from `0.00223152` to `0.00186022`, a 16.64% reduction. Profile prediction
and nonlinear variance checks pass. The all-candidate local Gaussian bound is
19.18%, below the target even without the twelve-measurement restriction.
Thus a better selection algorithm alone cannot achieve 20% within this candidate
set, prior, error model, and linearization.
[Case report](../../benchmarks/results/optimization-m2/current-verification/observation_equilibrium.json),
[bound assessment](../design/optimization-assessment.md#what-can-actually-be-achieved).

#### 29. Seasonal observation design: `observation_seasonal`

**Question.** Can phase-resolved T/S observations constrain the adjusted basin's
withheld seasonal overturning response within the twelve-measurement budget?

**Experiment.** Select from twelve observation phases of the adjusted annual
cycle and check derivative, finite-prediction, and nonlinear variance behavior.

**Status and findings.** All 17 checks pass. Predicted variance decreases from
`0.00220530` to `0.00122367`, a 44.51% reduction, and the nonlinear variance
check passes. This is a successful local design for the declared seasonal
target. Comparison with statistical design below shows that observation
selection depends on which response information is retained.
[Case report](../../benchmarks/results/optimization-m2/current-verification/observation_seasonal.json).

#### 30. Statistical observation design: `observation_statistics`

**Question.** Can twelve distributional T/S observations reduce uncertainty in
the periodic basin's withheld mean-overturning response by 20%?

**Experiment.** Select observations from the statistical Jacobian and complete
64 independently evaluated nonlinear forward climates. Check the all-candidate
information bound with the same controls, prior, and errors.

**Status and findings.** Twenty of 21 checks pass. Predicted variance falls
from `0.00220530` to `0.00182060`, a 17.44% reduction. The nonlinear ensemble
check completes and passes. The all-candidate bound is 17.53%, excluding the
20% target within this local model even without a selection budget. This is an
information-limited result under the stated assumptions, rather than evidence
that another greedy search would meet the target.
[Completed report](../../benchmarks/results/optimization-continuation/statistics-observation-ensemble-completion/result.json),
[ensemble verification](../../benchmarks/results/optimization-continuation/statistics-observation-ensemble-verification.json).

### 3.7. Geometry and discretization design

The geometry programs expose two bounded depth redistributions, a fixed-count
vertical-grid coordinate, and a continuous channel-opening coordinate. They
combine synthetic geometry recovery, grid-error minimization against a refined
reference, bounded exchange design, and evaluation of the realized discrete
geometry. Completion requires the numerical response appropriate to the column.
An annual reference fixture or isolated remap test cannot substitute for a
global adjusted geometry experiment.

#### 31. Local geometry: `geometry_local`

**Question.** Can one-step global observations recover four geometry controls,
and can grid placement and bounded depth changes improve their respective
accuracy and exchange objectives?

**Experiment.** Use a 12-day prepared global state, conservative geometry
transforms and an independent refined reference. Complete inverse, reference,
realization, vertical-grid, and depth-design stages with their original checks.

**Status and findings.** All 33 checks pass in the verified staged composition.
Maximum synthetic control error is `5.24e-8`, with observation loss `8.84e-21`.
Vertical-grid error falls from `1.02310` to `0.129215`, an 87.37% reduction.
The Drake Passage transport diagnostic rises from 22.8927 to 28.8360 Sv. The inverse
converges, while the design stages demonstrate bounded improvement. These are
immediate responses and do not establish sustained transport changes.
[Completed report](../../benchmarks/results/optimization-continuation/geometry-local-design-resume/result.json),
[composition verification](../../benchmarks/results/optimization-continuation/geometry-local-completion-verified.json).

#### 32. Trajectory geometry: `geometry_trajectory`

**Question.** Do geometry recovery and grid/depth design remain valid over a
30-day global response when geometry-dependent dynamics are differentiated?

**Experiment.** The CPU inverse stage completes 17 checks. A fitted-grid
derivative audit fails its original nine-scale sweep. Two explicitly added GPU
scales resolve that fitted-point audit, after which a fresh complete GPU program
tests the initial inverse transpose identity.

**Status and findings.** The full cell remains unverified. The fresh GPU case
fails with JVP `-2.51946219` versus adjoint `-2.52296109`. A native one-step
counterexample gives JVP `-2.5353567590` versus adjoint `-2.5354200108`, with
ordinary differences supporting JVP. A deep initial salinity entry near 18°W,
30°N gives a smaller reproducible counterexample. A factored suffix reverse
passes on that ray, while the full reverse still fails. Disabling per-step
rematerialization preserves the failed gradient bitwise. A newer full-state
reverse with backend optimization disabled agrees with all 21 saved active-field
rays and the selected salinity entry, while preserving all 124 one-step primal
and tangent fields bitwise. The later backend-opt0 composition passes all three
ten-step native checkpoint transposes and the thirty-day zero-control inverse
objective, preserving all saved boundary primals and tangents bitwise. The
optional public reverse-only compilation workaround now also passes a fresh native
regression and the same composition with GPU checkpoints. The compiler mechanism
and useful finite-update gates remain open, and the full cell remains unverified.
[Full GPU attempt](../../benchmarks/results/optimization-continuation/geometry-trajectory-deterministic-gpu-serial-compile/result.json),
[one-step verification](../../benchmarks/results/optimization-continuation/geometry-one-step-transpose-verification.json),
[single-entry verification](../../benchmarks/results/optimization-continuation/geometry-salt-cell-verification.json),
[suffix reverse](../../benchmarks/results/optimization-continuation/geometry-suffix-reverse-verification.json),
[rematerialization ablation](../../benchmarks/results/optimization-continuation/geometry-no-remat-verification.json),
[backend execution reconstruction](../../benchmarks/results/optimization-continuation/geometry-backend-execution-verification.json),
[composition reconstruction](../../benchmarks/results/optimization-continuation/geometry-backend-composition-verification.json).

On the published typed-CUDA build, a one-step replay with the default neutral
policy agrees bitwise across 137 fields. The tangent and adjoint agree on one
geometry direction, and both tested ordinary differences support that product.
The thirty-day inverse loss uses the original nonstable neutral policy. Its
two fallback radii give centered differences of `-3.06858` and `-2.87498`, with
disjoint derivative intervals under the original tolerance.
[One-step result](../../benchmarks/results/optimization-continuation/published-directional-v1-decision.json) ·
[Thirty-day loss](../../benchmarks/results/optimization-continuation/published-inverse-ordinary-v1-decision.json)

The largest single contribution to the loss gap comes from northern
temperature at day 20. Matched column budgets trace it to sign-dependent TKE
allocation and the resulting increase in vertical diffusivity. The existing
bounded allocation conserves total work on the frozen states. With both
optional TKE components applied in the frozen column, focal TKE stays below
activation while seven wet levels still end with negative TKE. A two-step coupled
comparison starts both policies from the same day-16 carry. The optional policy
returns the focal day-18 diffusivity to background. Outside the focal column,
914 of 26,166 wet interior interfaces fall below the comparison cutoff of 1%
above background, with no gains. The largest diffusivity change elsewhere is
about 1,000 times the focal change. Long-run physical adoption and thirty-day
acceptance remain open.
[Coupled TKE comparison](../../benchmarks/results/optimization-continuation/published-inverse-coupled-tke-v3-decision.json)
[Conservative source check](../../benchmarks/results/optimization-continuation/published-inverse-tke-conservative-v1-decision.json) ·
[Domain allocation](../../benchmarks/results/optimization-continuation/published-inverse-bounded-allocation-v1-decision.json) ·
[Frozen optional column](../../benchmarks/results/optimization-continuation/published-inverse-optional-column-v1-decision.json)

For the larger positive geometry perturbation, a fresh process restores the
full carry at day 10 and reproduces all 137 original model fields at day 20.
The standard HDF5 restart completes the same window and matches 63 fields.
Replacing the eight rebuilt geometry arrays recovers all 137. The standard
restart's largest normalized observation difference is `4.03e-12` on this
path, which separates the bitwise replay requirement from the measured
size of the physical response difference.
[Array checkpoint](../../benchmarks/results/optimization-continuation/published-geometry-anchor-v1-decision.json) ·
[Restart comparison](../../benchmarks/results/optimization-continuation/published-geometry-hdf5-split-v1-decision.json)

On the retained day-10 carry, the default CUDA reverse passes 162 independent
tracer-history comparisons and checks at 26 wet momentum-history entries. The
ten-day pressure check passes one of four centered pairs. The other three
switch the same legacy TKE recipient and lose its day-18 diffusivity increase.
Held-out momentum tests verify the resulting observation jump. In a separate
native replay, excluding that recipient for day 17 conserves total allocated
work and reproduces the predicted day-20 temperature and full thirty-day loss
changes within 0.4%. This reduces the two-radius difference gap by 97.5% for
the intervened endpoint. The original thirty-day ordinary loss still fails
its centered admission. Fitting and physical adoption remain open.
[Tracer reverse](../../benchmarks/results/optimization-continuation/published-reverse-tracer-seeds-v2-decision.json) ·
[One-step pressure](../../benchmarks/results/optimization-continuation/published-anchor-pressure-v1-decision.json) ·
[Ten-day pressure](../../benchmarks/results/optimization-continuation/published-anchor-pressure-window-v1-decision.json) ·
[Observation transfer](../../benchmarks/results/optimization-continuation/published-inverse-switch-transfer-v1-decision.json) ·
[Native intervention](../../benchmarks/results/optimization-continuation/published-inverse-recipient-intervention-v1-decision.json)

#### 33. Equilibrium geometry: `geometry_equilibrium`

**Question.** Can a valid global equilibrium be differentiated with respect to
geometry before geometry recovery or sustained-exchange design is attempted?

**Experiment.** Attempt the native global fixed point, prepare the state with
3,600 additional phase-reset daily maps, and compare native and polynomially
preconditioned linear solves at the prepared candidate. Small native basin
fixtures separately exercise the adjusted geometry/reference interfaces.

**Status and findings.** No complete global cell is available. Forward
preparation reduces the scaled state residual from `13.8350` to `0.418631`,
far above the production threshold below `1e-12`, and negative TKE persists.
Two full-field product scales pass at the prepared candidate. Native and
polynomial linear trials reach residuals `0.117523` and `0.152919` within
120 products, both above Newton admission `0.1`. No accepted global root,
stable branch, or equilibrium geometry optimum follows.
[Preparation](../../benchmarks/results/optimization-continuation/global-equilibrium-forward-preparation-deterministic-gpu/result.json),
[linear trials](../../benchmarks/results/optimization-continuation/global-equilibrium-prepared-linear-gpu/result.json),
[independent reconstruction](../../benchmarks/results/optimization-continuation/prepared-linear-verification.json).

Across eleven retained preparation checkpoints, the number of negative
TKE interfaces falls while the sum of their packed deficits grows
18.44-fold. At the final sampled step, 99.989% of the output deficit is
on interfaces already negative before the Adams–Bashforth advection
update. The surface clamp and subsequent advection explain the smaller
surface deficit. An independent column solve identifies a large
inherited deficit and a smaller negative source contribution at the
worst interior interface. A separate native replay clips the three
incoming TKE histories to zero where negative. The implicit update
then creates 8,152 negative values before advection, and the root
residual remains 0.418631. [Support audit](../../benchmarks/results/optimization-continuation/global-adjustment-tke-support-v1-decision.json)
· [Implicit source partition](../../benchmarks/results/optimization-continuation/global-adjustment-tke-column-v1-decision.json)
· [Nonnegative-input replay](../../benchmarks/results/optimization-continuation/global-adjustment-tke-projection-v1-decision.json).

The occupied-volume integral of the implicit source balance is negative
in at least 37 of 2,320 wet columns in the projected replay. In 31 of
those columns, incoming TKE is zero at every wet level. The focal column
has positive surface mechanical forcing, and its vertical buoyancy
conversion exceeds the available supply. Conservative vertical diffusion
cannot fund this shortfall. [Column budget](../../benchmarks/results/optimization-continuation/global-adjustment-funding-screen-v1-decision.json)
· [Coverage bound](../../benchmarks/results/optimization-continuation/global-adjustment-funding-coverage-v2-decision.json).

#### 34. Seasonal geometry: `geometry_seasonal`

**Question.** Can geometry-dependent global annual adjustment and its implicit
derivatives be verified well enough to evaluate seasonal grid or exchange design?

**Experiment.** Integrate toward an annual state, test annual-map products at
the twentieth-year endpoint, and compare with native coarse/fine basin fixtures
that exercise twelve-phase geometry reference errors and implicit products.

**Status and findings.** No complete global cell is available. The annual
product audit fails all three tested finite-difference scales at that endpoint.
A unit-relative-output perturbation rounds away. A deterministic-XLA variant
resolves tested one-step and annual repeatability, but supplies no accepted
annual root or global implicit sensitivity. The annual basin reference fixture
passes its declared component checks. It cannot establish the missing global
response or increased sustained flow across a whole closed-basin section.
[Global annual product audit](../../benchmarks/results/optimization-continuation/global-seasonal-prepared-product-audit-gpu/result.json),
[native annual fixture](../../benchmarks/results/optimization-continuation/adjusted-geometry-annual-progress-preflight.json),
[completion assessment](../design/optimization-completion-gates.md).

#### 35. Statistical geometry: `geometry_statistics`

**Question.** Can geometry or grid placement be optimized against a stationary
global climate response with verified statistical derivatives?

**Experiment.** Test long forward sampling as a prerequisite. A deterministic
GPU continuation records monthly diagnostics in years 21–50. Separate basin
fixtures test geometry-aware periodic statistical references and independent
forward comparisons.

**Status and findings.** No complete global cell is available. The deterministic
continuation passes endpoint parity but fails finite-window heat, ACC, and
overturning drift screens. Stationarity and a chaotic response estimator remain
unvalidated, so no global statistical geometry optimization is supported. The
passing periodic basin fixture verifies a narrower reference interface. Failure
of these sampling windows does not exclude eventual stationarity after longer
adjustment. An independent reconstruction of all 360 monthly observations
preserves each diagnostic's split-drift sign in every matched calendar month.
Further unchanged global adjustment and chaotic-response runs are deferred at
these budgets pending a justified physical formulation and new hypothesis.
[Global sampling report](../../benchmarks/results/optimization-continuation/global-seasonal-monthly-deterministic-gpu/result.json),
[native statistical fixture](../../benchmarks/results/optimization-continuation/adjusted-geometry-annual-progress-preflight.json),
[sampling reconstruction](../../benchmarks/results/optimization-continuation/global-sampling-reconstruction.json),
[bounded feasibility decision](../design/global-response-feasibility-decision.md).

## 4. Supporting experiments and what they establish

### 4.1. Initial coverage and execution compatibility

**Related cells and question.** All cells depend on correct ordinary execution,
derivative primitives, forcing replay, and checkpointing. Do these components
agree on tractable ocean configurations, and which scientific programs can
actually execute?

**Experiments and status.** The initial matrix smoke traversal executes all
35 programs, with four passes and 31 failures. Twenty-five terminate at missing
interface gates. The remaining small ACC calculations expose recovery,
optimization, information, and short-horizon forcing limitations. These are
historical startup tests, superseded by the configuration-specific matrix
records above. Separate compatibility experiments pass ordinary/compiled
forward comparisons, JVP/VJP and ordinary-difference checks, RAM/disk replay,
recorded forcing, and distributed gradient comparisons. Most physical tests
use 8 × 8 × 15 ACC grids and six- or seven-step trajectories. Distributed tests
include one/two/four CPU ranks and one/two GPU ranks sharing one RTX 3060.

**Main finding.** Execution and replay can be made consistent across the tested
paths. Short compatibility success supplies a prerequisite for the scientific
cases, rather than evidence about annual or decadal derivative accuracy,
multi-GPU performance, or global physical realism.
[M0 baseline](../design/optimization-baseline.md),
[compiled compatibility record](../design/compiled-compatibility-validation.md).

### 4.2. Annual Jacobians and memory-bounded differentiation

**Related cells and question.** Cells 2, 7, 12, 17, 27, and 32 require long
responses with multiple controls or observation times. Can the native public
timestep support streamed tangents, grouped small-control Jacobians, and
checkpoint adjoints without retaining a full trajectory tape?

**Experiment and status.** A global benchmark differentiates eight initial-state
and forcing amplitudes after 360-day preparation and a further 360-day response,
with 64 observation components at three boundaries. The public-step grouped
Jacobian agrees with independent streamed columns to `8.88e-16`, and the
checkpoint-adjoint comparison has relative error `9.67e-8`. Replay and
distributed transfer experiments retain their own numerical comparisons.

**Main finding.** These derivative paths agree on the recorded annual workload.
Bypassing the public compiled wrapper gives a separate 3.44% discrepancy in a
preserved comparison. The measured older grouped-Jacobian speedup predates later
forcing changes and is not a current implementation performance result.
Checkpoint slots also exclude some live-state, executable, and compilation
memory, so slot counts alone do not describe peak resource requirements.
[M1 verification](../design/optimization-m1.md),
[public-step annual audit](../../benchmarks/results/optimization-m1/completion-verification/production-public-step-jacobian.json).

### 4.3. Long-horizon derivatives, turbulence energy, and the experimental policy

**Related cells and question.** Cell 17 and the global geometry studies depend
on usable long products of native timestep derivatives. Where do ordinary
perturbations and AD disagree, and do proposed energy treatments improve that
agreement while preserving the intended physical model?

**Experiments and status.** Neutral-slope, mixing-length, energy transport,
pressure-accuracy, and saved-column investigations test narrower explanations.
Local agreement and improved early horizons have not supplied a unique
explanation or remedy for the original ten-year failure. A separate startup
sign audit finds active negative TKE/EKE on day one in both partial-cell and
matched full-cell global configurations, despite finite fields and CFL below
one. An independent implicit-column calculation reproduces a negative TKE
value from its stored sources.

The experimental positive-updated-TKE diffusion policy has independent column,
native CPU/GPU, full-step, annual, and staged ten-year derivative comparisons.
Its public ten-year heat and initial-state stages complete, and its feasible
constrained witness retains the stationarity failure described in cell 17.
Saved-state TKE/EKE budgets close to relative residual `9.7e-14`. A matched
ten-year forward comparison finds small endpoint heat and overturning changes,
but substantial negative stored TKE remains in both policies.
An independent reconstruction finds integrated negative-energy magnitudes
56–140 times their positive counterparts at all three saved years under both
policies. The signed global means are negative, excluding negligible roundoff
as an explanation for these states.

The separate annual admission screen finds negative stored TKE at both the
one-year preparation and response endpoints. It occupies 43–54% of weighted
volume, with negative-energy magnitudes 7–23 times the positive energy. These
states therefore also fail the nonnegative-energy interpretation for the proposed
noisy annual inference pilot. A fresh prescribed-positive-mixing model supplies
a separate numerical investigation, with no claim of turbulence-policy adoption.
[Annual physical screen](../../benchmarks/results/optimization-continuation/annual-physics-screen.json).

**Main finding.** Local derivative checks, full-horizon derivative checks,
discrete energy budgets, and energetic admissibility answer different questions.
The modified model enables additional numerical experiments. The bounded
adoption decision retains both policies as research configurations and defers
further ten-year constrained optimization pending an admissible energy and
mixing-work formulation. No minimum-cost perturbation is established. Budget
closure alone does not establish nonnegative turbulence energy or total ocean
energy closure.
A [separate two-layer finite-reservoir prerequisite](../../benchmarks/results/optimization-continuation/energy-limited-column-verification.json)
passes thirteen checks by limiting the actual heat/salt mixing flux against
declared finite TKE and background work. Independent potential-energy accounting
and donor-limited two-column transfer verify this small model. A [separate native multilevel prerequisite](../../benchmarks/results/optimization-continuation/native-finite-energy-primal-v1-verification.json)
subsequently passes 20 research steps, including resolved shear and conservative
two-column W transport, using actual native tracer/friction kernels. Independent
energy increments distinguish physical new-gradient work from backward-Euler
heat. This flat linear-EOS research tile changes no original matrix outcome or
adoption decision.
A [common-hour native refinement](../../benchmarks/results/optimization-continuation/native-finite-energy-temporal-recovery-v3.json)
then verifies first-order PE/heat allocation with fine-pair changes0.5011% of the
initial bank. The original one-hour step overallocates mixing by62.16% of that
bank versus the finest trajectory. Conservation and discrete derivatives alone
therefore do not establish its temporal adequacy. This is a homogeneous stable
linear-EOS research result, with no global turbulence adoption.
A separately specified [coupled-rate allocation](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-hour-saved-v1.json)
changes stratification by 1.130% and passes the same physical/allocation gates.
Independent reconstruction verifies 1792 fine transitions and one hourly
response. PE/heat allocation has resolved order 0.996 and a fine-pair change of
0.00130% of initial bank. The hourly allocation differs from the finest by
0.0758% of that bank. [Complete-hour derivatives](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-ad-hour-saved-v1.json)
now pass for the original two initial log controls and 60 physical output
features. Independent physical/product reconstruction verifies both original
finite scales and all 2048 perturbed transitions. Broader physical adequacy and
useful optimizer-scale prediction remain open. A separate [shear-funded
variant](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-hour-saved-v1.json)
verifies physical source accounting but fails the original time-accuracy gate:
fine-pair mixing and heat changes are 13.98% and 28.77% of initial bank against
a 1% limit. Internal length caps never engage. A separate [joint mean-energy
column screen](../../benchmarks/results/optimization-continuation/continuous-production-column-saved-v2.json)
verifies energy recovery and reduces these differences to 0.489%/1.503%, but
heat and shear-transfer accuracy still fail 1%. A separate [midpoint column
hour](../../benchmarks/results/optimization-continuation/centered-production-hour-saved-v1.json)
passes the original-resolution temporal/source criteria, with PE/heat differences
0.000287%/0.001006% of initial bank and resolved orders near two. Independent
reconstruction verifies all 1793 pairs and energy recovery. This CN momentum/tracer
integrator has zero BE numerical heat under its midpoint work identity; the
3600-second comparison remains inaccurate. A [native midpoint mechanism](../../benchmarks/results/optimization-continuation/native-midpoint-production-saved-v1.json)
now verifies zero/sheared 14.0625-second steps with independent native
momentum/tracer/source/energy checks and roundoff column parity. Its [native
refined hour](../../benchmarks/results/optimization-continuation/native-midpoint-production-hour-saved-v1.json)
now independently verifies all 1793 pairs and the original temporal/source gates,
with PE/heat changes of 0.000287%/0.001006% of initial bank and orders near two.
Stratification changes 20.59%, and every physical trajectory matches the column
within the original tolerances. [Local midpoint products](../../benchmarks/results/optimization-continuation/native-midpoint-ad-preflight-saved-v1.json)
now pass three initial log controls (energy, stratification, shear), three JVPs,
a complete VJP and original-scale FD groups for 92 physical features. All 13
physical endpoints and derived mixing/source/heat sensitivities independently
verify. The [complete native midpoint hour](../../benchmarks/results/optimization-continuation/native-midpoint-ad-hour-saved-v1.json)
now passes for the same three controls/92 features, original FD groups and
complete-carry checkpoint contractions; all 3072 perturbed physical pairs
independently reconstruct. The stratification sensitivity of mixing work changes
sign between the first step and the hour. Over the hour, marginal extra shear
production funds 22.12% mixing, 77.43% heat and 0.45% remaining TKE. A separate
[finite shear trial](../../benchmarks/results/optimization-continuation/native-midpoint-finite-shear-saved-v2.json)
predicts the mixing increase within 1.98%/3.91% at +0.005/+0.01 log initial shear,
passing its explicitly scoped 10% finite-effect budget. Taylor order is 1.98;
the larger trial passes original temporal/source gates, with all 2048 new physical
pairs independently verified. Refinement changes that effect by 0.0022% of its
predicted signal. These results retain homogeneous stable positive-bank scope.
A separate [all-zero-bank preflight](../../benchmarks/results/optimization-continuation/native-midpoint-zero-bank-saved-v1.json)
identifies a removable division by incoming viscosity. Candidate V3 solves for
absolute mean viscosity, preserving the positive endpoint within 5.6e-17 and an
exact absorbing zero-energy state. Strict-side ratios approach the independent
matrix-moment limit to 2.9e-10. Its [physical right products](../../benchmarks/results/optimization-continuation/native-midpoint-boundary-products-saved-v1.json)
verify one energy amplitude/140 features against independent energy/flux limits,
cotangent contraction and both ordinary positive scales under original numeric
budgets. This is no full-carry Frechet derivative or V3 full-hour claim. The saved
coarse infinitesimal feedback equation loses an admissible positive-side limit at
two interfaces. A separate [native-stencil transport column](../../benchmarks/results/optimization-continuation/native-wbank-transport-column-saved-v1.json)
now couples four mean W viscosities and exact matrix energy moments. Imported
energy funds mixing during the step; local error order is 2.97 versus 2.05 for
endpoint-only transport. Independent continuous bank responses agree within one
joule. Its [native mechanism](../../benchmarks/results/optimization-continuation/native-wbank-transport-saved-v1.json)
verifies three full-carry cases under original physical/source/budget checks,
including 221.06 billion J imported into an empty interface and 2.90 billion J
of its mixing work, with a 7.9 J total residual against 6805 J. No-transport and
exact-zero controls pass. Its [native transported-bank common hour](../../benchmarks/results/optimization-continuation/native-wbank-hour-saved-v2.json)
now passes original 256/512/1024-step temporal/source gates: fine mixing/heat
differences are 0.00161%/0.00557% of initial bank, with resolved orders near two.
Independent coverage includes all 1792 full-carry transitions and 17 reused prefix
pairs. Stratification changes 14.97%, while internal caps remain inactive.
Its [local physical-product preflight](../../benchmarks/results/optimization-continuation/native-wbank-ad-preflight-saved-v1.json)
now passes three initial log controls/156 features, three JVPs, a complete seeded
VJP and all 60 original numeric groups. Thirteen physical pairs and 36 derived
allocation/import comparisons independently verify, including observers defined
at the empty interface by fixed positive-reference scales. Imported-energy log
sensitivities are 1.9994, -0.6211 and 0.2073 for initial energy, stratification and
shear. Its [exact one-hour products](../../benchmarks/results/optimization-continuation/native-wbank-ad-hour-saved-v1.json)
now pass complete-carry checkpoint contractions, all 60 final original-scale group
checks and 24 cumulative global allocation comparisons, with independent physics
for 3072 perturbed transitions. Stratification sensitivity of mixing changes
from +0.01187 initial banks per log control at the first step to -15.6337 over
the hour. Auxiliary logshear/import checks at 1e-3 remain failed at steps 101-108;
3e-4 passes, and [saved vector errors](../../benchmarks/results/optimization-continuation/native-wbank-import-curvature-v1.json)
support quadratic FD truncation. These failures are retained; exact-hour support
does not establish a useful finite-change range at all intermediate times.
A separate [finite-hour decision](../../benchmarks/results/optimization-continuation/native-wbank-finite-decision-v1.json)
admits the +0.005 initial log-shear point with 5.86% mixing-prediction error against
its declared 10% budget. Its own refinement passes original physical and
temporal/source gates; numerical contamination is 0.0222% of predicted effect
against 1%. The +0.01 point fails prediction at 11.25%, retaining the original
joint-trial failure. Taylor order is 1.941, with 3584 independently reconstructed
new ordinary transitions. A finite validity range, broader mixed-zero states,
horizontal transport/advection and nonlinear-EOS work remain open.
A [saved global source discriminator](../../benchmarks/results/optimization-continuation/global-work-funding-decision-v1.json)
finds that externally funding consuming interior prescribed mixing work removes
about 99.5% of the original first-step negative inventory but leaves 2412 negative
cells per geometry. Remaining interior sources are nonnegative; a surface drain
accounts for every residual column in independently reconstructed frozen equations.
A separate [native linear-EOS column test](../../benchmarks/results/optimization-continuation/native-surface-boundary-decision-v1.json)
now identifies prescribed tracer boundary PE input with the surface diagnostic
in six isolated compositions. A research candidate charges only interior work
to TKE while recording signed boundary input explicitly. With no interior mixing,
its TKE and clipping are exactly zero under heating and cooling. Finite PE budgets
recover within 27.4 J against the original 464.9 J bound, while background deficits
remain. This scoped accounting convention supplies no coupled positivity remedy,
temporal/products acceptance or finite nonlinear-EOS PE claim. Original coarse
hourly and signed-energy failures retain scope.
A separate [native V5 finite-bank pilot](../../benchmarks/results/optimization-continuation/native-background-bank-decision-v1.json)
now verifies seven complete 14.0625s steps. Six zero-physical-TKE signed-forcing
cases use zero, ample or limiting background funds; a seventh retains the original
mixed-empty sheared V4 control. A carried W bank pays actual centered tracer work,
with separate signed boundary PE input. Both reservoirs remain nonnegative without
clipping. The limiting case selects about 14.47% of requested diffusivity and
funds 65.536 million J. Independent native equations and finite PE/bank recovery
pass original criteria, with at most 57.3 J background-case energy residual against
464.9 J; V4 parity and its physical audit pass.
A separate [concurrent native-bank test](../../benchmarks/results/optimization-continuation/native-background-concurrent-decision-v1.json)
now independently verifies four short mixed-empty sheared steps with signed
forcing. Physical TKE funds about 8.84 trillion J of mixing work, with another
65.59 million J funded by limiting background banks. Midpoint shear, transported
physical endpoint/mean, heat, both per-interface balances, boundary input and
complete energy/inventories pass original criteria without negative banks or
clipping. Maximum finite PE-work discrepancy is 83.6 J against 464.9 J; total
energy residual is 86.4 J within the original 500eps bound.
A [limiter derivative discriminator and repair](../../benchmarks/results/optimization-continuation/background-limiter-products-decision-v1.json)
retains the V5 active log-budget derivative failure, zero versus an independent
0.144875. A separate V6 scalar implicit rule passes all 144 original-scale FD
groups, 72 independently linearized dense-CN groups and independent reverse
contractions on saved active/ample branches. Four native primal replays retain
all 150 endpoint fields bitwise and pass original physical audits. This verifies
the background suboperator with physical diffusivity held as an input.
The [full-native V6 one-step product preflight](../../benchmarks/results/optimization-continuation/native-background-ad-preflight-decision-v1.json)
now passes the exact limited-heating coupled map for four fixed-pattern initial
log controls and 208 features. All 120 original-scale groups and 64 derived
allocation checks pass, with independent source/transport/heat, both reservoirs,
PE/boundary/full-energy and inventory recovery for all 17 ordinary pairs. The
complete 150-field checkpoint contraction and independent control composition
pass with scoped reverse compiler option 0.
The [native V6 one-hour accuracy test](../../benchmarks/results/optimization-continuation/native-background-hour-decision-v1.json)
now passes original physical allocation/source gates at 256/512/1024 steps,
with independent 150-field coverage of all 1792 transitions and 28 verified prefix
pairs reused. Background flux stops after the first step at every resolution,
while physical turbulence continues without negative banks or clipping. Fine
physical mixing/heat/source differences are 0.00160%/0.00557%/0.00712% of initial
physical bank with order near two. Background allocation separately resolves to
0.0176% of its own initial funds and order 0.973, passing its declared screen.
The [exact-hour V6 product decision](../../benchmarks/results/optimization-continuation/native-background-ad-hour-decision-v1.json)
retains a failed four-control derivative gate: background-to-physical-TKE errors
are 0.688%/3.092% at the original 0.001/0.0003 scales. The other 118 terminal
groups, both full-carry checkpoint contractions and all 56 cumulative allocation
checks pass. Independent reconstruction covers all 4096 physical FD pairs.
A separately declared 0.01 background diagnostic gives 0.0980% disagreement and
512 independently verified pairs. This supports precision-limited ordinary
differences without replacing the failed original gate or identifying the exact
error source. Auxiliary shear/import failures at steps 101–108 remain.
The [independent precision reference](../../benchmarks/results/optimization-continuation/native-background-precision-decision-v1.json)
now verifies the intended homogeneous coupled-hour sensitivity at both original
perturbation scales with 50 digits, repeated for the smaller pair with 70 digits.
All 15 feature groups pass, with TKE disagreement 0.0000166%/0.00000145%. All
1792 reduced transitions independently recover CN/EOS/source, spectral moments,
both banks and complete energy budgets. This supports ordinary trajectory
precision contamination; final frozen-moment arithmetic was excluded. The native
binary64 failures remain, and the reduced calculation is not full native replay.
The [V6 finite/boundary decision](../../benchmarks/results/optimization-continuation/native-background-finite-boundary-decision-v1.json)
now admits the separate +0.005 log-shear point with fixed background funds.
Prediction error is 5.86% against 10%, numerical-effect contamination 0.0222%
against 1%, and Taylor orders 1.997/1.984 against 1.8. Original physical/time/source
and background screens pass. All 1792 new transitions independently verify,
with 512 previously verified Taylor pairs reused.

A separate exhausted-background test shows that the exact-all-zero funding
corner has a nonadditive physical right derivative. Two incomplete funding
directions permit no flux individually, while their sum permits positive flux.
Native linear JVPs instead predict spurious flux and negative bank increments.
Independent dense CN and original-scale one-sided differences verify the physical
right directions. No single Frechet gradient or adjoint exists at this corner;
ordinary products remain unsupported there. Strict-branch/hour/finite evidence
and original failures retain their scopes.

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

The cycle costs 20.56 guarded seconds at 54.40 MiB peak, with no native timesteps or AD calls. Further ordinary small-radius reruns are parked. The [compensated local response](../../benchmarks/results/optimization-continuation/background-compensated-local-decision-v1.json) now verifies CN and finite-moment primitives plus eight coupled increment roots against independent 90-digit calculations. At the original radii, local Taylor orders are 1.983–2.038, maximum coupled work error is 4.84e-16 J, and every error is below 0.03% of its resolved curvature. The native positive limiting reserve is retained. This local mechanism costs 1.66 guarded seconds at 63.93 MiB peak with no native steps or new AD calls; a failed audit assertion is preserved and corrected with explicit coefficient-defect accounting. The [compensated full-horizon response](../../benchmarks/results/optimization-continuation/background-compensated-history-decision-v1.json) now passes through all 37 steps, including tiny native fractions, depletion and the empty branch. Original-radius Taylor orders are 1.958–2.018, independently recovered by 90-digit absolute-root replay. Maximum work-response error is 4.35e-13 J, and every error is below 0.081% of the resolved curvature. Finite physical fields agree within 1.36e-15 relative discrepancy; conservation, constant salt and native retained bank reserves pass. This cycle costs 9.14 guarded seconds at 80.13 MiB peak, with no new native steps or AD calls. The result verifies the residual-preserving physical-column representation. The original ordinary-native Taylor gate remains failed. The [full observers and cumulative adjoint](../../benchmarks/results/optimization-continuation/background-compensated-observers-reverse-decision-v1.json) now verifies all 208 observations and eight cumulative allocations for all three funds at unchanged grouped tolerances, with independent 90-digit observer discrepancies below 1.32e-14 relative. The native cumulative physical-work checkpoint adjoint passes all 37 steps with exact 150-field replay; its funding gradient differs from direct forward products by at most 6.78e-17 in the objective scaled by 1e6 J. The initial cross-template cotangent failure is preserved; an exact schema-checked transfer resumes only the fine segment from the saved coarse adjoint. This cycle costs 164.43 guarded seconds at 2588.20 MiB peak, including that failure. The [full matched-time screen](../../benchmarks/results/optimization-continuation/background-matched-time-decision-v1.json) now compares that 37-step response with 74 steps at half both timesteps. The same +0.001 funding change gives 777.747915 J and 779.001585 J, a 1.253670 J shift or 0.1612% of the frozen prediction, below the original 1% limit. All 74 native physical pairs and 74 independent 90-digit roots pass; finer response error is below 6.72e-13 J. The paired screen costs 51.31 guarded seconds at 1684.69 MiB peak. It is not a continuum error bound. The homogeneous candidate now passes its scoped numerical/useful-point time prerequisites. The [nonuniform spatial energy study](../../benchmarks/results/optimization-continuation/background-spatial-energy-decision-v1.json) now verifies that contrast at one fine step. Face stress and the mapped TKE source agree within 1.71e-16 relative; global energy residual is -4.63 J against the original 6948.99 J recovery bound, with positive banks and inactive caps. Independent column-energy and total-energy-preserving transfer controls pass 13 physical pairs, 90 original observer-group differences, 48 allocation checks and complete-carry transpose. Physical-work Taylor orders are 1.9996–1.9998; worst positive prediction error is 0.0251%, below 10%. The cycle costs 72.20 guarded seconds at 2375.11 MiB peak. Additional pressure/advection work is negligible in this one-step fixture. The [pressure-stage source repair](../../benchmarks/results/optimization-continuation/background-stage-source-decision-v1.json) identifies a V10source mismatch after pressure updates interior velocities but before cyclic halo exchange: mechanical credit differs by 847.23 J against the original 0.634 J bound, and physical-bank/moment gates fail. V11credits stored CNfriction work. At the exact saved input, the error falls to 0.001 J, all original stage gates pass and only TKE/dissipation change; the other 148 fields are bitwise identical. The global residual after resolved work is -2.39 J within its original 6946.78 J bound. The cycle costs 21.83 guarded seconds at 1083.47 MiB peak. V10failure and all prior versioned results are retained. Tracer advection was zero in that pressure-source case. The [resolved-tracer stage and circulation response](../../benchmarks/results/optimization-continuation/background-tracer-transport-decision-v1.json) now exposes a V11incoming-tracer trial mismatch under a continuity-consistent circulation. The old trial converges, while actual root residual8.23e-7exceeds1e-10and reduced energy residual-817897Jexceeds6954Jrecovery. Separate V12predicts native ABadvection and uses actual pre/post-mixing stratification consistently in root, rates and work. At the identical150field input, all original gates pass: root1.84e-16and energy residual6.02J. A normalized circulation-strength control then passes five independently reconstructed physical pairs,30observer-group/16allocation checks and complete reverse, with exact150field checkpoint replay. Physical-work Taylor orders1.9997–2.0010exceed1.8; the+.001effect is8943.14Jversus8938.40Jpredicted,0.0531%error against10%. The energy-import observer is corrected to the same mixing stage, reusing the native forward and four ordinary rays and recomputing only the affected reverse. The full line costs 129.55 guarded seconds at 2393.20MiBpeak, including two retained setup failures. This verifies one fine step and one circulation control under V12. The [successive transport and boundary-bank repair](../../benchmarks/results/optimization-continuation/background-transport-continuation-decision-v1.json) verifies two successive physical stages through 2.63671875 s, including tracer and pressure history and the first limiting background debit. Native free-surface motion and its energy contribution are reconstructed explicitly. Two inherited audit assumptions, a fixed surface and equality of an unused outer velocity copy, are retained as failed checks. The second stage passes physical budgets but fails strict positivity because four periodic background-bank copies reach -5.99e-16. A separate V13 variant refreshes those copies. At identical input, every physical cell and the other 149 endpoint fields remain bitwise unchanged, strict positivity passes, and the energy residual including surface change is 15.54 J against a 6950.04 J recovery bound. No clipping, physical supply, or acceptance threshold changes. This cycle costs 29.22 guarded seconds at 1110.45 MiB peak, with three native steps and no derivative calls. The [coherent circulation response and paired time screen](../../benchmarks/results/optimization-continuation/background-three-step-circulation-decision-v1.json) now verifies a complete three-step V13 trajectory through the first limiting background debit. All historical physical interiors remain bitwise unchanged. Fifteen independent ordinary pairs pass the original physical and native free-surface checks. All 208 observations, 90 grouped differences, 48 step allocations, 16 cumulative allocations, and the complete reverse contraction pass; the final 150-field checkpoint state replays exactly. Cumulative mixing-work Taylor orders are 1.9997–2.0001. A +0.001 circulation change produces 82,407.63 J against 82,365.16 J predicted, a 0.0516% error against the original 10% limit. Twelve additional half-step physical pairs pass. At the same 2.63671875 s horizon, the finer effect is 82,938.53 J, a 530.90 J shift or 0.6446% of the original prediction, below the 1% numerical limit. This is a paired screen, not a continuum bound. The cycle costs 94.13 guarded seconds at 2821.99 MiB peak. Longer horizons, other controls, physical source/heat feedback, nonlinear physics, and global adoption remain unverified. The [joint transport through limiting energy and the paired time screen](../../benchmarks/results/optimization-continuation/background-joint-transport-horizon-decision-v1.json) extends the verified native conservative turbulence-transport interval through 2.63671875 s and its first limiting finite-background debit. Independent donor-face operators, funded CN/source calculations, joint exponential/ODE moments and scalar feasible-limit roots retain all original physical checks. On the third interval, background mixing falls to 31.55–31.73% of the requested rate while every energy store remains nonnegative. Fifteen actual physical pairs verify the three-interval circulation sensitivity, including three reused baseline pairs. All 208 observations, 90 grouped differences, 48 step allocations, 16 cumulative allocations and the complete reverse contraction pass; the final 150-field checkpoint replays exactly. The original +0.001 circulation change produces 80225.57 J against 80183.10 J predicted, a 0.053% error against 10%. Taylor orders 2.0000–2.0006 exceed 1.8. Twelve half-step pairs also pass all physical checks. At the same horizon, the finer effect is 80756.57 J, a 531.01 J shift or 0.6622% of the frozen prediction, below the original 1% limit. This is a paired screen, not a continuum bound. Exact joint energy moments remain a distinct research time formulation from native explicit advection. The three cycles cost 126.79 guarded seconds at 2869.75 MiB peak, with 30 new native requests and four derivative calls. The [fixed-domain spatial decision](../../benchmarks/results/optimization-continuation/background-joint-transport-spatial-decision-v1.json) now parks spatial interpretation of this two-cell fixture. A nonnegative smooth energy field reproduces the actual 1:5 coarse averages, total initial TKE and exactly empty vertical energy level; a fixed smooth circulation reproduces the original face velocities. Independent roots first reproduce both saved coarse states, operators and work. Under two-to-four-cell refinement, the original useful response falls from 8696.93 J to 3984.27 J, a 54.22% shift of the frozen original prediction against the declared 1% spatial budget. Separate quadrature, direct face fluxes and ODE roots confirm the result while all original physical gates pass. Omitting only turbulent-energy advection leaves 99.9845% of the spatial discrepancy, so that added generator is not its main cause. The two-cell grid represents twice the circulation-mode kinetic energy of the finer grids; the control is not renormalized. Four and eight cells agree on that energy, yet their useful responses differ by 7.82% of the frozen four-cell effect, also above a separately declared 1% reference screen. The eight-cell response is 3672.61 J. All eight new local roots retain the original physical criteria and independent moment checks. The three cycles cost 2.07 guarded seconds at 87.88 MiB peak, with no native model steps or automatic differentiation. Discrete derivative and paired-time successes remain valid in their recorded scopes. This one smooth continuation neither identifies a unique continuum problem nor establishes spatial convergence. The [continuum cap and capped-moment reference](../../benchmarks/results/optimization-continuation/background-capped-transport-decision-v1.json) now rules out further refinement of that fixed continuation under the uncapped law. Its exact initial free-length/cap maximum is 1.0061155, exceeding the original strict limit of 1 at the lowest interface. Independent quadrature and conditional CN reconstruct the saved two- and eight-cell initial-or-mean cap measures. The field, control and criterion are retained. Exact isolated capped energy/work/heat moments agree with independent integration through cap release; the old viscosity-from-mean-energy formula is invalid in that regime. A separate coupled reference integrates energy, viscosity and heat moments with the actual capped/floored constitutive law and saved dissipation flag. It reproduces the earlier eight-cell uncapped root and work, then converges at both original circulation inputs on 32 cells, where the cap is active. All trajectories remain nonnegative, including the initially empty energy cells. The original root, bank, source, mixing-work, inventory and global recovery criteria pass; independent DOP853 and RK45 moment differences are below 5.4e-15. This is a new capped-regime research time formulation, not a passing replacement for the original inactive-cap gate or native TKE time stepping. The first-interval finite effect is 3596.06 J, with no derivative prediction claimed. The three decisions cost 2.89 guarded seconds at 88.52 MiB peak, with two local roots and no native steps or automatic differentiation. The [capped spatial and reference-sensitivity decision](../../benchmarks/results/optimization-continuation/background-capped-spatial-sensitivity-decision-v1.json) now passes the separately declared 32-to-64-cell capped-reference screen. The original useful circulation effect changes from 3596.06 J to 3587.96 J, a 0.2252% shift of the frozen coarse effect against 1%. Independent point-work discrepancies stay below 0.00012 J against a 0.01 J budget, with the original physical criteria retained. This remains a paired screen. An implicit reference sensitivity through the capped moments and coupled mean coefficients then passes the original signed radii, coefficient/work finite-difference tolerances, Taylor threshold and useful-prediction criterion. The +0.001 effect is 3587.96 J against 3585.76 J predicted, a 0.0615% error against 10%; Taylor orders 1.9992–2.0008 exceed 1.8. Advected-tracer changes enter both the CN predictor and its incoming stratification. The failed incomplete reference control chain is retained; the correction reuses the unaffected coefficient Jacobian and saved ordinary states. Scalar root-adjoint agreement is reference evidence, not a native full-state adjoint claim. The three decisions cost 10.34 guarded seconds at 411.02 MiB peak, including failure and repair, with five new local roots and no native model steps or automatic differentiation. The [symmetric spatial and first-limit result](../../benchmarks/results/optimization-continuation/native-symmetric-spatial-first-limit-decision-v1.json), earlier zero-V/meridional linear-EOS records, [zero-forcing quadratic result](../../benchmarks/results/optimization-continuation/quadratic-native-decision-v1.json), [nonlinear refinement](../../benchmarks/results/optimization-continuation/quadratic-refinement-decision-v1.json) and [signed boundary correction](../../benchmarks/results/optimization-continuation/quadratic-surface-decision-v1.json) retain their scopes and original failures. The [heated nonlinear decision](../../benchmarks/results/optimization-continuation/quadratic-heated-decision-v1.json) now verifies the corrected positive-heated quadratic-EOS2 composition through one H. All 163 physical-field differences, independent centered-boundary/conversion/source/CN/funding derivatives and four new physical audits pass at the original signed scales. Predicted/actual useful changes are 2,037.37411/2,038.41777 J, a 0.05123% error below 10%; both Taylor orders exceed 2.0002 against 1.8. A fresh heated-case reverse has 164 finite input cotangents, exact 176-field replay and a 4.71e-11 J contraction discrepancy. Its own finer native response is 2,032.18707 J, a -6.23070 J shift with a separate 0.04 J point allowance, below the frozen 20.37374 J budget. It agrees with the independent reference within 0.00015 J. Uniform time halving at the identical duration gives 2,038.65965 J, a +0.24189 J shift with a separate 0.06 J allowance. Original startup/subsequent momentum phases, complete histories, strict stores, signed-boundary finite enthalpy recovery, pressure, continuity and free surface pass all six finer physical audits. These are paired screens, not continuum bounds. The five decisions cost 220.79 guarded seconds; combined active effort across the continuation gap is not reliably measured. This completes the promised bounded heated investigation. Stop further short-fixture controls and doublings. The [wind-stage energy decision](../../benchmarks/results/optimization-continuation/quadratic-wind-stage-decision-v1.json) now passes that isolated mechanical boundary test. A designed stress of ±123.779 Pa is an amplified component discriminator, not representative ocean forcing. Native resolved wind work agrees with its independent quadratic calculation. Total mechanical residuals stay within 2.28 J against original component bounds above 6269 J. Stored friction credit passes; post-wind recomputation would misassign about 1.583 billion J. Nine component kernels cost 5.18 guarded seconds, with no new root or complete interval. The [coupled wind decision](../../benchmarks/results/optimization-continuation/quadratic-wind-coupled-decision-v1.json) now verifies two original intervals with constant positive designed stress. The first retains accepted friction/source/thermodynamics; wind changes resolved velocity and the second friction transfer. Extra source of 3.17325 billion J funds 3.75532 million J extra mixing and 13.1447 million J dissipation; 3.15635 billion J remains physical TKE. All 128 background columns limit in the second interval with strict nonnegative stores. Independent full physical audits and separate wind/other-momentum/pressure work pass. Three missing intervals cost 38.22 guarded seconds with no AD. This completes the short wind/source composition, without a wind sensitivity or numerical-accuracy claim for that effect. Stop synthetic-fixture extensions. The [saved global demand decision](../../benchmarks/results/optimization-continuation/global-saved-tke-demand-decision-v1.json) identifies a relevant global demand: 99.9385% of retained endpoint negative-energy deficit lies in incoming-stable/nonpositive-TKE cells, where vertical mixing supplies 99.9892% of positive debits. Exact archived source branches, phase, W volumes and original TKE/EKE budgets pass independent reconstruction. Captured credits include surface correction and nonlinear conversion; neither is adopted as a replacement physical supply. The diagnostic costs 0.41 guarded seconds with no ocean steps. It does not establish accumulated cause or a valid initialization. The [actual-column EOS5 energy decision](../../benchmarks/results/optimization-continuation/eos5-column-increment-decision-v1.json) verifies that prescribed floors set both coefficients on all 13,364 qualifying wet nodes. In one actual 14-level EOS5 column, ordinary enthalpy subtraction, rounded endpoints and a quadratic-style centered conversion miss the original 464.88 J bound by 16.87 million, 11,450 and 6,242 J respectively. A separate preserved-increment/high-low-carry and path-integrated conversion mechanism reduces finite-energy error to 0.0056 J; independent buoyancy-work error is 0.000043 J against 0.01 J. All original recovery, inventory and point-work criteria pass for that isolated demand calculation. Three decisions cost 6.00 guarded seconds including a retained missing-dependency failure. No funded rollout, portable native implementation or derivative claim follows. The [actual-column funding decision](../../benchmarks/results/optimization-continuation/eos5-column-funding-decision-v1.json) now verifies that operator-level funding with exact resolved-KE withdrawal and finite EKE debit. The selected common heat-profile fraction is 0.11834% at the 86400 s consumer clock and 5.68023% at 1800 s, with the same 1800 s source. Their factor of 48 follows the fixed-operator coefficient-times-clock identity. Strict stores and all original energy/precision gates pass. Finite source credit is only 0.46757% of full-profile work; granting all captured positive legacy credits, including unadopted correction/conversion, raises the accounting bound to only 4.82349%. Internal redistribution alone cannot supply that full demand under fixed powers. These two decisions cost 4.76 guarded seconds, with no native integration or AD. The [prognostic-column decision](../../benchmarks/results/optimization-continuation/eos5-column-prognostic-decision-v1.json) now verifies one prognostic actual-column EOS5 root with concurrent energy transport/dissipation and explicit clocks. Root residual is 1.23e-15; finite-energy error 0.000019 J and independent point-work error 0.000001 J meet original bounds. Viscosity remains at its floor; a checked frozen-system comparison bounds raw viscosity below 1.8% of activation, so that result does not establish changing friction production. An unchanged positive-energy 170E/54S profile supplies active viscosity, but its bounded solve exhausts 64 conditionals before the original 1e-13 root-iteration criterion. All completed stages remain nonnegative; no active-feedback physical pass follows. Three decisions cost 12.63 guarded seconds. The [active-friction reference decision](../../benchmarks/results/optimization-continuation/eos5-active-feedback-decision-v1.json) now resolves that obstacle. Independent integration exposed mean-viscosity mapping error at floor crossings. Event-resolved propagation of the same law, with certified branches and independent 80-digit checks, reduces relative mapping error to 4.01e-17. The active-profile root converges within 64 completed maps at residual 1.94e-16. Reusing its saved state completes all original physical, moment, bank, finite-energy and point-work checks. Viscosity-excess friction credit is 124.23 million J; global energy residual is -0.000383 J against 464.88 J and work-reference error is 0.000059 J against 0.01 J. Observer and recovery failures are retained; no energy, forcing, criterion or evaluation-cap change was made. Six decisions in this activation cost 36.65 guarded seconds. This is one coupled actual-column reference, not native/global or time-accuracy support. The [native-history decision](../../benchmarks/results/optimization-continuation/eos5-prandtl-history-decision-v1.json) identifies one intermediate native Prandtl branch after carrying generated friction history. The exact added branches match 161 archived-native coefficient cases, with maximum heat-coefficient discrepancy below 2e-19. History-aware events agree with independent 80-digit propagation to 4.08e-17 relative mapping error and retain the zero-history result. The source-limited heat coefficient changes 5.51% at one endpoint depth; this is a constitutive diagnostic, not a new trajectory or temporal error. Three decisions cost 2.49 guarded seconds with no new root, ODE or AD. The [actual-column temporal decision](../../benchmarks/results/optimization-continuation/eos5-column-temporal-decision-v1.json) passes that paired screen with the native histories carried forward. Two 900 s/43200 s halves differ in mixing by 1.95583 billion J, or 0.07319% of initial physical TKE, below the frozen 26.72195 billion J limit. Heat, friction, conversion, finite enthalpy and final TKE also pass. All original physical, bank, root, moment, finite-energy and point-work checks pass independently at both halves. Adapter/cache-selection failures are retained; the converged first root was reused with immutable state/residual checks. The temporal experiment costs 15.74 guarded seconds including failures, within its original 120 s cap. This is a reference paired screen, not a convergence-order, continuum or native capability claim. The [native conditional decision](../../benchmarks/results/optimization-continuation/eos5-native-conditional-decision-v1.json) reproduces the accepted actual-column mixing means with a fully native conditional calculation and original root, independent moment, event, energy-source, conservation and work-precision criteria. A direction through all mean coefficients includes native diffusion, EOS5 stratification, shear, transport and background funding. Its forward and reverse variations pass original finite-difference and Taylor requirements and independent 80-digit variational equations. The reverse mixing-work discrepancy is 0.000195 J against 0.01 J. The [native preparation decision](../../benchmarks/results/optimization-continuation/eos5-native-preparation-decision-v1.json) retains the direct-density-subtraction failure and successful density-path repair. The [finite physical-response decision](../../benchmarks/results/optimization-continuation/eos5-native-finite-response-decision-v1.json) now verifies that local implicit response against four self-consistent physical roots at the original signed trial sizes. Independent physical and precision checks pass, the predicted mixing change has 0.0500% error, and a matched-duration half-step comparison with updated energy stores and generated source history passes its separately frozen response and inherited allocation criteria. This reaches the declared short-column milestone. It provides neither a continuum error bound nor a longer-term or representative global response. The [published response example](../../benchmarks/results/optimization-continuation/eos5-response-package-decision-v1.json) saves that experimental mean solve and explicit incoming-energy response in draft PR910 at fff4a917. Independent-reference and rejection checks pass on both supported JAX runtimes with fallback/compiled column solvers. The [native energy-response decision](../../benchmarks/results/optimization-continuation/eos5-native-energy-response-decision-v1.json) now verifies finite dynamic-enthalpy and nonlinear-conversion observations through that physical mean adjustment. Native forward and complete implicit adjoint responses agree with independent actual-pressure variations; original signed physical prediction and separately specified matched-time energy-response screens pass. All 16 remote checks passed for the energy calculation at c63b288c in draft PR910. The [native zero-start decision](../../benchmarks/results/optimization-continuation/eos5-zero-start-decision-v1.json) now verifies a separate actual fresh column from exactly zero incoming turbulent energy and source history, using unchanged finite sources. An independent bound accounts for the minimum mixing length within the original moment, work and energy-bank criteria; native physical reconstruction and the original mean residual pass. The [fresh-history time and normalization decision](../../benchmarks/results/optimization-continuation/eos5-fresh-history-decision-v1.json) now advances generated history through both physical half-steps, but the declared time screen fails with a 1.79% mixing change against 1%. A diagnostic history-only counterfactual attributes more than 99.99% of that discrepancy to the history update. Independent shear reconstruction identifies normalization by raw viscosity below its physical floor. The separately defined [native physical-floor-history candidate](../../benchmarks/results/optimization-continuation/eos5-physical-floor-history-decision-v1.json) now passes a direct native conditional with actual generated history, independent propagation and interval barriers, original root/source/bank/energy/work checks, and the same paired time-allocation screens. Exact CN/carry lineage preserves pressure references; changed intermediate diagnostics are independently propagated and included in the energy checks. This completes the scoped physical startup/history milestone for the candidate. The [fresh-column circulation prediction](../../benchmarks/results/optimization-continuation/eos5-fresh-circulation-prediction-decision-v1.json) now passes the complete carried forward/reverse calculation, all original signed physical trials, and the 1% matched-time physical mixing-response screen. Finite predictions err by about 0.1% at the larger perturbation and have resolved second-order Taylor remainders. A near-root trial exposed a combined startup/energy acceptance failure; requiring the original energy bound before acceptance repairs it within the existing iteration cap. The scoped prediction milestone is complete for this candidate. The [guarded empty-column solve](../../benchmarks/results/optimization-continuation/eos5-startup-physical-solve-decision-v1.json) is saved at 856a3f6a in draft PR910 and reproduces independently audited signed physical trials on the supported JAX versions. It rejects the saved energy-invalid near-root before acceptance; startup moments are unchanged. Full remote CI is pending. The [active-column candidate response](../../benchmarks/results/optimization-continuation/eos5-active-candidate-decision-v1.json) now verifies the changed law on the previously tested active column. A new physical root, independent full-law trajectories and coupled variational calculations, complete native adjoint, original signed finite predictions, and unchanged frozen matched-time screens pass. The larger prediction errs by about 0.05%. The [explicit friction-history experiment](../../benchmarks/results/optimization-continuation/eos5-floored-history-public-decision-v1.json) is saved at e4bc54fb in draft PR910. Independent actual-column moments, energy variations and an analytic below-floor intermediate-Prandtl branch pass on the supported JAX variants; existing native base/negative outputs remain bitwise unchanged. Full CI passed at e4bc54fb after a forcing-download retry. The [friction-history interpretation](../../benchmarks/results/optimization-continuation/eos5-historical-shear-decision-v1.json) now verifies the preceding shear and its friction source. The current-viscosity estimate is a lagged surrogate, but Prandtl number ten applies throughout the tested interval and makes thermal mixing identical to using the recorded shear. This case therefore cannot distinguish the physical interpretations. The [unclipped physical-column admission](../../benchmarks/results/optimization-continuation/eos5-unclamped-admission-decision-v1.json) identifies an unchanged 98°E/66°S four-level profile and aligns its water state with stored friction. Its first physical step passes the original independent checks and creates causal column history. At the next start, using current viscosity or the reconstructed preceding shear gives different Prandtl numbers, so a physical comparison is now informative. The [physical friction-history comparison](../../benchmarks/results/optimization-continuation/eos5-unclamped-history-comparison-decision-v1.json) now verifies both energy-balanced solutions from that same incoming state: retaining preceding shear reduces mixing work by 13.13%. A research event repair handles the independently confirmed upward crossing of the background-diffusivity threshold. The [matched-time friction-history decision](../../benchmarks/results/optimization-continuation/eos5-unclamped-time-and-prediction-decision-v1.json) finds a 7.26% matched-time miss when the stored power is divided by current viscosity. A controlled replay identifies the midpoint power refresh as the main cause. Carrying preceding shear passes with normally updated history, a 0.11% baseline shift and a 0.30% shift in the signed response to incoming turbulent energy. Full-step finite predictions pass. The conclusion applies to the tested column and clocks. All16current-head PR910 checks passed after one forcing-download retry; the original failure is retained. The original native time failure remains negative. A conservative source-rounding bound repair is saved at a5fa19e5 in draft PR910, with all physical outputs preserved; new-head CI is pending. Full Veros-step and broader-control derivatives remain unverified. Representative source/initialization and global preparation remain open. The [numerical continuity repair](../../benchmarks/results/optimization-continuation/continuity-prefix-ci-repair-decision-v1.json) remains in open PR #887 at cc35f539. Its [terminal CI record](../../benchmarks/results/optimization-continuation/continuity-production-ci-v7.json) confirms all 16 checks succeeded, including both JAX runtimes; nothing was merged. Research physics is not deployed. All protected sources, original cases and failures remain preserved. No broader-control, inference, boundary-continuity or adoption claim follows. No prior funding/time, nonlinear or global claim transfers automatically. Ordinary-native Taylor failure and physical adoption remain open. No Taylor threshold, scheme or useful-point admission changes. All-zero/multiple-empty exclusions, original hour failures, tiny-signal precision floors and nonlinear/global limits remain.

Broader boundary products, background source interpretation and nonlinear/global
support remain open.

A separate [finite-energy boundary test](../../benchmarks/results/optimization-continuation/native-finite-energy-boundary-verification-v1.json)
verifies strict-side physical states and derivatives for the hourly discrete map.
The limited branch includes a `1e-10` safety factor, so the observed shrinking
finite jumps do not establish exact continuity. The hourly energy allocation
remains temporally inaccurate; this test does not establish a resolved physical
transition or global turbulence support.

[Neutral/TKE investigation](../design/tke-gradient-investigation.md),
[continuation studies](../design/optimization-continuation.md#public-positive-energy-diffusion-policy),
[startup sign verification](../../benchmarks/results/optimization-continuation/global-partial-energy-sign-verification.json),
[long-budget audit](../../benchmarks/results/optimization-continuation/public-tke-long-budget-validation.json),
[matched forward comparison](../../benchmarks/results/optimization-continuation/public-tke-ten-year-forward-comparison-current/result.json),
[signed-energy reconstruction](../../benchmarks/results/optimization-continuation/tke-admissibility-reconstruction.json),
[formulation decision](../design/neutral-tke-formulation-decision.md).

### 4.4. Geometry references, conservation, and a diagnostic that cannot answer its question

**Related cells and question.** Cells 21–25 and 31–35 require physically aligned
references. Geometry design also requires a transport objective that can respond
in the intended regime. Are the comparisons conservative, and does the proposed
observable actually measure sustained exchange?

**Experiments and status.** Reference-domain audits identify the 10 km closure
grid shifts and lead to the five corrected cases above. Remap experiments
identify and correct coincident-face constant-tracer derivative defects.
Partial-cell TKE/EKE transport, diffusion, and energy-remap components have
independent budget and derivative checks. Adjusted annual geometry fixtures
exercise native coarse/fine errors, implicit products, and forward climates.
These component results retain configuration restrictions and do not complete
the global adjusted cells.

A separate basin preflight reconstructs native continuity. Signed flow across
a whole closed-basin section measures free-surface storage change plus solver
defect. Its exact equilibrium value and complete annual mean vanish. In the
original four-level basin geometry controls, the largest allowed channel opening
is also only 164.87 m, below even a relaxed half-top-layer bound of 185.20 m,
so every admissible opening realizes as a closed discrete passage.

A distinct 12 × 12 × 16 two-reservoir passage with 50 m layers realizes openings
up to 300 m. Its ordinary four-hour responses give paired exchange of 0.0558,
0.2322 and 0.5286 Sv at sill depths 100, 200 and 300 m. Independent saved-array
reconstruction verifies endpoint exchange, tracer inventories and free-surface
storage balances. Rounding fractional openings changes excavated volume, so no
equivalent continuous/discrete design is certified. The original stratified-rest
check fails and remains failed. Controlled diffusivity and uniform-temperature
experiments identify mixing-driven density adjustment, and two compatible
zero-flux controls pass the unchanged rest tolerance. An independent column
solve reproduces the first mixing change. These studies use 272 ordinary steps
and no derivatives. They establish a realizable finite-response study family,
with geometry AD, refinement, remap and optimization still open.
[Passage verification](../../benchmarks/results/optimization-continuation/passage-native-verification.json),
[separate grid/passage specifications](../design/geometry-study-specifications.md).

A version 2 passage initializes volume averages of the same physical tracer
field on matched partial and whole-cell grids. Its 175 m sill retains `7e10 m³`
excavation volume and `7e6 m²` entrance area at all three resolutions. Native
paired-exchange JVP/VJP agree at `0.00221084665569337 Sv/m`; 93 endpoint fields
replay bitwise and all 83 floating carry gradients are finite. Every transport
and storage diagnostic passes ordinary differences at 1, 0.3 and 0.1 m. Useful
±20 m predictions pass their declared finite-change gate. Uniform rest,
conservation and timestep refinement also pass.

Physical resolution remains inadequate: paired exchange is 0.18348, 0.33579
and 0.59267 Sv on the coarse, 2× and 4× grids. The finer pair differs by
43.34%, failing the declared 10% gate. Optimization is deferred; no converged
physical exchange or unique explanation of that spatial dependence is established.
A later [matched zero-mixing rest reconstruction](../../benchmarks/results/optimization-continuation/passage-stratified-rest-verification.json)
finds an additional implementation limitation. Physical partial-cell density
averages combined with nominal pressure quadrature produce a coarse initial
force of `1.0239e-7 m/s²` and four-hour speed of `0.00126421 m/s`; both
whole-cell refinements stay exactly at rest. Independent reconstruction reproduces
the force from a horizontally uniform linear density profile. This identifies
a rest-balance defect, without explaining the complete driven-flow refinement
or validating a changed pressure/enthalpy formulation.
A [separate shared-face pressure experiment](../../benchmarks/results/optimization-continuation/passage-pressure-verification.json)
then passes stratified rest, all native products/replay, ordinary differences,
useful depth predictions and timestep refinement. Its fine-pair transport error
remains 43.30%. This energy-disabled linear-EOS candidate resolves the rest
inconsistency in its declared scope while leaving transport spatially unresolved;
it changes no production formulation or original experimental outcome.
A [common-timestep axis comparison](../../benchmarks/results/optimization-continuation/passage-resolution-axes-verification.json)
finds 43.2% paired-exchange changes under horizontal refinement and 1.69–1.74%
under vertical refinement. Horizontal resolution dominates these tested pairs;
this does not establish a unique physical cause or converged passage flow.
A [separate 40 km smooth-front comparison](../../benchmarks/results/optimization-continuation/passage-smooth-front-verification.json)
retains the same total initial heat and salt. Independent initial force resolution
and endpoint balances pass. Paired exchange changes from 0.120698 to 0.158226 Sv
under horizontal refinement, a 23.72% discrepancy against the retained 10% screen.
Smoothing reduces the measured dependence but is insufficient to resolve this
revised physical initialization. Both sharp and smooth failures remain recorded.

A [separate coupled along-passage refinement](../../benchmarks/results/optimization-continuation/passage-anisotropic-coupled-cpu-v1-decision.json)
uses 2.5 × 5 km cells and matches all three sections at 175 m within 0.496%.
An [independent uniform 5 m vertical realization](../../benchmarks/results/optimization-continuation/passage-uniform-depth-changes-cpu-v1-decision.json)
passes all 27 endpoint comparisons and reproduces all nine finite transport
changes from 175 to 195 m within 8.47%. The changes from 175 to 155 m
exceed the 10% screen at both entrances. Native derivative verification
fails at 155 m and again at 195 m. At 195 m all six endpoint pairs preserve
velocity signs and the paired selector. Prescribing the baseline internal
convective diffusivity schedule removes 99.96% of the east-entrance
directional error norm at 0.1 m. That conditional result isolates the
convection switch at the tested radius. The native derivative and fitting
gates remain open. [Tangent comparison](../../benchmarks/results/optimization-continuation/passage-anisotropic-tangent-195-cpu-v1-decision.json)
· [Convection attribution](../../benchmarks/results/optimization-continuation/passage-195-convection-control-v1-decision.json)

The GPU worker costs 345.1 seconds at 1748 MiB host RAM. Its initial startup
storage-diagnostic failure is retained, and a corrected pressure-history
diagnostic passes a native regression without changed dynamics or tolerances.
These are distinct fixed-basin initial-value problems, rather than an excavation
event that redistributes one common ocean.

A separate [component-pooling discriminator](../../benchmarks/results/optimization-continuation/wet-component-policy-decision-v1.json) finds that documented
domain pooling changes an untouched disconnected basin despite preserving global
inventories. An explicitly selected component policy now preserves each target
basin's histories and untouched fields, with the original default reproduced
exactly. Local geometry derivatives, ordinary differences, rest and two-step
checkpoint/locality checks pass. A separate [native closed-water decision](../../benchmarks/results/optimization-continuation/wet-closed-water-decision-v1.json) adds native
linear-free-surface water conservation to the explicit component policy. The
30 billion m³ opening volume is balanced by a 1.829268 m surface drop from zero
height; all pressure histories close independently within roundoff. Native
reference-volume tracer/momentum maps and defaults remain unchanged. Five
focused checks and one two-step trajectory/checkpoint variant pass. Energy and
external excavation work remain unverified before a physical common-ocean event.
The [saved energy decision](../../benchmarks/results/optimization-continuation/wet-event-energy-decision-v1.json) finds a 1.7931e15 J increase in native
KE/enthalpy/surface energy in the first zero-height history, while the distinct
reference-density gravitational contribution decreases by 1.10255e16 J.
Independent equations reproduce all-history changes and exact untouched controls.
The diagnostics do not establish total variable-density or sediment/excavator
work. A zero-work, unforced excavation interpretation is rejected; physical
event adoption awaits a separately specified and validated storage/work model.
This numerical foundation does not resolve the passage refinement failures.
[Matched passage reconstruction](../../benchmarks/results/optimization-continuation/passage-response-verification.json).

A separate fixed-domain global grid study now holds bathymetry and physical
salinity-restoring conductance fixed while varying fifteen vertical widths.
It compares T/S on four fixed depth intervals in two fixed regions, using exact
spherical area intersections. Six finite coordinate changes retain depths,
topology and nine history inventories. Independent long-double quadrature
reproduces the profiles within `5e-14`. This addresses measurement movement as a
possible source of apparent improvement.

An independently constructed 180 × 80 × 30 native reference then supplies the
actual one-day objective. Its checkpoint adjoint agrees with JVP, and ordinary
differences pass at 0.003 and 0.001. The 0.01 failure remains recorded. Moving
the coordinate from 0.05 to 0.25 lowers the one-day reference discrepancy by
about 14%, without fitting. A forward-only continuation freezes profiles at days
10, 20 and 30. All per-step CFL screens pass, with maximum 0.158, and independent
profile reconstruction agrees within `8e-15`. This continuation takes 80.3
guarded seconds at 1616 MiB host RAM.

The thirty-day coarse objective passes native transpose and all 121 bitwise
endpoint comparisons, with finite gradients in all 108 floating carry fields.
JVP and VJP are 0.102340708998 and 0.102340709001. Ordinary derivatives are
0.08905, 0.09798 and 0.13017 at scales 0.01, 0.003 and 0.001; all four
regional T/S groups also fail at every scale. The original worker stopped before fitting or useful finite design changes. The worker costs 298.9 seconds at 3203 MiB host
RAM with GPU checkpoints. A separate 22.8-second probe reproduces the smallest
failed pair bitwise and finds identical ice masks throughout all thirty steps.
It excludes ice-mask switching for that pair. A subsequent
[convection-activity and prescribed-schedule investigation](../../benchmarks/results/optimization-continuation/fixed-grid-convection-ablation-verification.json)
finds changed convective-diffusivity masks, but suppressing that feedback while
preserving all 121 baseline fields and the tangent still fails the two original
scalar difference gates. This mechanism alone is insufficient. A separately configured original-model
[smaller-radius test](../../benchmarks/results/optimization-continuation/fixed-grid-original-radius-verification-v2.json)
passes the unchanged scalar and profile tolerances at `1e-6` and `3e-7`; the
original three failed scales remain part of the record. A subsequent [lower-bound trial](../../benchmarks/results/optimization-continuation/fixed-grid-original-endpoint-verification.json)
reduces the original baseline score by 5.62%, while the upper bound worsens it
by 11.19%. At the lower bound, [independent candidate verification](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-saved-verification.json)
confirms native product agreement and replay, but all three original finite-
difference scales fail for the scalar and four profile groups. A separate
[candidate local-radius reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-radius-v1-verification-v2.json)
passes the complete 30-day scalar/profile checks at `3e-7` and `1e-7`. At the
larger feasible step, the local tangent predicts a score increase and the
observed score falls. A quadratic trained on smaller positive steps predicts
6.2 times the observed decrease at the lower bound and the wrong sign at the
original audit point. Even the best rescaling of the local tangent exceeds
the comparison allowance in each profile group at both points and steps.
Fitting remains precluded by the original numerical stopping rule.
[Finite-prediction verification](../../benchmarks/results/optimization-continuation/fixed-grid-finite-prediction-v1-verification.json)
[Fixed physical observation verification](../../benchmarks/results/optimization-continuation/fixed-grid-native-verification.json),
[one-day scientific gate](../../benchmarks/results/optimization-continuation/fixed-grid-reference-verification.json),
[frozen thirty-day reference](../../benchmarks/results/optimization-continuation/fixed-grid-reference-thirty-day-verification.json),
[thirty-day coarse reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-thirty-day-verification.json),
[ice-mask reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-ice-gate-verification.json).

**Main finding.** This particular adjusted basin observable cannot demonstrate
an increase in sustained exchange, and its original channel family cannot
realize an open passage. These are restrictions of the fixture and objective.
They do not exclude transient basin responses, differently resolved passages,
or global geometry design. Physical alignment, common integration measures,
and the realized geometry must be part of the experiment specification.
[Reference-domain audit](../../benchmarks/results/optimization-continuation/reference-domain-alignment-audit.json),
[geometry preflight](../../benchmarks/results/optimization-continuation/geometry-preflight-corrected/products.json),
[energy-remap verification](../../benchmarks/results/optimization-continuation/wgrid-energy-remap-completion.json),
[geometry continuation](../design/optimization-continuation.md#independent-finite-geometry-references).

### 4.5. Primitive checks around the geometry adjoint discrepancy

**Related cells and question.** Cell 32 fails a strict native transpose gate.
Can isolated pressure products, solve accuracy, or an execution-boundary change
explain that failure?

**Experiments and status.** Compiled CPU/GPU pressure regressions, saved-geometry
pressure products, and an independent sparse-LU oracle pass their declared
checks. Tightening relative pressure-solve admission leaves the native physical
tangent unchanged. The LU oracle changes its contraction by only `-3.55e-14`.
Some requested reverse probes stop at resource admission and return no result.
The smaller salinity and suffix experiments in cell 32 retain the full-step
failure while finding an agreeing factored reverse on the selected ray. Later
execution comparisons find that projecting a full-input gradient to salinity
also gives the agreeing salinity array. Disabling backend optimization repairs
the measured full-state one-step contractions without changing the saved primal
or tangent. All 21 active-field rays pass the original strict tolerance.

Independent ordinary NumPy execution of the source-verified thermodynamic suffix
adds two-scale differences on previous temperature and salinity tendencies.
All 124 endpoint fields agree with the native GPU reference under the original
primal criterion. The history differences support the optimization-disabled
reverse and exclude the original gradients, with a salinity-history discrepancy
of about 2.15%. Their linear Adams–Bashforth dependency identifies different
effective cotangents at that boundary, while leaving the responsible operation
unresolved. These inputs extend the tested scope beyond the geometry-control ray.

An observer preserving all 124 fields of the failed gradient records accurate
tridiagonal solutions for Redi transpose matrices that differ from the ordinary
ones. Independent solves with those matrices reproduce the wrong tracer-history
gradients. All 6409 substantial effective-diffusivity differences occupy one
flattened lane modulo four. Frozen matrix and differentiated-construction
reductions pass. Observing K33 and its sums instead changes the full gradient to
the agreeing backend-opt0 array, so it cannot retrospectively identify K33 in the
failed execution. Both tested identity barriers leave the failure unchanged.

**Main finding.** The passing pressure and primal checks narrow what is known
without identifying a unique failing primitive or compiler transformation. The
optional public reverse-only compilation workaround passes a new native regression
whose unchanged independent dense tracer oracle rejects the original salinity-history
gradient. All 93 targeted tests pass. The public thirty-day inverse composition
with device checkpoints passes all three native windows and the complete objective,
matching host-reference boundary fields and gradients bitwise. Its guard takes
181.4 seconds at 3703 MiB peak host RAM and 4.49 GiB active GPU buffers, excluding
additional allocator reservations. A controlled sixteen-payload storage test saves
1032 MiB of peak host RAM. These runs do not establish a matched whole-workflow
performance gain. Compiler mechanism, broader caller scope and useful finite-update
validation remain open. Resource-stopped probes supply a cost
limit for that attempt, not evidence for or against the missing derivative.
[Pressure/JVP verification](../../benchmarks/results/optimization-continuation/geometry-gpu-pressure-jvp-verification.json),
[pressure accuracy](../../benchmarks/results/optimization-continuation/geometry-pressure-accuracy-verification.json),
[LU oracle](../../benchmarks/results/optimization-continuation/geometry-pressure-lu-verification.json),
[backend execution reconstruction](../../benchmarks/results/optimization-continuation/geometry-backend-execution-verification.json),
[history-input verification](../../benchmarks/results/optimization-continuation/geometry-history-probe-verification.json),
[composition reconstruction](../../benchmarks/results/optimization-continuation/geometry-backend-composition-verification.json),
[public API acceptance](../../benchmarks/results/optimization-continuation/device-checkpoint-api-acceptance.json),
[public device composition](../../benchmarks/results/optimization-continuation/geometry-public-device-checkpoint-verification.json),
[coefficient replay reconstruction](../../benchmarks/results/optimization-continuation/geometry-coefficient-replay-reconstruction.json),
[Redi observer verification](../../benchmarks/results/optimization-continuation/geometry-redi-observer-verification.json).

### 4.6. Statistical response beyond periodic basin fixtures

**Related cells and question.** Cells 5, 10, 15, 20, 25, 30, and 35 ultimately
need the derivative of an invariant distribution. Can a statistically bounded
trajectory derivative be internally correct yet omit a resolved part of that
distribution's response?

**Experiments and status.** A one-dimensional expanding-circle-map experiment
has independently derived full responses of `-0.5` and `-1`. At 65,536 steps,
bounded shadowing gives approximately `0.00012` and `0.00169`, despite passing
its transpose and continuity checks. Independent forward estimates are
`-0.4988 ± 0.0057` and `-1.0058 ± 0.0056`, where the uncertainties are standard
errors. Density-equation methods and analytic references agree, and all forty
benchmark checks pass.

A separate two-dimensional invertible-map experiment compares independent
nonintrusive tangent and adjoint shadowing prototypes, NILSS and NILSAS.
Both resolve known conjugacy responses of `-0.5` across changed seeds, windows,
and segment lengths. All 54 comparison checks pass. The separate expanding-map
stress test continues to expose an omitted response contribution.

**Main finding.** Agreement of a tangent and adjoint does not establish that an
estimator computes the full invariant response. These are reference dynamical
systems, with no ocean steps. Combined with the failed global drift screens in
cell 35, they leave stationary ocean sampling, unstable-subspace cost,
phase/neutral conventions, and a validated scalable full-response estimator
as prerequisites for chaotic-ocean conclusions.
[Feasibility study](../design/chaotic-response-feasibility.md),
[full-response benchmark](../../benchmarks/results/optimization-continuation/chaotic-full-response/result.json),
[NILSS/NILSAS comparison](../../benchmarks/results/optimization-continuation/nonintrusive-shadowing-comparison/result.json).

### 4.7. Noisy annual prediction admission

A separate proposed pilot uses correlated noisy T/S profiles at days 120, 240
and 360 to constrain three mixing/wind controls, with transports and days 390–480
withheld. Preserved annual TKE states fail the nonnegative-energy screen, so the
new numerical investigation uses externally prescribed positive mixing and no
prognostic TKE/EKE/IDEMIX. Its fresh 360-day preparation is frozen during the
response. Profile errors remain 0.05 K and 0.02 g kg⁻¹, correlated over 400 m and
120 days. Prior control standard deviations remain 0.30, 0.30 and 0.35.

The complete annual tangent and selected checkpoint pullback agree, and all
three 120-day device-checkpoint windows replay observations exactly. Independent
isopycnal-control differences nevertheless fail every initial all-profile gate
from `0.003` through `0.0001`. The initial guard costs 665.8 seconds at 3137 MiB
host RAM, 2.02 GiB active GPU buffers and a 4.00 GiB allocator pool.

A separate forward-only probe retains the failed admission and all physical,
noise and prior choices. Its six prior-axis changes have linear prediction errors
of 0.0051–0.2273 times the assumed profile-noise RMS, passing the predeclared
0.25 screen. Finer isopycnal differences agree in all twelve groups at `3e-6`
and `1e-6`, with Taylor order 1.99. Vertical-mixing differences also agree, but
their Taylor remainder plateaus near `1.3e-9`, above the fixed `1e-10` floor.
That gate fails. The probe costs 169.1 seconds at 1268 MiB, with no new AD products.

This defers derivative-based noisy fitting at the declared budget. It establishes
neither a wrong vertical derivative nor an error material to the observations.
The original failed scales remain failed, and the prior amplitudes have not been
reduced. Numerical error attribution and complete fitted-point validation are
still required before a noisy inference claim. No noisy fit or withheld forecast
was performed.
The [subsequent annual activity replay](../../benchmarks/results/optimization-continuation/annual-convection-activity-verification.json)
retains every original observation bitwise and finds identical convective
activity for the vertical ±1e-6 pair. This excludes that switch at this scale
without resolving the Taylor floor or the larger-scale isopycnal failures.
An [independent sparse-LU annual comparison](../../benchmarks/results/optimization-continuation/annual-pressure-lu-verification.json)
retains the approximately `1.3e-9` floor despite accurate pressure residuals and
agreement with the original baseline/product. A separate
[annual ice reconstruction](../../benchmarks/results/optimization-continuation/annual-ice-activity-verification.json)
finds identical forcing masks for this pair. These exclude the tested mechanisms
as sufficient explanations and leave numerical admission open.
The [forward-only compilation comparison](../../benchmarks/results/optimization-continuation/annual-forward-opt0-verification.json)
leaves all 125 baseline fields and the four original tiny-scale perturbed
observations bitwise unchanged, retaining the failed floor. It supplies no new
annual derivative acceptance or noisy fit.
A [separate neutral-source reconstruction](../../benchmarks/results/optimization-continuation/annual-neutral-activity-verification.json)
finds identical stable predicates for the same pair. Its coefficient parity is
close but not bitwise; five archived extended-arithmetic samples also preserve
signs with tiny coefficient differences. These local comparisons supply no
annual error bound and leave the Taylor floor unresolved. The resource-stopped
first attempt and bounded negative-response continuation are preserved.
The [time-resolved reconstruction](../../benchmarks/results/optimization-continuation/annual-local-defect-verification.json)
reproduces the original values and tangent. At its selected day-250 input,
[the frozen native step](../../benchmarks/results/optimization-continuation/annual-frozen-step-verification.json)
has verified quadratic curvature with order 2.00004. Its resolved local scales
`3e-7` and `1e-7` nevertheless retain a
[full annual remainder](../../benchmarks/results/optimization-continuation/annual-curvature-range-verification.json)
of `1.32e-9` and `7.78e-10`, with order 0.478. All twelve finite-difference
profile groups pass. Local curvature range alone therefore does not explain
the annual failure. Further smaller-scale trials under this hypothesis are closed;
no noisy fit or withheld prediction follows.
A [separate arithmetic candidate](../../benchmarks/results/optimization-continuation/annual-eos-anomaly-verification.json)
uses derivatives of the existing stable density-anomaly expression. Although
sampled EOS derivative errors improve substantially, its annual remainders remain
`1.29e-9` and `1.26e-9`, with order 0.01634. Every profile difference passes;
the complete Taylor gate remains unresolved and no production change is adopted.
An [AD-free CPU comparison](../../benchmarks/results/optimization-continuation/annual-cpu-curvature-verification.json)
retains symmetric remainders `9.93e-10` and `5.97e-10`, with order 0.46345.
Accelerator arithmetic alone is insufficient to explain the annual floor.
Its reused ordinary baseline is verified independently; the separately failed
strict CPU tangent-primal replay remains open and no CPU derivative is admitted.
The [native increment reformulation](../../benchmarks/results/optimization-continuation/annual-tracer-increment-verification.json)
preserves the ideal conservative implicit equation while reducing absolute-tracer
roundoff. Independent kernel controls precede its full annual comparison. The
vertical-control response passes every profile group and has Taylor order 1.87621,
with remainders `9.06e-10` and `1.15e-10`. This is a separate numerical candidate;
isopycnal subsequently passes with order 1.99466, but wind remains unresolved.
Larger amplitudes cross convection/ice sets; corrected affine observations still
fail weak groups at 3e-6 with no mask changes. A [salinity-advection arithmetic comparison](../../benchmarks/results/optimization-continuation/annual-salt-advection-verification.json)
also fails those weak groups without convection/ice changes. Its improved
source precision is insufficient for the annual response. Native transpose,
useful changes and inference gates remain required, with original criteria and
failures preserved. A separately configured extended-precision ordinary reference
passes its [independently audited five-call preflight](../../benchmarks/results/optimization-continuation/annual-extended-native-preflight-saved-v1.json),
including archived native-output comparisons and sampled linear systems. Its
`longdouble` has 63 mantissa bits on this platform, and the short preflight does
not establish the full annual wind response or admit fitting. Independently
verified baseline segments extend through [day 120](../../benchmarks/results/optimization-continuation/annual-extended-baseline-prefix-saved-v1.json),
[day 240](../../benchmarks/results/optimization-continuation/annual-extended-baseline-continuation-saved-v1.json)
and [day 360](../../benchmarks/results/optimization-continuation/annual-extended-baseline-continuation-saved-v2.json).
Selected checkpoints and linear systems were reconstructed; daily budgets remain
recorded monitors because their raw inputs were not saved. The baseline's
[convection signs](../../benchmarks/results/optimization-continuation/annual-extended-wind-lineage-v1.json)
match the native wind-tangent trajectory on the compared wet interfaces.
Independently verified extended wind pairs pass all four day-120 profile-group
tolerances at [±3e-6](../../benchmarks/results/optimization-continuation/annual-extended-wind-day120-pair-saved-v1.json)
and [±1e-6](../../benchmarks/results/optimization-continuation/annual-extended-wind-day120-pair-1e6-saved-v1.json).
The [full-year reconstruction](../../benchmarks/results/optimization-continuation/annual-extended-wind-full-response-saved-v1.json)
passes all twelve profile groups at both original scales. Its Taylor remainders,
`6.25e-10` and `6.94e-11`, straddle the original `1e-10` order-resolution floor
and absolute threshold, so the declared Taylor decision still fails. The saved
convection and ice activity matches on compared wet support, while neutral
branch identity is unverified. This is a separate wider ordinary reference; the
original binary64 failures remain part of the record.

The [revised-scale ice-crossing reconstruction](../../benchmarks/results/optimization-continuation/annual-ice-crossing-decision-v1.json)
replays 21 baseline days from the verified day-150 state to recover the missing
input-day172 thermal state. Archived extended observations match bitwise, and
independent inventory, forcing, ice/eligibility, T/S-profile and local staged
budget checks pass. Baseline temperature lies 2.617e-7 K below freezing, while
the separate -6e-6 path lies 5.400e-9 K above. Both raw heat fluxes cool; suppressing
only baseline cooling creates an isolated 0.05095 K/day source difference. This
is a local switching diagnosis, not a full coupled forecast or an explanation
of the original smaller-scale Taylor floor or neutral branches.

A separate frozen sensible-heat cap reduces the local impulse to 5.400e-9 K and
passes an independent 80-digit source-stock calculation. It changes five/six
cells and boundary heat exchange by 23.61/34.80 TW, so it remains a changed-physics
candidate. It does not model a latent-heat ice reservoir.

The [coupled heat-cap/source-limit decision](../../benchmarks/results/optimization-continuation/annual-ice-heat-cap-coupled-decision-v1.json)
verifies a changed-policy step from each frozen incoming state. Local temperature
separation becomes 2.534e-7 K from 2.671e-7 K, amplification 0.949 against a declared
mechanism bound of 10. Independent heat/salt inventories, local staged balances,
source, weighted observations and all 40 saved linear systems pass. The selected
systems include both pressure/island systems and 36 TDMA profiles; full unsaved
TDMA limits were runtime assertions, and per-system monitor values were cleared.

A separate joint-source counterexample finds a finite salt-restoring jump at cold
temperature and zero raw heat. Negative heat suppresses salt; zero/positive heat
restores its full nonzero flux. The jump persists as the heat probe shrinks, so
zero-heat behavior is a discontinuity rather than merely a derivative kink.
Occurrence on the selected annual path is unproved. Temperature continuity under
strict cooling and the local coupled result retain their scopes.

A separate [prescribed-salt local pilot](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-products-decision-v1.json) treats climatological restoring
as an imposed salinity boundary independent of the cooling cap. Salt jumps are
zero at both shrinking heat probes, with bounded sensible-heat withdrawal. The
saved pair changes 29–30 source cells, equivalent to -2.27/-2.49e-7 g/kg per day
in global mean salinity from this source alone. There is no latent-heat/freshwater
reservoir, and derivative kinks remain.

For the existing isopycnal, vertical-mixing and wind controls, all 60 one/two-day
derivative groups pass independent 63-mantissa-bit ordinary references at the
original 3e-6/1e-6 radii and numerical bounds. All six profile Taylor checks fall
below the original floor. Both one/two-step checkpoint reverse checks now pass
in their recorded scope. The [reverse/crossing decision](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-crossing-pair-decision-v1.json) verifies all
172 endpoint fields bitwise, all 153 floating cotangents finite, and the two-step
control transpose within 2.14e-15 of forward contractions. Independent inventories,
source, local temperature, observations and 520 selected linear systems pass for
26 reference steps. Native binary64 differences pass 56/60 groups; failures remain.

The actual saved cold/warm pair also passes two changed-policy days without
EOS/control reset. Local temperature separation starts at 2.671e-7 K, becomes
2.534e-7 K after one day and -8.076e-9 K after two. Magnitude amplifications
0.949/0.0302 pass the local bound of 10. Independent physical checks and all 80
selected linear systems pass.

The [conditional finite-pair prediction](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-finite-pair-decision-v1.json) uses the complete saved incoming
difference and existing -6e-6 coordinate, preserving initialization and history.
All ten observation-group comparisons pass the existing budgets; the largest
error uses 2.01% of its allowance. The observer differential is reconstructed
independently, and ordinary endpoints are reused. Local temperature errors are
5.397e-9 K after one day and 3.164e-11 K after two. Staged budgets identify the
first finite activation of capped cooling and next-day cancellation of its local
mismatch, with a remaining neutral/skew residual. No local relative-error gate
is introduced. This conditional result is not an annual wind gradient or a new
Taylor certificate.

The [changed-source annual baseline](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-year-baseline-decision-v1.json) now covers 360 days from the original
frozen preparation, retaining all controls, windows, radii and criteria. The native
baseline and three forward columns are finite. An independent extended ordinary
baseline agrees with every daily observation vector under the original tolerances;
maximum discrepancy is 2.068e-10 in normalized units. Daily source/local budgets
and 7200 selected linear systems verify. Full global inventories retain the stated
saved-transition/runtime coverage. Source/convection predicates match on owned
support; full neutral-branch identity remains unverified. Nine observer differentials
check the observation map, without certifying model derivative accuracy.

The profile shift from the original native baseline is 0.0293 noise units RMS,
reported as a model contrast rather than an adequacy certificate. The
[annual wind comparison](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-wind3-year-decision-v1.json) passes all twelve
profile and three separate scalar groups at the original +/-3e-6 radius,
with worst group error 2.23% of its unchanged budget. Independent ordinary
paths span all three annual observation windows. This is one control and one
radius. Its first-order remainder is 1.987e-10. Independent saved algebra shows
that the unchanged Taylor rule cannot pass for any second-radius remainder,
so that admission run is parked. Even response dominates odd derivative mismatch;
the day-360 Southern temperature block contains 98.14% of the even squared norm
in the ordered whitening coordinates. A separate
[burst reconstruction](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-wind3-even-response-decision-v1.json) verifies shared affine heat response
throughout the year. Exact replay and independent budgets identify isopycnal
mixing in a day-255 excursion. Holding only K33 fixed reduces its even Southern
temperature increment by 99.79% in profile norm, with identical explicit
fluxes and independently verified complete-column equations. Captured neutral
choices match during the inspected four days. This identifies one local
coefficient mechanism, not every annual contribution or a reason to adopt a
frozen physical coefficient.
Remaining controls, reverse and useful-change gates remain unverified, with no
fitting. Source/convection predicates match on owned support, while full neutral
branch identity remains unverified. These results concern a separately imposed boundary, not a physical
ice model. Original annual Taylor/branch failures, noise/priors and adoption
status remain unchanged.

[Annual physical screen](../../benchmarks/results/optimization-continuation/annual-physics-screen.json),
[annual numerical reconstruction](../../benchmarks/results/optimization-continuation/noisy-annual-preflight-verification.json),
[scale reconstruction](../../benchmarks/results/optimization-continuation/noisy-annual-scale-verification.json).

A separate [fixed external-density passage diagnostic](../../benchmarks/results/optimization-continuation/passage-prescribed-density-verification-v1.json)
retains native momentum/free-surface dynamics and exact first-step replay. Its
paired transport still differs32.00% between the tested grids, failing the same
10%screen. Removing evolving pressure-density feedback is insufficient to remove
this resolution dependence. The force is external, and no ocean/energy adoption
or original coupled-case promotion follows.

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

## 5. Scientific conclusions supported so far

Three conclusions are supported across multiple completed experiments. First,
finite and implicit responses can be composed with inverse solvers on the
declared configurations, including withheld prediction and fitted-branch
verification. The successful noiseless twins establish numerical recovery;
their observation-scaled singular values often support much weaker claims
about recovery from noisy measurements. The annual global twins provide
stronger local information than their immediate-response counterparts within
the tested control families.

Second, an unsuccessful scientific target can reveal more than an incomplete
optimizer. The local closure lower bound excludes its tendency target within
the shared nonnegative-diffusivity family. The equilibrium and statistical
observation bounds exclude their 20% targets within the specified local Gaussian
models. By comparison, the adjusted perturbation searches supply consistent
target misses without excluding other feasible solutions. These forms of
negative evidence should remain distinct.

Third, derivative and reference verification must follow the exact response
used for the scientific claim. Annual finite-response success does not settle
the original decadal product failure. Verified periodic basin statistics do not
settle chaotic ocean response. Passing local geometry does not supply a global
equilibrium or annual branch. The default native reverse retains a concrete
counterexample. The explicit reverse-compilation workaround passes the tested
native and thirty-day checkpoint compositions, while the full geometry program
and admitted fitted trajectories remain unverified.

The three cross-cutting questions in the framework remain integration targets.
No experiment here identifies observation-consistent coupled models with
opposite AMOC recovery outcomes. No learned closure has been demonstrated
across the proposed global grids and warmer climates. No calculation propagates
mixing uncertainty through coupled heat-uptake patterns and radiative feedback
to the proposed warming difference. The existing experiments supply pieces of
those workflows, with the limitations recorded above.

## 6. Evidence and provenance

The [case registry](../../benchmarks/ad_demos/matrix.py) fixes the cell names
and original question IDs. The [matrix specification](../../benchmarks/ad_demos/MATRIX.md)
defines controls, observations, scientific targets, and required numerical
checks. The [assessment](../design/optimization-assessment.md) and
[completion gates](../design/optimization-completion-gates.md) index staged
results, retained failures, and remaining prerequisites. The registry also
contains seven focused scientific fixtures and two infrastructure programs
outside the 35 cells. Their [descriptions](../../benchmarks/ad_demos/README.md#scientific-cases)
define smaller column, basin, inverse, and replay tests. The 35-cell tally above
does not count those program definitions as additional completed results.

The accompanying [evidence index](veros-experiment-evidence.json) records all
35 cells, their selected primary reports, original inventory outcomes, the
classification used here, and hashes of linked per-cell JSON evidence. During
drafting, the selected primary-report bytes were checked against their hashes
in the preserved inventory, and numerical summaries were read from those
reports and linked verifications. Additional linked reports are fingerprinted
as the evidence used for this draft. This operation does not rerun ocean
experiments or independently revalidate every source archive and continuation.

A subsequent [current-source validation](../../benchmarks/results/optimization-continuation/plan-baseline-revalidation-v2/result.json)
passes 93 targeted support, checkpoint and native/CLI tests. Its full-state GPU
regression reproduces the accepted independent-column samples bitwise. The
[publication audit](../../benchmarks/results/optimization-continuation/plan-baseline-publication.json)
checks the archived/current native sources and paper-linked report hashes,
retaining the initial stale-test failure and every matrix classification.

The drafting checkout was at commit
`dabc396c8ccd060942d79c38d359d60ae76948bc`, with ongoing uncommitted changes.
That identifies the writing context. Each experiment's own source/configuration
record determines the scope of its numerical result. Timings of resumed stages,
prerequisite spectra, failed attempts, and whole programs are distinct costs.
No aggregate runtime or current-source acceptance claim is inferred from their
sum in this draft.
