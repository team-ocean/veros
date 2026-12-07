# Experiments in differentiable Veros

*Second paper draft. Experimental record through October 27, 2026.*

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
heat. Products, active-boundary and temporal verification remain required; this
flat linear-EOS research tile changes no original matrix outcome or adoption
decision.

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


The GPU worker costs 345.1 seconds at 1748 MiB host RAM. Its initial startup
storage-diagnostic failure is retained, and a corrected pressure-history
diagnostic passes a native regression without changed dynamics or tolerances.
These are distinct fixed-basin initial-value problems, rather than an excavation
event that redistributes one common ocean.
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
regional T/S groups also fail at every scale. Fitting and useful finite design
changes are therefore not run. The worker costs 298.9 seconds at 3203 MiB host
RAM with GPU checkpoints. A separate 22.8-second probe reproduces the smallest
failed pair bitwise and finds identical ice masks throughout all thirty steps.
It excludes ice-mask switching for that pair. A subsequent
[convection-activity and prescribed-schedule investigation](../../benchmarks/results/optimization-continuation/fixed-grid-convection-ablation-verification.json)
finds changed convective-diffusivity masks, but suppressing that feedback while
preserving all 121 baseline fields and the tangent still fails the two original
scalar difference gates. This mechanism alone is insufficient. Unchanged grid fitting is deferred. These prescribed-mixing comparisons
establish no continuum accuracy or completed original geometry cell.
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
failures preserved.

[Annual physical screen](../../benchmarks/results/optimization-continuation/annual-physics-screen.json),
[annual numerical reconstruction](../../benchmarks/results/optimization-continuation/noisy-annual-preflight-verification.json),
[scale reconstruction](../../benchmarks/results/optimization-continuation/noisy-annual-scale-verification.json).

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
and useful finite updates remain unverified.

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
