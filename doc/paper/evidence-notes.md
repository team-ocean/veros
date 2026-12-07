# Evidence supporting the introduction and problem framing

Snapshot date: October 27, 2026. The checkout's HEAD was
`dabc396c8ccd060942d79c38d359d60ae76948bc`, with ongoing uncommitted work.
This identifies the drafting context rather than the source version of every
experiment. The linked reports and verification records retain those versions.

The [manuscript](differentiable-ocean.md) contains the introduction and problem
framing, including 35 case discussions and three cross-cutting questions for
coupled Earth-system models. It does not claim a completed numerical acceptance
campaign. Section 3 separates questions addressed in the literature from
prospective stretch experiments. Its practical difficulties follow from the
physics and mathematical formulation, independently of the experimental outcomes
preserved below. Empirical statements elsewhere retain their recorded scope.

Section 4 surveys key methods across the matrix, distinguishing established
algorithms and ocean demonstrations from limits in applicability, scale, and
physical validation. Gap assessments concern the demonstrated scope of the
cited methods and ocean applications. Additional primary sources cover
Newton–Krylov ocean spin-up, multidimensional space-split sensitivity, fast
adjoint full response, and rare-event climate sampling. Official JAX, PETSc,
and ESMF documentation establishes the availability of general solver and
remapping components without asserting their complete ocean-model integration.

Section 5 proposes an evaluation protocol for studies of matrix cells. It
defines an experiment specification, column-specific response checks,
derivative validation, row-specific scientific evaluation, a worked calibration
example, and separate reporting of verification, convergence, and outcome.
The protocol is a methodological proposal. Its presence does not establish that
every existing program implements every requirement or that every recorded
result satisfies it. Existing numerical tolerances and scientific targets
retain the meanings and configurations declared in their source reports.

The companion [experimental draft](veros-experiments.md) applies this framework
to the work completed so far. It maps all 35 cells to their tested questions,
configurations, status, findings, and source reports, and separately describes
supporting investigations. Its [evidence index](veros-experiment-evidence.json)
preserves the selected report hashes and distinguishes original inventory
outcomes from the draft's interpretation of verification and scientific status.

## Case definitions and experimental scope

The later [baseline publication audit](../../benchmarks/results/optimization-continuation/plan-baseline-publication.json)
binds a fresh 93-test sweep, including the full-state GPU dense-column regression,
to current native sources and the linked report hashes. The first sweep's stale
API-absence expectation and its corrected available/missing-interface fixture
are preserved. No matrix outcome or scientific failure is promoted.

The authoritative [registry](../../benchmarks/ad_demos/matrix.py) defines seven
tasks, five responses, and 21 named example questions. Manuscript cases 1–35
follow its task and response insertion order. The
[matrix specification](../../benchmarks/ad_demos/MATRIX.md) defines controls,
diagnostics, budgets, windows, references, and acceptance criteria. The suite
has nine additional focused or infrastructure experiments, giving 44 overall.

The manuscript's stretch questions are a research agenda associated with these
cells, rather than additional registered acceptance tests. Their geographic
regions, perturbation sizes, observation budgets, error levels, and performance
targets are illustrative experimental choices. Some require broader controls,
additional physical diagnostics, finer resolution, or coupled components beyond
the current programs. They should be converted into explicit experimental
protocols before execution.

The preserved inventory records 18 cells passing all checks, twelve completing
with failed checks, one incomplete ten-year case and four unverified geometry
cases. The [completion gates](../design/optimization-completion-gates.md) interpret
these as 18 passing, eleven completed scientific target misses, three unresolved
verification cases and three incomplete global geometry cases.
These aggregate historical measurements across declared configurations and
source versions. They do not describe a fresh current-source batch. Adjusted
and statistical basin evidence does not establish global adjusted or chaotic
ocean support.

## Preserved experimental findings

| Finding | Evidence and limits |
| --- | --- |
| Immediate buoyancy forcing cannot achieve the tested one-step overturning objective | [Assessment, achievable scope](../design/optimization-assessment.md#what-can-actually-be-achieved). Its influence enters after this diagnostic's tracer dependence in the tested split update. This is specific to the control, diagnostic, and update order. |
| The corrected local closure target exceeds the positive-flux family's representational capacity | [Aligned finite-closure audit](../../benchmarks/results/optimization-continuation/aligned-finite-closure-refined-audit.json) and the assessment's independently reconstructed bound of 0.526558 against a target near 0.09999. The bound allows arbitrary shared nonnegative T/S face diffusivities, a larger family than the two-weight law. Separate signed conservative fluxes can fit these column targets; this establishes neither a stable alternative closure nor rollout skill. |
| Successful tendency fitting need not meet the circulation-transfer criterion | All five corrected reference programs complete on their declared configurations. Local closure retains three target failures. Trajectory, equilibrium, seasonal, and statistical closure retain circulation-transfer failures. See the [assessment](../design/optimization-assessment.md) and [completion gates](../design/optimization-completion-gates.md). The full aligned-reference validations are indexed there. |
| Observation-design failures can be information-limited | The assessment reports all-candidate local Gaussian bounds of 19.18% reduction for equilibrium and 17.53% for statistical observation design, against a 20% target. The [statistical ensemble verification](../../benchmarks/results/optimization-continuation/statistics-observation-ensemble-verification.json) supports the completed nonlinear ensemble check. These bounds are conditional on the stated prior, errors, linearization, and candidate set. |
| Statistical perturbation misses its overturning target in three searches | [Completed report](../../benchmarks/results/optimization-continuation/statistics-perturbation-forward-resume/result.json). All 67 original checks complete, 65 pass, and the target and complementarity checks fail. The attained reduction is about 5.53%, versus 10%. This is no global infeasibility certificate. |
| Reaching the ten-year target does not establish minimum cost | The separate [opt-in TKE-policy constrained run](../../benchmarks/results/optimization-continuation/public-tke-terminal-constraint-resume/result.json) reaches the target but has stationarity 0.0078913 against 0.001. It does not promote the unresolved default-policy cell or establish physical adoption of that policy. |
| Periodic statistics and chaotic response require different evidence | [Basin sensitivity](../../benchmarks/results/optimization-continuation/statistics-sensitivity/result.json), [calibration](../../benchmarks/results/optimization-continuation/statistics-calibration/result.json), and [estimation](../../benchmarks/results/optimization-continuation/statistics-estimation/result.json) pass on a forced dissipative basin using a stable periodic invariant distribution. This includes independent forward comparisons, but no chaotic-ocean estimator. |
| Bounded shadowing can pass internal checks while missing invariant response | [Chaotic-response feasibility](../design/chaotic-response-feasibility.md). An expanding-map reference resolves nonzero full density responses omitted by bounded shadowing. Separate NILSS/NILSAS prototypes pass their declared invertible-map reference comparisons. Neither experiment selects or validates an ocean estimator. |
| Global sampling has not established stationarity | [Completion gates](../design/optimization-completion-gates.md). The deterministic GPU experiment completes years 21–50 with endpoint parity but fails finite-window heat, ACC, and AMOC drift screens. This does not exclude stationarity after further adjustment. |
| Geometry support is configuration- and response-specific | [Local completion](../../benchmarks/results/optimization-continuation/geometry-local-completion-verified.json) verifies all 33 original checks on a tested global-grid case. The trajectory case retains a strict tangent–adjoint discrepancy, including a one-step counterexample. Annual native adjusted-reference fixtures do not establish a global root, seasonal cycle, or statistical response. See the [completion gates](../design/optimization-completion-gates.md) for the latest localization. |
| Native reverse results depend on compiled execution | The [backend execution reconstruction](../../benchmarks/results/optimization-continuation/geometry-backend-execution-verification.json) verifies all 21 saved active-field rays with backend optimization disabled, preserving all 124 primal and tangent fields bitwise. [Independent ordinary suffix differences](../../benchmarks/results/optimization-continuation/geometry-history-probe-verification.json) also discriminate previous T/S tendency histories. The [public API acceptance](../../benchmarks/results/optimization-continuation/device-checkpoint-api-acceptance.json) verifies an optional reverse-only compilation workaround, a native dense-column regression with preserved failing negative control, and GPU state checkpoints. All 93 targeted tests pass. The public thirty-day device-checkpoint composition matches validated host boundaries and gradients bitwise. Compiler mechanism, broader caller scope and useful finite-update validation remain open. |
| Closed signed-energy budgets do not establish physical TKE | The [saved-state reconstruction](../../benchmarks/results/optimization-continuation/tke-admissibility-reconstruction.json) finds negative-energy magnitudes 56–140 times positive energy under both tested policies. The [formulation decision](../design/neutral-tke-formulation-decision.md) retains them as research configurations and defers further ten-year constrained optimization pending an admissible energy and work-source formulation. |
| A separate passage can realize finite exchange | The [version 1 verification](../../benchmarks/results/optimization-continuation/passage-native-verification.json) reconstructs open connectivity and four-hour paired exchange of 0.0558–0.5286 Sv across three prescribed depths, retaining the failed stratified-rest control and its mixing diagnosis. [Version 2](../../benchmarks/results/optimization-continuation/passage-response-verification.json) verifies native derivatives, useful finite depth predictions and matched physical inventories across partial and whole-cell grids. Its two spatial-refinement gates fail, so optimization is deferred. No converged physical transport or original global-cell completion is established. |
| A passing transpose need not admit fitting | The [thirty-day fixed-domain grid reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-thirty-day-verification.json) verifies full native transpose/replay but retains failed ordinary objective and profile differences at all three scales. The [ice-mask probe](../../benchmarks/results/optimization-continuation/fixed-grid-ice-gate-verification.json) excludes mask switching for the smallest pair. Unchanged fitting is deferred. The separate [annual noisy-pilot investigation](../../benchmarks/results/optimization-continuation/annual-pilot-final-verification.json) also retains its failed admission; no noisy fit or withheld forecast was run. |

## Literature positioning

The manuscript cites primary papers or author-hosted versions, checked during
drafting. Particularly close precedents are the MITgcm adjoint, ECCO,
Meunier et al.'s 2025 differentiable Veros workshop paper, and the 2026 DJ4Earth
paper, together with ocean closure-learning, bathymetric sensitivity, and
uncertainty-quantification studies. The draft makes no claim to the first
differentiable ocean model, first differentiable Veros implementation, or first
use of adjoints for these tasks.

The proposed contribution is the explicit connection among response definitions,
the 35 executable scientific cases, and the evidence needed to interpret their
outcomes. Establishing the novelty of that complete framework would require a
broader comparison with existing benchmark and validation suites. A final
methods/results manuscript should report its exact source versions, scientific
configurations, and completed experiments alongside this framing.

The research agenda additionally draws on primary studies of Atlantic
heat-transport adjoints and wave adjustment, surface-flux reconstruction,
steady-ocean bifurcations, optimal AMOC perturbations, inverse mixing estimates,
observing-system design, conservative geometry, learned ocean closures, and
regional climate feedbacks. The bibliography contains the specific papers.
Each prior-art paragraph states the setting in which a result was obtained.
An idealized model result, an observed regional relationship, and an operational
inverse methodology provide different forms of evidence and are not treated as
equivalent demonstrations of the corresponding stretch question.

The three cross-cutting questions concern observational ambiguity in AMOC
recovery, transfer of a learned law across grids and climates, and the coupled
pathway from uncertain mixing to warming through heat-uptake patterns and
radiative feedback. These are proposed integration targets. Their thresholds
are specified to make the questions testable, rather than to assert attainable
performance or establish that the exact questions have never been studied.

The [AMOC resilience proposal](../design/amoc-resilience-research.md) supplies
the integrating future application. Real-data constraints, branch tracking,
recovery, structural uncertainty, and coupled climate feedbacks remain beyond
the current synthetic numerical acceptance experiments.
