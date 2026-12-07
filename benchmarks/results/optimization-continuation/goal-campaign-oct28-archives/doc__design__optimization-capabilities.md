# Capabilities for differentiable ocean experiments

The [35-cell matrix](../../benchmarks/ad_demos/MATRIX.md) defines scientific
programs across seven tasks and five responses. This document specifies the
numerical capabilities they use. The
[implementation and research plan](optimization-implementation-plan.md) sets
execution priorities, completion criteria, and bounded research decisions.
[Support status and decision gates](optimization-completion-gates.md) are the
authoritative current summary. The [M0 report](optimization-baseline.md) records
the historical missing-interface and smoke baseline.

Interfaces and numerical foundations now exist across the seven systems below.
Their availability does not establish support for every configuration or
composition. A capability claim needs a specified physical model, response,
controls, observations, horizon, sources, runtime, and independent validation.
The original global acceptance lane keeps its criteria. Basin studies and
completed scientific failures establish their own recorded scope.

## 1. Numerically reliable derivatives through the intended physics

Primal, tangent, adjoint, independent finite-difference, and useful finite-update
calculations must agree for the scientific response being claimed, including
its preparation, seasons, physical options, and checkpoint replay. A local
check cannot establish a general supported horizon.

The [unstable-column](tke-gradient-investigation.md) and
[surface-stencil](neutral-parity-investigation.md) neutral investigations have
different physical scopes. Explicit neutral-slope and positive-updated-TKE
policies require their own forward and derivative validation. Intended energy
interpretation, physical admissibility, and budget requirements must be stated
before a modified formulation supports a scientific conclusion. The
[formulation decision](neutral-tke-formulation-decision.md) retains these choices
as research configurations and defers further ten-year constrained optimization
until the nonnegative energy and mixing-work requirements are met.
A separate [native finite-bank prerequisite](../../benchmarks/results/optimization-continuation/native-finite-energy-primal-v1-verification.json)
now verifies actual tracer/friction kernels, resolved shear, conservative
W transport and positive banks for a flat four-layer linear-EOS tile. Separate
heat ledgers retain backward-Euler damping and TKE dissipation. Derivative,
active-boundary, temporal and broader physical-work checks remain required;
this research composition establishes no default/global turbulence support.

Native reverse correctness requires explicit composition validation. Reuse the
[counterexamples and interface comparisons](optimization-completion-gates.md#native-trajectory-reverse)
to isolate and scope it before dependent optimization. The newer execution audit
passes the measured full-state one-step rays with backend optimization disabled.
The [composition reconstruction](../../benchmarks/results/optimization-continuation/geometry-backend-composition-verification.json)
also verifies all three ten-step checkpoint transposes and the zero-control
thirty-day inverse objective, with saved boundary primals and tangents bitwise
unchanged. A [native regression and public API acceptance](../../benchmarks/results/optimization-continuation/device-checkpoint-api-acceptance.json)
now verify an optional reverse-only compilation workaround and device state
checkpoints. The original salinity-history negative control fails an unchanged
independent dense-column oracle. All 93 targeted tests pass, and the public
thirty-day device-checkpoint composition matches the validated host gradients
bitwise. The responsible compiler mechanism, broader caller validation, full
geometry program and useful finite updates remain open.
Independent ordinary suffix differences now also discriminate the previous
T/S tendency-history gradients. This extends the tested failure scope beyond
the original geometry-control ray while leaving historical results scoped to
their own evidence. Metadata collection queries JAX devices only for the JAX
backend, avoiding incidental client initialization during NumPy investigations.
Native observations preserving the full failed gradient locate different effective
Redi matrices, despite accurate tridiagonal solutions. Their coefficient differences
have a regular flattened-lane pattern. Reduced matrix construction passes; neither
tested identity barrier repairs the full reverse. This evidence narrows the
compiled replay diagnosis without identifying a unique compiler transformation.

## 2. Affordable long integrations and derivatives

Compiled timesteps, host RAM/disk and optional device state checkpoint adjoints, recorded forcing replay,
accumulated objectives, streamed/grouped tangents, and explicit control
Jacobians supply existing execution paths. Their
[compatibility evidence](compiled-compatibility-validation.md) covers declared
CPU, GPU, and MPI scopes. Each new scientific composition requires its own
exact-response and requested-horizon checks.

Device checkpoint storage saves 1032 MiB of peak host RAM in the controlled
sixteen-payload comparison. The complete native thirty-day public workflow uses
3703 MiB peak host RAM and 4.49 GiB active GPU buffers. Compilation and allocator
reservations remain additional to checkpoint payload budgets. The separate
prescribed-mixing annual pilot verifies its three 120-day device-checkpoint
windows and full Jacobian/pullback composition, while failing ordinary-response
admission before inference. No matched whole-workflow performance gain is claimed.

Memory accounting includes live fields, executables, compilation, observation
boundaries, and storage. Preserve runtime parameter and initial-carry pullbacks,
forcing history, and all necessary multistep state. Choose tangent or reverse
products according to verified support and control/objective dimensions.

Measure whole workflows and distinguish stage, compilation, reference, replay,
and validation costs. Per-step JIT remains the baseline. Additional compilation
machinery needs a substantial repeatable end-to-end gain well beyond a few
percent or a demonstrated material workflow benefit, accounting for memory and
maintenance. Faster execution does not establish well-conditioned derivatives.

## 3. Inference, constrained optimization, and uncertainty

Convergence-controlled least squares and constrained tools require scaled
residuals, admissible control transforms, JVP/VJP products, and suitable
preconditioning. Record solver stopping, feasibility, stationarity,
complementarity, and multiple starts where relevant. A feasible candidate or
first-order check alone establishes no minimum.

Separate numerical rank from observation- and prior-scaled information. Report
weak combinations, parameter tradeoffs, and uncertainty in withheld predictions.
Use stated error correlations and measurement costs where required. Noiseless
twin recovery establishes numerical capability. Noisy observations and controlled
model discrepancy need separate experiments.

Nonlinear forward checks must exercise the declared uncertainty and update
scales. Broader posterior exploration follows evidence that the local
approximation is inadequate and an assessment of its sampling cost. Retain the
bounds and target misses indexed in the support summary instead of repeating
unchanged optimization. The
[noisy annual admission investigation](../../benchmarks/results/optimization-continuation/noisy-annual-scale-verification.json)
retains a failed Taylor gate before fitting, despite selected annual
tangent/adjoint agreement and successful finite changes at unchanged prior
amplitudes. It supplies no noisy fit or withheld forecast. Resolving the ordinary
response floor or independently specifying a numerical error model is required
before that scientific application proceeds.
The [later range and arithmetic investigations](../../benchmarks/results/optimization-continuation/annual-cpu-curvature-verification.json)
retain the ordinary-response floor, including an AD-free CPU symmetric-curvature
failure. Frozen-step curvature is resolved, and sampled EOS arithmetic improves,
but neither result clears the complete annual numerical gate.

## 4. Adjusted-state solves and their implicit derivatives

`equilibrium_response` and `periodic_response` provide adjusted observations
with state, stability, sensitivity, and independent-start evidence. Include
multistep histories, conservation constraints, gauges, and the stated forcing
phase. Exclude clocks and prescribed controls from stability coordinates.

For an equilibrium x = P(x, theta), solve the scaled prognostic residual and
(I - P_x) dx = P_theta dtheta with verified matrix-free products. The adjoint
uses the transpose. Annual adjustment uses the complete annual map and includes
the sensitivity of the phase-consistent starting state in monthly observations.

Check state, observation, and sensitivity accuracy separately, with tighter
solves, changed starts, and branch metadata. Estimate stability on the admissible
space. Small residuals alone cannot certify an ill-conditioned response.
Basin support is delivered. Global attracting roots or cycles remain research
questions. A climatological mean cannot replace a periodic orbit, and an
unsuccessful bounded solve does not prove that a root is absent.

## 5. Conservative trainable closures and independent references

`with_tracer_closure` installs a pure law with dynamic weights inside the actual
conservative tracer-flux calculation and checkpoint replay. State which process
it replaces or augments. The existing family uses positive diffusivity with
tracer-budget and energy checks. Any broader family needs a physical modeling
decision and its own validation.

`reference_tracer_tendencies` requires independent refined runs, physically
aligned domains, compatible forcing and integration measures, conservative
projection, boundary contributions, and a defined unresolved correction and
normalization. Preserve training and withheld states and reference provenance.

All five corrected reference programs complete with scientific failures retained.
Use representability and target-response diagnosis before new fitting or refined
adjusted reference generation. Verify short embedded behavior, then evaluate
withheld circulation separately from tendencies. Transfer without refitting
requires unchanged fitted weights. Signed column fluxes matching data alone
establish neither physical admissibility nor rollout skill.

## 6. Geometry, remapping, and compatible physics

`with_vertical_grid`, `with_wet_geometry`, and `grid_reference_error` require
geometry-dependent metrics, cell/face fractions, density-related fields,
pressure operators, and solver coefficients inside differentiation. Conservatively
remap prognostic fields and histories under a declared inventory and momentum
convention. Fixed concentrations alone do not preserve inventory when volume
changes. Preserve their existing semantics unless an alternative is requested.

Separate numerical grid accuracy from changes to the physical basin. Grid
comparisons need common physical coordinates and measures against an independent
refined solution. A passage experiment needs a realizable wet opening and an
exchange diagnostic that answers its question. Reassess connectivity, null
spaces, boundaries, and gauges. Evaluate any continuous relaxation in its
stated discrete realization.

The [separate study specifications](geometry-study-specifications.md) include
a realizable two-reservoir opening and independently reconstructed ordinary
four-hour depth responses. They retain a failed stratified-rest check and its
mixing diagnosis, and verify two compatible exact-rest controls. A separate
[matched physical initialization](../../benchmarks/results/optimization-continuation/passage-response-verification.json)
verifies native four-hour passage derivatives, ±20 m predictions, inventories
and identical physical opening volumes across partial and whole-cell grids.
Timestep halving passes, but both spatial-refinement gates fail. A later
[shared-face pressure candidate](../../benchmarks/results/optimization-continuation/passage-pressure-verification.json)
corrects a diagnosed stratified partial-cell rest defect and passes native,
ordinary-difference and useful-depth-change gates. Its fine-pair error remains
43.30%. This separate energy-disabled linear-EOS quadrature does not replace
the established energetic path or establish resolved passage transport.
Passage optimization remains gated by spatial resolution. Moving-domain
excavation and redistribution remain unverified. This idealized evidence does
not extend the original global matrix support.

The separate fixed-domain grid study now has a verified physical observation map,
an actual one-day independent-reference objective with native checkpoint products,
and a frozen thirty-day refined trajectory. Bathymetry and salinity-restoring
conductance stay fixed as coordinates vary. The thirty-day coarse native
transpose, full endpoint replay and finite-gradient gates pass, but objective
and all regional-profile differences fail at all three declared finite scales.
The [independent reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-thirty-day-verification.json)
retains those failures. An ice-mask probe excludes mask switching for the
smallest failed pair. Convective-diffusivity masks differ on that pair, but a
[source-audited prescribed-schedule diagnostic](../../benchmarks/results/optimization-continuation/fixed-grid-convection-ablation-verification.json)
preserves the complete baseline and tangent while still failing both ordinary
scalar gates. This feedback alone does not explain the numerical limitation. Unchanged grid fitting is deferred before useful-design
checks. These conditional prescribed-mixing comparisons establish no continuum
accuracy or additional completed original cells.

Resting states, budgets, operator products, and useful finite changes must pass
for the relevant kernels and complete response. Local global-grid support and
adjusted basin fixtures do not establish trajectory or global adjusted support.
Retain guards for unsupported physics. The latest native reverse and forward
adjustment gates determine which combinations can proceed.

## 7. Statistical responses with uncertainty and convergence evidence

`statistical_response` provides means, variances, and smooth exceedance
frequencies for a stated invariant regime, including forcing-phase and
attractor-conditioning conventions. Separate periodic phase populations from
chaotic sampling and distinguish numerical error from sampling uncertainty.

The periodic provider has completed basin studies and independent forward
validation. They form M4a's scoped baseline. For chaotic-ocean research in M4b,
first establish credible stationary sampling and a response signal resolved
against autocorrelation-aware uncertainty. Compare adjustment, starts, phases,
windows, ensemble size, and effective sample size.

Candidate estimators include independent forward finite differences as well as
scalable full-response methods. Compare finite-perturbation bias, variance,
unstable-subspace and neutral-direction requirements, and complete cost.
The [feasibility study](chaotic-response-feasibility.md) and
[shadowing evaluation](shadowing-evaluation-plan.md) preserve reference benchmarks
and the omitted-response limitation of bare shadowing. Internal transpose
agreement alone cannot establish the full invariant response.

Validate any adopted estimator against independently resolved forward climates
at multiple scales. Variance and event objectives need additional sampling and
smoothing studies. A fixed burn-in or nominal window count guarantees neither
adjustment nor precision. Continue, reformulate, or defer at the declared budget
when the prerequisites remain unresolved.

## Scientific integration

The eight interface names are demo contracts. Analysis and reference-data
adapters must preserve their scientific criteria and independent validation.
The plan selects their next applications according to relevant prerequisites.

Real-data inference and the [AMOC resilience proposal](amoc-resilience-research.md)
need stated observations, historical forcing, error and discrepancy models,
and independent prediction checks. Nonlinear recovery, transitions, branch
coverage, structural uncertainty, and coupled feedbacks need further evidence.
They do not require every unrelated matrix combination to complete first.
