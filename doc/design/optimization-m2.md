# M2 adjusted responses and closure verification

This report preserves stage-specific measurements and reference scopes. Use
the [support status](optimization-completion-gates.md) for current gates and
the [plan](optimization-implementation-plan.md) for execution priorities.

All fourteen recorded M2 programs complete: seven pass every check and seven
retain scientific failures. Corrected local, trajectory, equilibrium and seasonal
closure references are validated on their declared configurations. The [domain audit](../../benchmarks/results/optimization-continuation/reference-domain-alignment-audit.json)
finds that all five saved Cartesian refined closure grids were shifted by 10 km
in both axes. Corrected origins and physical boundary-face gates are implemented.
The [finite-case audit](../../benchmarks/results/optimization-continuation/aligned-finite-closure-refined-audit.json)
validates the corrected local and trajectory cases end-to-end, retaining all
26 and 27 original checks and their scientific failures. The trajectory fitter
uses exact-curvature refinement after Gauss-Newton stalls, reaching gradient
norm `5.70e-13` against the unchanged `1e-7` criterion. Fifty-eight focused
fit, alignment and evidence regressions pass.

The numerical stability results below retain their recorded source and
shifted-reference scope. Their roots, spectra and derivatives remain evidence
for those datasets. Corrected adjusted references need fresh state/operator
checks; reuse the algorithms without assuming their eigenvalues transfer.
The full batch has not been rerun on current sources. These basin studies do
not establish adjusted global support.

Corrected seasonal closure now completes all 37 original checks. Thirty-six
pass; circulation transfer is its sole scientific failure, with normalized loss
`0.900179` to `0.900145` against the original 50% improvement criterion. The
[verification](../../benchmarks/results/optimization-continuation/closure-seasonal-aligned-verification.json)
binds aligned physical faces, complete source/runtime lineage and independent
native reference gates, and rejects 29 damaged copies. The complete case takes
1406.2 guarded seconds and peaks at 5186 MiB.

The held-out fine state is independently relaxed from its declared initial
coordinates, reaching `3.99e-11` against `1e-10`. Fresh full native checks resolve
all four leading annual-map pairs below `8.64e-6`; the measured radius is
`0.00653501`, and the fine implicit-sensitivity residual is `1.71e-8`. The
[stability index](../../benchmarks/results/optimization-continuation/aligned-seasonal-progress.json)
retains 58 checked basis products, the initial timeout and the subsequent
recycled search. Its three stability workers total 1223.3 guarded seconds;
this is additional prerequisite work, not the complete case timing.

The corrected equilibrium candidate now clears the original production `1e-12`
state gate. Centered evaluation of the algebraically identical density anomaly
avoids subtracting two densities near 1024. Seven primitive checks compare
float32/float64 values with the original rational EOS at 80-digit precision and
check JVPs against its analytic derivatives. Three fresh native maps at the
candidate give `5.1263e-13`, with fresh physical inputs and aligned faces.
The [production state report](../../benchmarks/results/optimization-continuation/aligned-fine-equilibrium-density-root.json)
retains the prototype warm-start lineage and does not establish independent
starting-state convergence or complete closure acceptance.

A fresh corrected-root Jacobian assembly passes native holdouts. Eight newly
computed shift-invert modes have full-state residuals below `3.09e-13`, and an
arbitrary-RHS native inverse residual is `2.14e-10`. The
[native verification](../../benchmarks/results/optimization-continuation/aligned-fine-density-native-verification/products.json)
does not alone establish largest-modulus coverage. The
[full-spectrum certificate](../../benchmarks/results/optimization-continuation/aligned-fine-density-spectrum-certificate.json)
now binds all 20,224 eigenvalues, omitted-history checks and native dominant
pairs at the corrected production root. All represented eigenvalues lie inside
the unit circle, with radius `0.9982547135818121`. The dense worker costs 1431.3
guarded seconds at 3294 MiB peak. The complete-case attempt independently
passes its fine state, stability and sensitivity gates, but stops after 28
checks at the final circulation-objective Taylor test. All nine finite-
difference scales are retained. Remainders are about `2.2e-10` to `1.47e-9`;
finite differences pass, but neither an accepted Taylor order nor the original
`1e-9` floor criterion passes. The 1475.5-second guarded attempt peaks at
6483 MiB and remains incomplete. Circulation transfer also fails, with loss
`0.900396` to `0.900344`. Preserve this
[attempt](../../benchmarks/results/optimization-continuation/closure-equilibrium-aligned-density/result.json)
and investigate sampling above the state-solve noise scale before another fit
or spectrum. Earlier quotient-subtraction failures retain their arithmetic scope.

The [staged completion](../../benchmarks/results/optimization-continuation/closure-equilibrium-aligned-resume/result.json)
retains the terminal attempt's 27 completed checks, including its original
finite-difference plateau, and all nine sampled scales. Two fresh coarser
finite-difference pairs at `0.1` and `0.03` resolve curvature above state-solve noise, with
Taylor order `2.00489` and finite-difference agreement at the original tolerance.
The canonical objective agrees within `1.51e-14`. Completing the remaining
control checks gives 35 passes out of 36; circulation transfer remains false.
The [verification](../../benchmarks/results/optimization-continuation/closure-equilibrium-aligned-deep-verification.json)
checks retained-prefix equality, physical and target source compatibility,
archive/runtime lineage, reference gates and unmodified scientific criteria.
It rejects 36 damaged copies, including altered target code, response maps,
probe physics, source links and retained values. Probe and completion total
56.2 guarded seconds; this is incremental completion cost, not a whole-case
speedup measurement.

## Refined equilibrium stability

The refined fixed-mixing basin now has an independently checked Jacobian
representation `B + E P` in 20,224 retained coordinates. `B` is a sparse local
operator with 1,201,872 nonzeros; `P` maps to 320 surface-pressure coordinates,
and `E` inserts pressure and its velocity gradients. Assembly uses 832 colored
native JVPs and 321 native VJPs, with separate random and saved-mode product
checks. It takes 57.4 guarded seconds and peaks at 3064 MiB. This decomposition
leaves the primal map unchanged and applies only to the recorded basin state.

A direct Woodbury inverse resolves eight modes nearest one in 19.3 guarded
seconds. Their full-state lifts are independently checked against the
[current native operator](../../benchmarks/results/optimization-continuation/fine-sparse-current-verification/products.json),
with eigenpair residuals below `3e-13`. A full arbitrary-RHS inverse has
original-equation residual `2.63e-10`. The
[coordinate checks](../../benchmarks/results/optimization-continuation/fine-sparse-reduction-current/products.json)
verify omitted-history probes, every newly omitted previous-pressure column,
and continuity of arbitrary native images. These checks do not by themselves
establish dominant-spectrum coverage. Largest-modulus Arnoldi on the represented
operator stops without pairs after 7152 products. A complete dense spectrum
subsequently computes all 20,224 eigenvalues in 1395.9 guarded seconds with
3292 MiB peak and no new ocean-model evaluations. The
[combined certificate](../../benchmarks/results/optimization-continuation/fine-spectrum-certificate.json)
verifies the source archives and links its four dominant values to independent
native full-state modes within `1.31e-14`. The spectral radius is
`0.9982546811077017`, with no represented eigenvalue on or outside the unit
circle. Reuse at a newly solved reference still requires native operator checks.

The adjusted APIs accept an optional host `stability_solver`. It must return
largest-modulus eigenpairs; the response engine checks every supplied pair
against the original operator. Invalid arrays, unresolved residuals, and
unstable modes retain their numerical gates. Solver-specific engines share
the physical map. Thirty-eight relevant tests pass, including native routing,
cache separation, and rejected invalid or unresolved pairs. The fresh full
[equilibrium closure case](../../benchmarks/results/optimization-continuation/closure-equilibrium-current/result.json)
uses this API for its fine reference and finishes in 906.7 guarded seconds with
5039 MiB peak. Fresh native products agree with the saved representation within
`2.52e-14`; its dominant eigenpair residuals are below `1.03e-12`. The fine
state residual is `9.87e-13` and its sensitivity residual is `1.10e-6`, passing
the original gates. All original tendency-fit, withheld-tendency, derivative,
inventory, positivity, and fitted-branch checks pass. Normalized circulation
loss changes from `0.950000` to `0.949788`, missing the required 50% improvement.

## Adjusted responses

`PreparedIntegrator.equilibrium_response` solves the phase-zero timestep
residual. `periodic_response` solves the annual Poincare residual and returns
phase-resolved observations. Both use host Newton-Krylov orchestration over the
existing compiled timestep. Tangents stream through timesteps. Small one-step
maps compile their transpose products; cycle transposes use checkpoint replay.
Implicit sensitivity solves use the same
residual operator and its transpose.

Eligible CPU cycle segments now use shared eight-step compiled reverse blocks.
Outer checkpoints and conservative carry-sized reverse tapes fit the declared
RAM slot budget; other segments retain binomial replay. Native tangent,
finite-difference, and pullback comparisons pass. An annual basin implicit
gradient audit also reproduces the independently measured heat/event VJPs on
unchanged physical kernels. Their scope is native and annual implicit-gradient
verification; case outcomes are indexed separately.

Independent prognostic fields and multistep histories define the state vector.
The equation of state reconstructs density, stability frequency, and enthalpy
fields from tracer histories. Enthalpy-advection tendency histories remain
prognostic coordinates when energy conservation is enabled. Prescribed controls
and clocks remain external.
Declared tracer inventory constraints are checked against the forward map.
The free-surface formulation fixes initial mean sea level; streamfunction
configurations retain the native boundary conditions. Observations use a
completed numerical map so that carried mixing and transport diagnostics are
consistent with the adjusted state.

Newton steps use inexact linear solves and require actual nonlinear residual
reduction. Sensitivity solves use a tighter tolerance and retain independent
residual measurements. The analysis exposes first-order JVP/VJP, JIT, and
sequential vmap through host callbacks. A converged state, resolved sensitivity,
and stable branch are separate checks.

Unresolved one-step linear solves can use a polynomial fallback:
`(I-A^16) x = (I+A+...+A^15) b`, for the original map Jacobian `A` or its
transpose. Its independently measured residual uses the original `(I-A) x=b`
equation, with the existing acceptance threshold. Both attempts remain in the
solver diagnostics. Small, already resolved solves retain ordinary GMRES.

The native equilibrium regression test passes. Equilibrium studies use tolerance
`1e-11`; seasonal studies use `1e-9`. The state solve requires a residual below
one tenth of the configured tolerance. Independent
linear residuals scale with the actual right-hand side, including small physical
sensitivity units. Numerical maps share compiled kernels across solver budgets;
each solver retains its own adjusted states. Objective evaluation rejects an
unconverged state.

The complete prognostic/history basin state reaches residual `9.11e-13`.
Its native observation products pass finite differences, Taylor convergence,
and changed-start observation and gradient comparisons. The
[stability investigation](../../benchmarks/results/optimization-m2/stability-investigation/clustered.json)
resolves the same saved state with four requested eigenpairs and 120 Arnoldi
vectors. Its dominant spectral radius is 0.9965121569 and its independently
computed Ritz residual is `5.58e-12`. The solve takes 704 seconds and 37,390
operator calls. The independent
[native regression report](../../benchmarks/results/optimization-m2/verification-tests/native-equilibrium-compiled-checks.json)
passes all twelve checks, including five finite-difference scales. Optimized estimation,
calibration, perturbation, and closure controls receive the same full-state,
stability, Ritz-residual, and sensitivity checks as the baseline controls.

## Physical configuration

`adjusted_basin` is a 160 km × 200 km × 2000 m Cartesian basin with nonlinear
equation of state, neutral/skew mixing, horizontal diffusion and friction,
implicit vertical mixing, weak wind forcing, ten-day tracer restoring, and
one-day Rayleigh momentum damping. The tracer timestep is six hours and the
momentum timestep is five minutes. It provides a dissipative three-dimensional
ocean configuration for adjusted-response studies. Its support must be assessed
separately from the stock global configuration.

The `study` mode retains the declared scientific windows on alternative
configurations. Global `acceptance` retains the stock-grid requirement.

## Closure and independent reference

The closure augments the native implicit vertical tracer diffusivity. Its law
is fixed when installed; its two weights remain carried differentiable inputs.
The corresponding energy exchange uses the actual augmented diffusivity.

Three native regression tests cover tracer inventories, constant-diffusivity
parity with the ordinary model and its energy diagnostics, dynamic-weight
JVP/VJP and finite differences, and checkpoint replay. Analytical tests also
check conservative projection and a nonnegative-flux representability bound.

Reference generation runs an independent spatially refined Veros model with a
refined timestep. Basin tracer-restoring targets evaluate the analytic forcing
law on the refined coordinates, retaining its vertical temperature gradient.
Tracer inventories and normal face transports are projected
to the coarse grid. Matched-state vertical diffusion corrections subtract the
native coarse process from the projected native fine process. Boundary fluxes
are excluded from this process target. Training normalization uses training
states only. Separate seeds and forcing phases supply withheld states.

The dataset retains projected tendencies, coarse tendencies, corrections,
tracer fields, volumes, and normalization. Rollout targets come from the
refined model. A relaxation to arbitrary nonnegative face diffusivities
provides a lower bound for diagnosing limitations of the positive augmentation
hypothesis. The fitted law does not generate its reference targets.

Equilibrium and annual-cycle comparisons use matching forcing and observation
phases in the coarse and refined models. Withheld adjusted comparisons perturb
the starting state; finite trajectories also change the starting season.
Observation-design ensembles retain the season used for their predicted
transport variance. Refined adjusted references retain full-state, stability,
Ritz-residual, and sensitivity checks in their metadata.

The corrected reference passes all tracer-closure regression tests. A refined
equilibrium investigation reaches full-state residual `9.89e-13`. Its production
linear probe passes with the polynomial fallback. The complete spectrum and
fresh equilibrium case above clear the remaining numerical reference gates.
Seasonal closure has
completed fitting, circulation comparison, and its remaining reference and
derivative audits after the preserved memory stop. Its original circulation-transfer
failure remains in the completed record.

A [saved-state directional audit](../../benchmarks/results/optimization-m2/fine-corrected-products-current/products.json)
confirms that the corrected refined equation retains residual `9.89e-13`.
Its timestep product agrees with central differences at four scales, with
whole-vector relative errors from `6.96e-9` to `6.46e-8`. Reconstructed inputs
differ only in carried tracer-source diagnostics, which forcing recomputes;
the original and reconstructed inputs give the same root residual. This check
does not establish eigenvalue or implicit-sensitivity convergence.

The [sixteen-step operator experiment](../../benchmarks/results/optimization-m2/fine-powered-investigation/products.json)
matches explicit composition within `2.42e-13`, but reaches its 600-second limit
before returning eigenpairs. It supplies no stability or sensitivity acceptance
evidence. The timeout and incremental measurements are retained.
The [larger-subspace experiment](../../benchmarks/results/optimization-m2/fine-wide-arnoldi-investigation/products.json)
uses 480 Arnoldi vectors and returns zero converged eigenvectors after its short
restart budget, in 218 seconds. Increasing the subspace alone does not resolve
the recorded stability check.
The [internal-tolerance experiment](../../benchmarks/results/optimization-m2/fine-ritz-tolerance-investigation/products.json)
also returns zero converged eigenvectors with the composed operator. It retains
the original one-step Ritz acceptance requirement and provides no stability
acceptance evidence.
The [direct-operator comparison](../../benchmarks/results/optimization-m2/fine-direct-arnoldi-investigation/products.json)
matches the public timestep product within `3.59e-14`. Its short restart budget
returns zero converged eigenvectors after 4232 calls and 168 seconds. The direct
operator costs less per Arnoldi call than the sixteen-step composition. A
[longer direct run](../../benchmarks/results/optimization-m2/fine-direct-convergence-investigation/products.json)
also returns zero converged eigenvectors after 28,712 calls in 945 seconds.
No stability check is waived. A
[linearity audit](../../benchmarks/results/optimization-m2/fine-operator-linearity-investigation/products.json)
finds additivity and homogeneity errors below `4.50e-15`, with exact repeatability.
For its normalized random direction, tracer-field gains reach 198 while
velocity-field gains remain near one. This motivates a field-balancing
investigation; it does not establish stability.
The [balanced-coordinate experiment](../../benchmarks/results/optimization-m2/fine-balanced-stability-investigation/products.json)
passes native tangent/transpose contraction and matches the transformed public
product within `2.03e-15`, but returns zero converged eigenvectors after 7897
calls. Balancing alone does not resolve the recorded stability check. Its
scales and failed convergence result remain available for diagnosis.
The [unrestarted spectrum diagnostic](../../benchmarks/results/optimization-m2/fine-ritz-spectrum-investigation/products.json)
uses 320 twice-reorthogonalized Arnoldi vectors in 47 seconds. Its basis
orthogonality error is `1.10e-14`, but the sixteen leading approximate modes
have original-operator residuals between 0.0633 and 0.2699. Their approximate
moduli below one therefore do not certify stability. The saved vectors and
Hessenberg matrix preserve this unresolved convergence evidence.

The [production linear verification](../../benchmarks/results/optimization-m2/fine-production-linear-verification/products.json)
reduces the refined root's sensitivity-probe residual from 2.83064 with ordinary
GMRES to `1.10e-6` with the polynomial fallback, below the existing `1e-5` check.
Both attempts are retained. Thirteen solver regressions pass, including tangent
and transpose solves with tiny right-hand sides and rejection of an invalid
original residual. A native regression also passes polynomial composition and
transpose parity, finite differences, and failure propagation. Stability
acceptance was not established by that experiment.

Later recycled inverse solves resolve their original equations, but the
sixteen-step inverse-image extraction still leaves its best eigenpair residual
near `1.03e-4`, above `1e-5`. A fixed complex-shift solve and a saved-space
correction also fail their original equations. The subsequent
[projected correction pilot](../../benchmarks/results/optimization-continuation/fine-projected-correction/products.json)
excludes the approximate eigenvector from a Jacobi-Davidson correction space.
Its projected polynomial identity agrees within `7.6e-13`, but four outer
iterations leave original projected-equation residual `0.773`, with solver
stopping code four. The 64.1-second pilot preserves the same physical sources
and saved root. It supplies no accepted eigenpair or stability decision.
Projection alone has not supplied an adequate preconditioner.

The [subsequent method index](../../benchmarks/results/optimization-continuation/fine-stability-methods-verified-index.json)
binds eleven diagnostic reports to identical saved state/input arrays and
unchanged frozen physical sources. Direct reconstruction avoids rebuilding the
reference-training trajectories and revalidates the root and saved complex
Jacobian image in fifteen seconds. Local history/Coriolis, sparse pressure,
continuity, constrained-inverse, and native velocity-to-tracer preconditioners
pass their respective algebra checks but fail bounded native correction solves.
Right preconditioning retains the original equation residual as its minimized
quantity; the tested right-preconditioned solves still stagnate near one.
No candidate is accepted, and extending those solves unchanged is unjustified.

A [retained-coordinate gate](../../benchmarks/results/optimization-continuation/fine-reduced-gate/products.json)
uses 20,544 coordinates, reconstructing current vertical velocity by native
continuity and omitting unused histories. Two independent discarded-history
probes have zero retained feedback; a subsequent check finds both vanish after
three native products. The saved candidate's full-state lift has residual
`5.88e-5`, still above `1e-5`. Largest-modulus Arnoldi in the retained coordinates
returns no converged eigenpairs after 1599 products, and a bounded reduced
correction also fails. The structural checks do not establish dominant-spectrum
coverage or a stable branch. These probes total 194.8 guarded seconds, with
peaks below 1329 MiB. The subsequent sparse-plus-pressure spectrum above supplies
the independent dominant-mode evidence missing from these probes.

The [aligned local report](../../benchmarks/results/optimization-continuation/closure-local-aligned/result.json)
completes all 26 original checks. Tendency/rollout derivatives, conservative
projection, closure-only budgets and control checks pass. Training, withheld
improvement and circulation transfer fail. An independently reconstructed dual
certificate over 640 wet state-columns bounds the nonnegative added-diffusion
loss below by `0.5265576545`, against the required `0.0999897044`. Its primal-dual
gap is below `3e-14`. This excludes the training target within a larger family
than the two-weight law on the physically aligned dataset.

The [aligned trajectory report](../../benchmarks/results/optimization-continuation/closure-trajectory-aligned-refined/result.json)
completes all 27 original checks, passing both tendency targets and every
numerical gate. The initial corrected run stalls after 64 Gauss-Newton
iterations per start. A saved-data diagnostic reproduces the objective without
reference integrations and resolves it in two exact-curvature steps. The
complete refined rerun meets the unchanged `1e-7` gradient tolerance with norm
`5.70e-13` and training loss `0.2558547512`. Circulation transfer still misses
its required improvement. The
[finite-case audit](../../benchmarks/results/optimization-continuation/aligned-finite-closure-refined-audit.json)
binds physical faces, full program sequences, source archives and independent
column bounds. These outcomes do not exclude other closure laws or objectives.

The [recorded shifted-domain seasonal report](../../benchmarks/results/optimization-m2/analytic-reference-verification/closure_seasonal.json)
passes tendency derivatives, all three fits' convergence checks, training and
withheld tendency targets, and closure-only tracer conservation. Training loss
falls from 193.187 to 0.263931. Its refined annual reference passes state,
stability, Ritz, and sensitivity checks. Circulation-transfer error falls from
0.938134 to 0.937940, below the required improvement. The initial worker reached
6601 MiB against its 6500 MiB cap before completing rollout derivative validation. A
[staged continuation](../../benchmarks/results/optimization-m2/seasonal-closure-resume/execution-index.json)
reconstructs and saves the missing refined rollout observations, then audits
the saved fitted controls in a fresh process. It preserves the original stop
and fit evidence, checks source and dataset agreement, and separates the
refined-reference allocations from the derivative audit.

Both continuation stages passed on the recorded shifted-domain dataset.
Reference reconstruction took 2402 seconds and the remaining numerical audit
762 seconds with a sampled peak of 5345 MiB. The scientific circulation-transfer
failure remains visible. Corrected same-domain seasonal reference validation
is established by the complete case described above.

## Verification execution

`python -m benchmarks.ad_demos.m2` runs the fourteen adjusted-response and
closure cases in separate guarded workers. Reports preserve failed checks,
resource stops, source snapshots, dataset hashes, and actual configurations.
JSON reports under `benchmarks/results/` are ignored by Git.

Large global and native adjoint allocations run serially. All fourteen selected
programs now have complete numerical and independent-reference outcomes,
including seven scientific failures. The corrected equilibrium case uses the
explicit optional stability provider and a source-bound staged completion.
The standard runner uses its default eigensolver unless a setup declares a
provider. Recorded configurations and source versions delimit these results;
the full batch has not been rerun on every current source.

All 106 tests in the ten-file regression suite pass across two processes. The
first process records 105 passes before reaching its 6000 MiB memory limit;
the final two checkpoint tests pass in a fresh process, with one overlapping
test. The
[aggregate report](../../benchmarks/results/optimization-m2/verification-tests/tests-compiled-equilibrium-aggregate.json)
verifies every collected test's pass and matching numerical and test source
hashes across both batches. It preserves the original resource stop. Coverage
includes native equilibrium derivatives and changed starting states, cycle
transpose agreement across checkpoint budgets, observation-season conventions,
refined-reference stability rejection, constrained boundary optima at three
observation scales, and exact-fit stopping without hiding other solver failures.
Detailed native equilibrium checks are saved alongside it.
After correcting the finite-response grouped timestep wrapper, all 24 affected
tests also pass in two memory-bounded batches. The
[focused report](../../benchmarks/results/optimization-m2/verification-tests/public-step-finite-tests-aggregate.json)
preserves both batches and matching source hashes.

The [equilibrium sensitivity case](../../benchmarks/results/optimization-m2/current-verification/sensitivity_equilibrium.json)
passes all checks in 1917 seconds with a sampled peak of 4059 MiB. Its full-state
and stability results match the native regression case. Its scalar directional
product is 0.0350208076, with agreement at all five finite-difference scales.
The [seasonal sensitivity case](../../benchmarks/results/optimization-m2/current-verification/sensitivity_seasonal.json)
passes all checks in 1870 seconds. Its full-state residual is `8.77e-11`,
spectral radius is 0.00653, independently evaluated stability residual is
`9.76e-16`, and sensitivity residual is `6.29e-11`. All five finite-difference
scales agree with the scalar directional product 0.0223073049.

The [seasonal precision investigation](../../benchmarks/results/optimization-m2/periodic-precision/precision.json)
validates the annual root at tolerances `1e-9` and `3e-10`. The full-state
residuals are `8.77e-11` and `2.99e-11`. The scalar objective and directional
product remain consistent between those roots. At the first root, tangent and
adjoint contractions agree within `2.3e-15`, and all five finite-difference
scales agree. This supports the configured seasonal tolerance, which also
passes the full seasonal sensitivity case.

Small equilibrium maps fuse construction, the native step product, the ordinary
primal step, and state packing into one compiled product. Failure codes still
propagate through the public API. The
[public product benchmark](../../benchmarks/results/optimization-m2/operator-profile/public-product-profile.json)
uses the verified 9408-coordinate state and measures 1000 products in 1.34
seconds, against 12.57 seconds for per-step execution, a factor of 9.36. Product
differences are below `2.11e-14`, and the scalar finite-difference check passes.
This measures the equilibrium product, not an entire optimization run.
Native one-step and seven-step checkpoint tests pass, including numerical
failure propagation through the compiled equilibrium product.

The [production transpose audit](../../benchmarks/results/optimization-m2/performance-audit/transpose-production/transpose.json)
compares compiled one-step adjoints with the checkpoint path on the same saved
9408-coordinate equilibrium. Ten calls take a median 0.0578 seconds rather than
0.805 seconds, a factor of 13.9. State and input cotangents differ by at most
`2.85e-14`, and tangent/transpose contractions agree. The first call with a warm
compilation cache takes 3.45 seconds; the prototype's uncached compilation takes
36.5 seconds. These timings measure the operator, not total solver throughput.
The native equilibrium regression passes checkpoint-path parity, finite
differences, and numerical failure propagation. The unchanged seven-step
checkpoint regression passes in a separate process. Compiled equilibrium
transpose calls are counted separately from checkpoint replay.

Small adjusted states use a compiled loop for forward cycles and streamed
cycle tangents. The loop carries one primal and tangent state and reuses its
numerical body across cycle lengths. The
[production cycle benchmark](../../benchmarks/results/optimization-m2/cycle-profile/api-profile.json)
measures 2.26 seconds for a 1440-step tangent cycle against 7.00 seconds for the
host loop, a factor of 3.09. Primal fields match exactly; the largest tangent
field difference is `9.9e-15`. Compilation costs 17.8 seconds on the first short
call and is reused for the annual call. This result is specific to the basin
configuration and measured CPU allocation. Larger states retain per-step
execution.

A [device comparison](../../benchmarks/results/optimization-m2/gpu-profile/)
on an RTX 3060 measures the warmed 1440-step compiled forward-plus-tangent cycle
at 9.55 seconds on GPU and 2.83 seconds on CPU with the same four logical CPU
threads. GPU execution is 3.38 times slower for this small basin. Each device's
compiled cycle agrees with its per-step primal and tangent results. All four
native CUDA TDMA derivative tests pass in float32 and float64. The small basin
studies therefore retain CPU execution; these timings do not determine device
selection for larger grids or adjoints.

Adjusted APIs expose their RAM checkpoint budget. The M2 basin runner defaults
to 64 slots; other setup defaults remain four. For 1440 timesteps, increasing
from four to 64 slots reduces scheduled replay from 13,708 to 2,817 steps.
The [checkpoint regression batch](../../benchmarks/results/optimization-m2/verification-tests/checkpoint-budget-tests.json)
passes all 49 selected tests, including native cycle transpose and finite-
difference agreement, and identical transposes across checkpoint budgets.
It takes 133 seconds with a sampled process-tree peak of 3186 MiB.

The [equilibrium estimation case](../../benchmarks/results/optimization-m2/current-verification/estimation_equilibrium.json)
passes every numerical and scientific check. Its unregularized fit converges
in three accepted iterations to loss `9.75e-18`; the fitted controls agree with
the synthetic truth. The run takes 3214 seconds with a sampled peak of 4016 MiB.

The [equilibrium calibration case](../../benchmarks/results/optimization-m2/current-verification/calibration_equilibrium.json)
passes every numerical and scientific check in 2221 seconds, including the
selected fitted branch's state, stability, and sensitivity residuals.

The [seasonal estimation case](../../benchmarks/results/optimization-m2/current-verification/estimation_seasonal.json)
passes all numerical and scientific checks in 1967 seconds. Its six-control
unregularized fit converges in three accepted iterations to loss `8.08e-17`.
Training, withheld-region, recovery, budget, and fitted-branch checks pass.

Constrained searches evaluate smooth trial controls while SLSQP enforces the
control-radius constraint. Feasibility restoration uses a dimensionless squared
violation with a resolved stopping tolerance. A near-feasible result enters the
normalized constrained cost solve, which retains the original physical slack
requirement. The [regression batch](../../benchmarks/results/optimization-m2/verification-tests/constrained-setup-tests.json)
passes all 32 tests, including known boundary optima and infeasible searches
across three observation scales. The [equilibrium perturbation report](../../benchmarks/results/optimization-m2/current-verification/perturbation_equilibrium.json)
completes all numerical checks in 5852 seconds. Both selected branches have
full-state residuals below `9.46e-13`, spectral radii below 0.996513, independent
Ritz residuals below `3.10e-11`, and sensitivity residuals below `5.39e-9`.
The heat redistribution improves its objective and respects tracer budgets.
Three feasibility-restoration searches converge to nearly identical unit-radius
controls, yielding overturning 1.041564 Sv against the requested 0.979551 Sv.
The ten-percent target and complementarity checks fail. These searches support
the recorded shortfall but do not certify global infeasibility.
The [seasonal perturbation report](../../benchmarks/results/optimization-m2/current-verification/perturbation_seasonal.json)
completes in 11,023 seconds with all numerical checks passing. Its three
feasibility searches converge in six, seven, and eight iterations to nearly
identical unit-radius controls. Their best
overturning is 0.796101 Sv against the requested 0.758429 Sv, a reduction of
about 5.53% from the baseline. The ten-percent target and complementarity
checks fail. Both selected branches pass state, stability, independent Ritz,
and sensitivity checks, with residuals below `8.39e-11`, `1.38e-15`, and
`7.31e-11` for state, Ritz, and sensitivity respectively. Their spectral radii
are below 0.006533. Derivative, heat-improvement, and tracer-budget checks
also pass. These searches do not certify global infeasibility.

The [seasonal calibration case](../../benchmarks/results/optimization-m2/current-verification/calibration_seasonal.json)
passes every numerical and scientific check in 1740 seconds. Its three-control
fit converges in three accepted iterations to loss `9.58e-16`, recovering
`(0.15, 0.275, 0.4)`. The fitted annual branch also passes full-state, stability,
Ritz-residual, and sensitivity checks.

The [equilibrium observation case](../../benchmarks/results/optimization-m2/current-verification/observation_equilibrium.json)
passes its numerical products, finite T/S predictions, and nonlinear
future-transport variance check. The selected observations reduce predicted
variance by 16.64%, below the required 20%. An
[information bound](../../benchmarks/results/optimization-m2/current-verification/observation-equilibrium-information-bound.json)
uses the full candidate Jacobian's largest singular value, 0.487112. With the
specified unit prior and normalized observation-error covariance, every candidate
subset's posterior covariance is at least `I / (1 + 0.487112²)`. Even all candidate
observations therefore cannot reduce any linear target's variance by more than
19.18%. This bound applies to the recorded local Gaussian model. Halving the
observation standard errors at the selected locations gives a modelled reduction
of at least 42.25%; that scenario makes no instrument-cost assumption.
