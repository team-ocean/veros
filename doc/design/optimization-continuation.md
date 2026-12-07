# Optimization implementation continuation

This record preserves investigation stages, their sources, and their original
criteria. Pending-work statements describe those stages. Use the
[support status](optimization-completion-gates.md) for current gates and the
[implementation and research plan](optimization-implementation-plan.md) for
execution priorities. Resource stops and unresolved investigations do not
establish the missing capabilities.

## Closure reference alignment and recorded stability results

The [physical-domain audit](../../benchmarks/results/optimization-continuation/reference-domain-alignment-audit.json)
identifies a physical mismatch in all five old closure references. Their saved
refined Cartesian grids are
shifted by 10 km in both axes relative to their coarse grids. Native origins
specify the first positive-side interior face; retaining the origin while
halving cell widths translates the physical boundary. Index-based projection
can conserve inventories while comparing different domains.

New reference generation corrects the fine origins, checks all parent physical
faces before expensive sampling, and saves coarse/fine coordinates and widths.
The closure program stops before fitting an unaligned reference. Independent
saved-face verification rejects missing, shifted, altered or inconsistent data.
Fourteen native reference/closure tests pass. Corrected local and trajectory
cases now complete all 26 and 27 original checks, with scientific failures
retained. Their [audit](../../benchmarks/results/optimization-continuation/aligned-finite-closure-refined-audit.json)
verifies source archives, full program sequence, exact horizontal alignment and
independent column bounds. Local nonnegative diffusion has a certified loss
bound `0.526558`, above the required `0.09999`. The first trajectory attempt
retains an optimizer-convergence failure. Reconstructing its objective from
saved data takes 9.4 guarded seconds without reference rollouts; two exact-
curvature steps resolve the original criterion. The complete refined rerun
reaches gradient norm `5.70e-13`, retaining only the circulation-transfer failure.
Local and refined trajectory cases take 93.5 and 152.5 guarded seconds. Fifty-
eight focused fit, alignment and evidence regressions pass. No acceptance
threshold changes.

The M2 completion snapshot records fourteen complete programs: seven fully pass
and seven retain scientific failures. At that snapshot, seventeen of 35 cells
pass, ten
complete with failed checks, one has unresolved derivative verification,
one has an unresolved statistical closure reference, two finite geometry
cases await full validation, three geometry reference responses remain
unimplemented and one
has an observation exclusion with an unfinished ensemble. The
[inventory](../../benchmarks/results/optimization-triage/assessment-m2-completed-current.json)
retains recorded outcomes alongside the reopened validation and totals 58.38
guarded worker-hours at that snapshot.

The recorded equilibrium closure completes thirty-six checks with circulation
transfer as its sole failure. Its sparse-plus-pressure representation reduces
76,032 coordinates to 20,224; independent native products agree within
`2.52e-14`. Assembly takes 57.4 guarded seconds, inverse/eigenpairs 19.3 seconds,
and the complete spectrum 1395.9 seconds with 3292 MiB peak. The spectral radius
is `0.9982546811077017`. The complete case takes 906.7 seconds with 5039 MiB peak.
The [certificate](../../benchmarks/results/optimization-continuation/fine-spectrum-certificate.json)
remains valid for that recorded state and operator. Correcting the domain
changes analytic forcing and the adjusted state, requiring fresh numerical and
scientific validation. Reuse the algorithms and evaluate old states as warm
starts; do not transfer their eigenvalues to a different operator unchecked.
These basin results do not establish adjusted global support.

The [aligned equilibrium preflight](../../benchmarks/results/optimization-continuation/aligned-fine-equilibrium-preflight.json)
uses six native map/product calls and no root solve, taking 15.2 guarded seconds.
The old root's residual becomes `4.41e-4` on the corrected domain. Retained
forward relaxation over 9896 steps takes two workers totaling 51.2 guarded
seconds and reaches `1.23e-11`; old-mode products change by about `1.4e-4`.
A 16.3-second checked approximate-inverse correction reaches `1.10e-12`, then
line search fails. These measurements remain above the original `1e-12` state
gate. The old matrix is used only for checked preconditioning. Fresh assembly retains
all 832 colored JVPs and 321 native VJPs. Its last harness check divides the
zero imaginary part of a real eigenmode by zero; that terminal failure is
preserved. A separate native verifier reuses the saved assembly, checks five
nonzero random/mode probes to `4.06e-14` relative error, and checks its transpose
to `5.93e-16`. Assembly and completion cost 69.9 and 47.8 guarded seconds.
The fresh inverse gives linear residual `9.94e-13`, but nonlinear line search
still cannot improve `1.10e-12`. Three fixed-point history projections also fail
the original gate. Diagnostic continuity reconstruction reaches `1.0864e-12`,
still above the gate. Thirty-two bounded Anderson iterations cost 12.4 guarded
seconds without improvement. The [progress audit](../../benchmarks/results/optimization-continuation/aligned-equilibrium-progress-current.json)
binds the retained states and excludes an unused export with a stale mapped
state. No dense spectrum is repeated at an unresolved state, and no impossibility
claim follows from these failed corrections.

Corrected seasonal closure completes all 37 original checks in 1406.2 guarded
seconds at 5186 MiB peak. Thirty-six pass. The fitted law passes both tendency
targets, but circulation loss changes only from `0.900179` to `0.900145`, failing
the original 50% improvement criterion. The
[case verification](../../benchmarks/results/optimization-continuation/closure-seasonal-aligned-verification.json)
binds the full program, source/archive/runtime lineage, independent fine state,
aligned reference and native numerical gates, and rejects 29 damaged copies.
The actual tolerance and sample checks are recomputed from retained data.

Its [fine stability investigation](../../benchmarks/results/optimization-continuation/aligned-seasonal-progress.json)
retains an initial 600-second timeout and all 32 completed products. An enlarged
Krylov/Ritz space reuses them, refreshes old mode directions on the corrected
annual map and adds residual directions. The final stage reuses 48 products and
adds ten basis products; all four independent native eigenpair checks pass below
`8.64e-6`. The measured radius is `0.00653501`. The three workers total 1223.3
guarded seconds. The full case separately relaxes its declared held-out initial
state to `3.99e-11`, verifies operator holdouts below `6.12e-12`, and resolves
the fine implicit sensitivity to `1.71e-8`. Earlier root and mode candidates
supply computational reuse without replacing starting-state independence.

A 13.4-second equilibrium diagnostic-block probe retains every state coordinate.
Moving vertical velocity toward its future diagnostic value reduces its own
residual but creates salt residuals above `6e-11`; the coupled gate still fails.
The subsequent [density oracle](../../benchmarks/results/optimization-continuation/gsw-anomaly-accuracy.json)
proves exact polynomial equivalence over rational coefficients and compares 64
saved states with 80-digit arithmetic. Centering the density anomaly lowers
maximum error from `4.42e-13` to `7.87e-15`. An isolated native
[prototype solve](../../benchmarks/results/optimization-continuation/aligned-fine-equilibrium-centered-density.json)
reaches `5.13e-13`, including repeated full-state checks. Restoring the earlier
quotient-subtraction arithmetic gives `1.097e-12`. Centered anomaly evaluation
is now adopted after independent primitive accuracy and derivative checks.
Three fresh production maps at the candidate give `5.1263e-13`, below the
unchanged `1e-12` gate. Fresh dominant-spectrum and independent complete-case
validation follow that state prerequisite; earlier failed points remain in the
record.

## Independent finite geometry references

`PreparedIntegrator.grid_reference_error` now delegates to a setup-owned
provider. The research provider prepares a distinct spatially refined native
model on fixed reference levels, reconstructs candidate wet depths, initial
tracer profiles, face transports and histories, and compares completed fields.
Native timestep areas remain unchanged. Exact face-integrated spherical areas
define the comparison measure and preserve constants and physical inventories
under refinement. Native inventory differences between resolutions are reported
separately; the stock uniform angular refinement retains the expected
`-1.523e-4` midpoint-area difference.

Native tests verify the measures, newly wet initialization, aligned face
transports and initialization derivatives. A global preflight uncovers invalid
staggered spacings when nonuniform layer widths are simply divided and repeated.
The corrected construction uses positive parent dual spacings and retains every
parent vertical face. Ratios two, three and four are tested. The corrected
90×40×15 to 180×80×30 global one-step/two-step comparison takes 38.5 guarded
seconds, produces finite error `0.594439`, and has physical projection residuals
below `2e-15`. Its initial temperature/salinity inventory errors are below
`6e-16`. The failed first refinement is preserved.

The finite response wrapper uses streamed native tangents and host checkpoint
pullbacks for both models, including the conservative fine-initialization
pullback. Audit metrics are nondifferentiable. Native API tests pass JVP,
checkpoint VJP, finite differences, JIT, and primal replay. A callback-thread
allocation failure is retained; tracing contexts now initialize their local
distribution default while preserving an existing flag. Thread and early-stop
regressions pass. Unimplemented adjusted/statistical reference modes fail
before ocean setup.

The global public-reference objective passes its scalar JVP against three
finite differences. Its first full-state transpose attempt stops at the memory
reserve with 11325 MiB sampled peak after 165.8 seconds. A retry releases graphs
between reverse stages and completes the coarse checkpoint adjoint, but stops
during the fine checkpoint at 11466 MiB after 176.4 seconds. Both failures are
retained. The scalar grid-design objective has one input, so its complete
control Jacobian needs one streamed JVP and supplies an explicit transpose.
That route passes in 69.9 guarded seconds at 7552 MiB and agrees with the saved
JVP and three finite differences. Fresh startup Taylor checks cost 63.5 seconds
without another derivative product.

After the local case's declared twelve-day preparation, the independent error
is `0.437303` and its grid-control derivative is `3.943268`. All eight original
reference/gradient gates pass, including the finite-difference plateau and
Taylor remainder, in 158.8 guarded seconds at 7875 MiB peak. The
[component audit](../../benchmarks/results/optimization-continuation/geometry-reference-progress.json)
binds these results, both resource stops and thirty-one distinct regression
nodes. Small native checkpoint VJPs pass independently; the global fine-state
checkpoint VJP remains unverified. No full geometry matrix case is accepted.
The trajectory default matches the declared 30 days; its full reference and
fit still require verification, with unchanged scientific window checks.

## Implemented components

**Coincident-interface remap derivatives.** A production global one-step geometry
probe passes canonical primal consistency but fails all heat, AMOC and ACC
finite differences by about 9–10% across three scales. Its transpose is skipped.
A control-only probe localizes large temperature/salinity tangent defects before
any ocean timestep while depth and cell-fraction products agree. A 4.8-second
constant-tracer counterexample reproduces errors up to `1.48` on irregular
widths. Separately clipped cell integrals can split the coincident-face tangent
inconsistently after floating-point division. Evaluating one continuous
cumulative primitive reduces the analytic errors below `1.3e-14`. All eleven
remap tests pass, including native geometry budgets and checkpoint pullbacks.
Thirty-five additional energy/history remap, independent-reference and setup
regressions pass. In the stock default global one-step rerun, all three AMOC
and ACC finite differences agree after correction, while heat and tracer-profile
products remain unresolved. The transpose is skipped. The existing opt-in nonstable neutral-slope policy passes a separate one-step
study: canonical primal consistency, all three heat/AMOC/ACC and full-vector
finite differences, and the checkpoint transpose contraction (`4.93e-14`
relative error). Full-vector finite-difference errors are `3.0e-8` to `2.6e-7`.
The policy's forward observations differ from default by `8.24e-9` in relative
norm at this point. The bounded worker takes 170.4 seconds and peaks at 7621 MiB.
The [combined audit](../../benchmarks/results/optimization-continuation/remap-coincident-completion.json)
binds 46 native/core/reference/setup tests and both policy outcomes. This is
one-step study evidence; default-policy derivatives, full geometry cases and
the independent grid objective remain unresolved.

**Public partial-cell TKE/EKE support.** The
[support audit](../../benchmarks/results/optimization-continuation/wgrid-tke-eke-support-verification.json)
binds coupled new-wet/discrete-channel tests, an independently initialized
open-grid comparison, four fresh public setup tests, and forty-eight
policy/inventory regressions. TKE alone, EKE alone, and combined setups pass
moving-grid and new-wet inventories, energy records, and resting states. The
combined public state, settings, and forward evolution match the allocated
preflight. Source/AST checks retain its finite-difference and checkpoint results
across a production edit that only removes the TKE/EKE guards. Other unsupported
physics remains guarded. The channel workers and public/policy/global probe,
including the preserved subsecond pytest-hook setup failure, total 258.7 guarded
seconds. Per-node phase records retain completed work through future stops.

The stock default global geometry physics runs twelve preparation steps and
one response step with finite fields and maximum measured CFL `0.2712`.
This is finite primal evidence, not physical positivity or matrix acceptance.
A [paired energy-sign audit](../../benchmarks/results/optimization-continuation/global-partial-energy-sign-verification.json)
finds active negative TKE/EKE on day one in midpoint partial cells and the
full-cell limit. An independent NumPy implicit column solve reproduces the
worst TKE value, `-5.48834e-5`, within `7e-21`. Initial TKE is zero, the net
buoyancy-work source is `-3.06853e-8`, and the advective tendency is zero.
The native startup therefore supplies a counterexample to nonnegative energy
states. The paired thirteen-day probe takes 16.9 guarded seconds. No positivity
policy change or unique explanation of the ten-year derivative is established.
The research setup now defines the native Panama channel and nearest-reference-
ocean monthly forcing extension. Six setup tests pass, including compiled
new-wet forcing and the basin's explicit rejection of an unavailable dry-cell
sill. A global prefix probe verifies connectivity, relaxed/discrete geometry,
forcing and inventories. Derivative products and the independent geometry
reference remain incomplete; no geometry matrix case clears.

**Energy stratification and remapping.** EKE's stratification integral now clips
native W quadrature weights by their occupied fractions. Twelve native tests
pass independent interval weights, dry and equatorial limits, full-cell parity,
and geometry derivatives. The original 70×60×50 PyOM diffusivity comparison
also passes. TKE/EKE and all stored advection tendencies retain occupied-W
inventories through level movement and column-volume changes. Newly wet columns
receive conservative pooled inventories; removed-column inventories redistribute
over the retained domain. Lagged `K_diss_v`, consumed by TKE's diffusivity update,
retains its nominal-W work integral. Density, continuity, and active energy
diffusivities rebuild after remapping.

The [stage audit](../../benchmarks/results/optimization-continuation/wgrid-energy-remap-completion.json)
binds twenty remap tests, twelve stratification tests, nine existing fixed-mixing
regressions, one public full-cell coupled test, and two allocated partial-cell
coupled preflights. Coupled tests check independent energy contents and rates,
two timesteps, finite differences, and checkpoint pullbacks. The twenty remap
checks reuse eighteen unchanged passing tests after source/runtime/AST checks
and selectively rerun two constant-field cases on an admissible grid with a
nonzero W-volume change. Failed fixtures and harness calls remain preserved.
All ten workers, including the failed attempts, total 311.1 guarded seconds.
Energy vertical remapping is supported. These component checks feed the public
support audit above and clear none of the five geometry matrix cases.

An [expanded native preflight](../../benchmarks/results/optimization-continuation/wgrid-turbulence-settings-completion.json)
also passes both closed and cyclic cases with nonlinear EOS5, neutral/skew
diffusion, harmonic friction, global-setup turbulence coefficients, and unequal
momentum/tracer timesteps of 150/300 seconds. Independent energy contents and
rates, two coupled steps, geometry finite differences, and checkpoint pullbacks
pass in 191.5 guarded seconds with 3852 MiB peak. Forty-six public-guard,
PyOM-policy and inventory regressions pass. These are allocated-field basin
preflights; their metrics, forcing and timestep sizes differ from the global
setup. The public support audit adds coupled newly wet/discrete channels and
setup acceptance while preserving that scope distinction.

**Occupied-volume energy advection.** TKE/EKE flux divergences now divide by
occupied W volumes. Superbee Courant spacings retain native full-cell metrics
and scale by the donor's occupied-to-nominal W width. The energy CFL monitor
uses those same spacings. Host and compiled diagnostics reject nonfinite values
in every CFL field, including the W-grid fields. The
[advection-stage audit](../../benchmarks/results/optimization-continuation/wgrid-advection-completion.json)
binds thirty-four distinct native tests and fresh original 70×60×50 PyOM TKE
and EKE comparisons. It covers constant fields, random inventories, donor-sign
reconstruction, geometry products, the full-cell limit, and CFL rejection.
The first batch passed twenty-six tests; eight constant-field checks failed
because their budget normalization used a near-zero tendency. Their selective
rerun uses physical face transfers and passes both constant and random fields.
Unchanged production hashes, dependencies, and test ASTs justify retaining the
other twenty-six results. Both failed and successful reports are preserved.
The two native batches and two fresh PyOM comparisons total 75.1 guarded
worker-seconds. The geometry integral, remapping and public support audits bind
the remaining TKE/EKE prerequisites. Forty-six public-guard,
PyOM-policy, and inventory regressions also pass on the updated sources.
Formatting, Flake8, and whitespace checks pass.

**W-grid energy transport.** Horizontal W-grid transports now use occupied
U/V face thicknesses and the native half-cell surface energy quadrature. The
previous normalization changed a constant energy field in a closed full-cell
flow, despite conserving its total inventory. Native TKE and EKE reproductions
show a one-step surface error of `3.64e-4`. The correction preserves a constant
passive field to about `4e-22` in tendency units and occupied column transports
to `2.3e-16` in the tested fixtures. Ten native tests pass, including actual
TKE/EKE kernels, random-field inventories, geometry products and finite
differences, and exact full-cell-limit parity. Two geometry-specific fixture
combinations are skipped. Their guarded worker takes 17.5 seconds with 890 MiB
peak. This is a shared prerequisite for the coupled energy verification above.
Inventory roundoff is normalized by the physical face-transport magnitudes.
A constant field has zero exact tendency, so normalizing by the resulting
tendency is ill-conditioned. The initial correction pilot retains its failed
`2.85e-12` tendency-normalized check; the corrected physical-flux residual is
below `1.3e-18` for the constant fields. No existing matrix criterion changes.

The original 70×60×50 PyOM W-grid comparison also passes after normalizing
its reference surface horizontal velocities by two. Its two new compatibility
guards pass: Veros-only partial-cell and nonstable-neutral options are skipped
when disabled and rejected when enabled. Serial comparison requires the
retained Fortran libraries, `UCX_TLS=self`, and disabled pytest forking after
JAX initialization. The failed forked harness, missing-library and socket
initializations remain recorded. The
[combined verification](../../benchmarks/results/optimization-continuation/wgrid-transport-current-completion.json)
binds native/PyOM sources, tests, original defects, and the corrected pilot.
It reuses the PyOM result across a formatting-only source change after checking
AST equality.

A separate global diagnostic changes only this function in the frozen early
trajectory's physics and restores the identical prepared carry. It stops at
day four in 53.0 guarded seconds with 3340 MiB peak. The `1e-5` TKE field
secant still has relative tangent error `8.01`; two smaller perturbations give
`0.0071` and `0.0342`. Short-horizon heat and AMOC comparisons pass. This does
not resolve M1 or justify a ten-year rerun by itself. Historical global results
retain their recorded source scope because the correction changes full-cell
turbulence advection. The updated
[inventory and cost audit](../../benchmarks/results/optimization-triage/assessment-continuation-wgrid-transport.json)
keeps the case tally unchanged and records 55.15 guarded worker-hours.

**Occupied energy volumes and diffusion.** The TKE/EKE kernels
use native W intervals clipped by physical bathymetry. Shared lateral fluxes
use the smaller occupied W face and divide by the receiving occupied volume.
Twelve tests on nonuniform closed/cyclic stepped grids pass independent interval,
inventory, self-adjointness, dissipation, and geometry-product checks in 11.0
guarded seconds with 774 MiB peak. Derivatives are piecewise within the clipping
and shared-face branches.

Vertical diffusion and source/sink updates use occupied energy volumes. Existing
mechanical and thermal work densities retain their native nominal W quadrature.
Forcing converts by nominal/occupied width; published dissipation converts by
occupied/nominal width. Energy records distinguish those work weights from
prognostic energy volumes. Twenty kernel/transport tests pass in 29.7 guarded
seconds with 1058 MiB peak, with two inapplicable fixture combinations skipped.
They include independent power budgets at each energy's native timestep,
surface-flux correction, records, geometry JVP/VJP and finite differences, and
full-cell-limit parity. Forty-six public-guard and inventory tests also pass.
The original 70×60×50 TKE and EKE PyOM integrations pass without modifying
reference outputs in 9.0 and 9.8 guarded seconds respectively.

The [stage audit](../../benchmarks/results/optimization-continuation/wgrid-energy-completion.json)
binds sources and tests, including node-specific Git source bindings for two
mislabelled raw PyOM test snapshots. It retains the first failed kernel run.
That run exposed nonperiodic random energy halos in the cyclic fixture and a
native split-scheme limitation: lateral mixing follows surface clipping and
can reintroduce a small negative TKE under strong negative surface forcing.
The corrected fixture closes every power budget; the negative-TKE observation
remains a stated limitation. No existing matrix gate is relaxed.

Turbulent advection/CFL normalization, the EKE geometry-dependent integral,
energy/history remapping, wet-column initialization, and coupled timestep and
checkpoint verification remain unfinished. All public turbulence guards remain
active, and no geometry case is promoted by these component tests.

**Vertical remapping.** `PreparedIntegrator.with_vertical_grid` rebuilds
vertical coordinates, density, partial fractions, and continuity while
conservatively remapping tracers, horizontal momentum, and their histories.
The reconstruction has a continuously differentiable inventory primitive at
old cell interfaces. Nonnegative cell averages remain nonnegative in exact
arithmetic. The underlying projection also handles different old/new level
counts; the model transform retains its fixed level count and wet depth.

The native test includes nonzero momentum histories, tracer inventories,
resting states, trajectory finite differences, and checkpoint pullbacks.
Prescribed volume sources require a declared compiled
`rebuild_vertical_forcing` hook. The basin's analytical restoring targets are
reevaluated on the new coordinates. Changing that hook requires repreparation.
Turbulence-energy remapping remains unsupported. Bathymetry updates now also
accept an explicit column-inventory policy. The default retains concentrations;
``conserve=("temp", "salt", "momentum")`` stretches profiles in relative depth,
conserves tracer and momentum inventories and histories, and reconstructs the
dependent fields. Nine remapping tests pass, including volume changes,
interface-crossing derivative convergence, native trajectories, and checkpoint
pullbacks. Positive layer widths can produce negative spacings under the native
staggered-grid construction. The transform now checks those spacings and retains
the original metrics on rejection. Both full-cell and partial-cell regressions
reproduce the missing check before the fix; the complete suite passes in 49.0
guarded seconds with 2176 MiB peak. This policy does not create water in newly
wet columns.

**Partial-cell horizontal friction.** Harmonic friction integrates stress over
shared wet faces and divides its divergence by occupied momentum volumes.
Tests cover free-slip momentum conservation, kinetic-energy dissipation for
both wall conditions, metric scaling, geometry derivatives, and full-cell
rollout parity. Its setting guard is removed. Fixed-mixing energy support is
verified below; turbulence and other unsupported-physics guards remain. This does not make
the geometry matrix's original physics configuration executable.

**Partial-cell neutral mixing.** Redi/GM horizontal fluxes, vertical cross
quadrature, and vertical Redi diagonal quadrature use paired horizontal face
occupancies. Explicit divergences and the implicit solve use occupied tracer
volumes. A frozen-operator probe rejected horizontal-only face scaling: tracer
conservation alone missed loss of Redi symmetry and GM antisymmetry. The paired
form passes thirteen tests spanning stepped bottoms and land, constant tracers,
tracer budgets, frozen tensor structure, nonlinear geometry derivatives,
checkpoint replay, and full-cell trajectory parity. The neutral/skew setting
guards are removed. Fixed-mixing energy exchanges and records are verified
below; turbulence and unsupported diagnostic guards remain. The geometry driver's bathymetric transform now explicitly
selects column-inventory conservation.

**Channel openings.** `PreparedIntegrator.with_wet_geometry` supports an
explicit dry-column mask, conservative pooling of tracer/momentum/history
inventories, rebuilt masks and pressure coefficients, a declared new-wet
forcing hook, and whole-layer forward realizations. Nineteen combined geometry,
remapping, friction, and statistics tests pass. The new checks include
nonnegative tracers, signed histories, closed endpoints and invalid-depth
failure propagation, native derivatives, checkpoint replay, and a realized
passage matched to an independently constructed two-basin setup. Hooks are
included in the preparation signature. This establishes an explicit small-basin
contract; named global channels, original-physics support, and the independently
refined grid-error provider remain unfinished.

Adjusted partial-cell maps now retain dynamic masks and bottom indices, allocate
potential wet-cell coordinates, and preserve the initial wet-area mean sea level
in each connected basin. Connectivity includes cyclic faces. Native host callback
inputs are converted to JAX arrays before reconstruction. Nine current wet-geometry
tests pass, including host-array reconstruction, separate basin gauges, connectivity,
and independently constructed realized parity in both cyclic configurations.
A native opened-passage periodic experiment also passes implicit tangent/adjoint
contraction and independent ordinary forward differences at two scales. It uses
manufactured two-hour forcing and diagnostics-free adjustment; it does not certify
an annual stable branch or a geometry matrix case. A subsequent full diagnostic
run clears both closed/disconnected and opened branches in 31.9 seconds with
1366 MiB peak. Their spectral radii are `0.0998` and `0.2640`, and original
eigenpair residuals are below `6e-15`. It matches the independently audited
opened mean on unchanged core sources. This completes the manufactured
two-hour branch check only.


**Independent geometry projection.** The finite-window reference component
integrates distinct coarse and refined native models over the same physical
horizon. Fine tracer inventories are integrated onto the candidate vertical
levels before horizontal aggregation. U/V velocities are projected through
aligned face transports, including tangential metrics. Geometry mismatches
between wet depths or summed metrics are reported separately; the endpoint
error rejects them. Seven tests pass, including history inventories, constant
fields, signed face transports, JVP/VJP and finite differences, and a native
refined-basin endpoint error differentiated through candidate grid placement.
The guarded tests take 77.7 seconds and peak at 2188 MiB. This does not yet
supply the public grid-reference hook, independently adjusted/statistical
references, or setup-specific candidate construction. Spherical midpoint areas
need an explicit consistent nesting policy before this projection is admissible.

**Periodic invariant statistics.** The explicit `invariant_periodic` method
provides means, variances, and smooth events through the implicit periodic
response. It evaluates the full population of phases of the sampled discrete
orbit. Zero Monte Carlo error describes that finite population, with numerical
root/product tolerances and the phase convention reported separately.
It does not describe climate-model uncertainty or a chaotic estimator.
Unstable or unresolved diagnostic roots do not publish finite statistics.
Selected fitted periodic-statistics controls receive the adjusted-branch checks.

Manufactured-system checks cover adjustment, direct control and threshold
dependence, JIT, tangent/transpose contraction, and independent relaxed forward
differences. Native basin checks and their staged continuation are in
`benchmarks/results/optimization-continuation/statistics-native.json`,
`statistics-forward-resume.json`, and `statistics-forward-complete.json`.
The initial worker passed its state, stability, sensitivity, independent
statistics, changed-start, tangent/adjoint, and gradient checks before its
1200-second cap. The remaining forward samples completed separately with original
products, partial samples, source hashes, and baseline reconstruction retained.
The derivative audit uses three mean-forcing controls and a scalar mean
heat-plus-AMOC objective. AD gives `0.03984183666`; independent differences
give `0.03984173439` at `0.1` and `0.03984182745` at `0.03`. Both original
confidence checks pass. The staged moment audit in ``periodic-moments/verification.json`` now also
verifies native variance and smooth-event directional derivatives. The adjusted
root is cached with exact input, source, residual, and observation checks. Each
ordinary forward run retains all three moment arrays. At perturbation sizes
``0.1`` and ``0.03``, the variance differences are ``9.9463303e-5`` and
``9.9464664e-5`` against AD ``9.9464797e-5``. Event differences are
``0.00421891615`` and ``0.00421891218`` against AD ``0.00421891179``. All six
independent comparisons pass the original confidence and resolution gates.
The mean AD product is reused from its explicitly identified historical report;
variance/event products and the forward sweep have a common source fingerprint.
This does not verify all seven task combinations or global ocean statistics.
Do not treat the original resource-stop status as a passed matrix case.

The complete six-control `sensitivity_statistics` case subsequently passes all
eighteen original checks in
[its own record](../../benchmarks/results/optimization-continuation/statistics-sensitivity/result.json).
This includes the full mean/seasonal forcing Jacobian, held-out gradient,
independent climate ensembles, changed-start agreement, and original derivative
confidence checks. Its full-state residual is `8.84e-11`, spectral radius
`0.00653`, stability residual `8.18e-16`, and sensitivity residual `6.29e-11`.
The worker takes 1684.5 seconds and peaks at 4410 MiB. An older candidate root
was rejected for nonidentical initial coordinates; that run receives no cache
savings credit. Current root snapshots and all twenty forward statistics records
are retained for checked reuse. This is one complete basin study matrix case.

The complete `calibration_statistics` case also passes all thirty-three original
checks in [its record](../../benchmarks/results/optimization-continuation/statistics-calibration/result.json).
The fitted three controls recover the prescribed truth with loss `3.24e-16`.
The fitted branch independently clears full-state, stability, eigenpair-residual,
and sensitivity gates. The worker takes 1698.8 seconds and peaks at 5477 MiB.
It reuses the identical baseline branch certificate and four forward climates
after checking numerical sources, runtime, inputs, initial coordinates, current
state residual, and observations. Sixteen derivative-audit climates and changed
starts are evaluated independently. This adds a second complete statistical
basin study case and does not change M1 or M2 acceptance counts.

The complete six-control `estimation_statistics` case then passes all thirty-three
checks in [its record](../../benchmarks/results/optimization-continuation/statistics-estimation/result.json).
Three accepted Gauss-Newton steps recover the prescribed controls to about
`1.1e-7`, with loss `1.19e-16`. The fitted branch's state, eigenpair, and
sensitivity residuals are `2.75e-11`, `4.53e-15`, and `5.96e-11`; its spectral
radius is `0.006531`. The worker takes 1591.7 seconds with 5407 MiB peak.
It reuses twenty matching forward records and the checked baseline certificate.
All other physical-map sources match the parent; the two exceptions are an
unused vertical-grid transform and an exactly verified host error-message
change. Changed starts and the fitted branch remain independently solved.
Statistical perturbation subsequently completes with its original
ten-year windows. Its aligned six-phase baseline subset is checked against the
saved twelve-phase orbit. Repeated forward requests retain complete controls,
thresholds, seeds, and budgets; JVP reuse additionally requires the same engine,
inputs, root state, and direction. This experimental memoization does not alter
production response execution or claim fresh independent samples.


**Refined periodic statistical targets.** Closure training now passes frozen event
thresholds and declared sampling budgets to the independent refined provider.
The provider converts time budgets to refined timesteps, checks the stable
periodic branch, compares all three moments against four ordinary forward
climates, and checks a changed start. A native manufactured basin test passes
and rejects an intentionally inadequate burn-in. All four affected closure tests
pass, including timestep conversion and threshold-sensitive caching. The native
test takes 32.5 seconds with 1371 MiB peak; the closure regression suite takes
172.9 seconds with 4020 MiB peak. The subsequent full
[`closure_statistics` record](../../benchmarks/results/optimization-continuation/statistics-closure/result.json)
completes all forty-one checks. Forty pass, including fitted-branch diagnostics,
all original statistical derivative confidence checks, and twenty ordinary
forward climates. Circulation transfer remains the sole scientific failure:
normalized error changes from `0.748529` to `0.748378`. The worker takes 1873.3
seconds with 5542 MiB peak. Its frozen independently refined twelve-phase target
retains the historical source and stable-branch certificate, exact dataset and
refined-settings checks, and the same sampling population. This is a completed
basin study failure; no fresh fine integration is claimed.

**Inverse and observation experiment cost.** Once an unregularized nonnegative
loss reaches its declared tolerance, a single transpose checks gradient validity
before accepting that loss bound. It avoids rebuilding a full Jacobian and
still rejects nonfinite derivatives. All twenty-eight inverse tests pass in
101.7 seconds with 3546 MiB peak. Observation design now persists its covariance,
all planned nonlinear-ensemble controls, and an unrestricted all-candidate
information bound before expensive forward samples. The original nonlinear
ensemble and scientific checks remain required.

The [verification record](../../benchmarks/results/optimization-continuation/verification.json)
accounts for 59 feature/adapter tests and eleven affected existing integration
and bathymetry tests. All seventy passed on the numerical sources recorded there. Subsequent
volume-remapping changes have their own source-keyed verification records.
Formatting, Flake8, and whitespace checks also pass.

The isolated one-step and seven-step native checkpoint regressions also pass on
their recorded current numerical sources. The one-step run needs 4588 MiB,
above its earlier 4000-MiB cap; its successful retry takes 115.7 seconds under a
6500-MiB cap. The seven-step regression and eleven audit-inventory tests pass in
49.2 seconds with 2868 MiB peak. Incremental reports retain individual completed
tests through resource stops.

## Experiments and outcomes

* A frozen-physics midpoint diagnostic reproduces the corrected W-grid pilot's
  saved primal and tangent endpoints. The day-three-to-four local TKE secant
  defect is below `3e-5` relative, while propagating its incoming error explains
  nearly all of the large output discrepancy. Moving the diagnostic back one
  step finds one day-two surface TKE positivity crossing at `1e-5`: the signed
  values are `1.35e-23` and `-1.20e-23`, and the accumulated control tangent
  there is zero. Direct one-step perturbations along the accumulated tangent
  have no input TKE sign crossings and agree within `2e-5` at `1e-4`, `1e-5`,
  and `3e-6`. This is consistent with amplification of tiny numerical state
  differences, not proof of a unique ten-year cause. Recentring the actual
  signed pairs does not resolve the accumulated error. The two pilots cost
  74.9 guarded seconds with peaks below 3620 MiB. An
  [independent offline audit](../../benchmarks/results/optimization-continuation/wgrid-midpoint-verification.json)
  checks frozen sources, input hashes, the branch crossing, and endpoint field
  differences. No matrix case clears. Existing failed full-horizon cleanup
  and donor-form experiments remain reasons against repeating either alone.
* Annual observation updates at `1e-6` and `1e-7` pass the original prediction
  tolerance; `1e-3`, `1e-4`, and `1e-5` fail. The original `1e-3` scientific
  failure remains. These measurements support a local finite-update scope.
* Fresh seven-day native CPU trajectories expose the TKE field discrepancy
  from day three. A restarted day-two incoming-secant experiment finds a
  relative TKE defect of 1.79 at `1e-4`, versus `3.29e-6` at `1e-5`.
  Scalar heat and AMOC products still pass in that timestep. This separates
  a local field/perturbation-scale effect from later scalar accumulation. A
  source-and-snapshot-keyed branch audit takes 0.72 seconds and finds exactly
  two day-two TKE positivity crossings for the ``1e-4`` pair; none occur for
  ``1e-5`` through ``1e-7`` in the first three saved days. The estimated local
  crossing radii are ``3.30e-5`` and ``9.26e-5``. These precede the
  ``sqrt(max(0, tke))`` operation in day-three diffusivities. This is a concrete
  candidate mechanism, not a unique explanation of the ten-year mismatch.
  A 54.4-second intervention removes only those two signed perturbations and
  reduces the local TKE defect from 1.79 to ``3.27e-5``; heat and AMOC still
  pass in both runs. This confirms a related mechanism to the earlier surface
  damping investigations and does not warrant repeating their failed long
  ablations. A 491-second CPU replay retains full day-960/1020/1080 carries
  and measurements every twelve days in the final interval. At day 1080,
  both heat and AMOC have at least two finite differences within tolerance.
  Historical GPU AMOC has only one. CPU and historical GPU AD products differ
  by ``4.68e-7`` and ``1.80e-7`` relatively for heat and AMOC, while the AMOC
  differences at ``1e-6`` differ by ``0.01083``. Source and device changes are
  both identified; this is not an isolated hardware comparison. The historical
  sampled failure is not a reproducible causal bracket across those runs.
  Continuing the saved CPU day-1080 carries takes 37.1 seconds and finds a
  six-day sampled AMOC failure at day 1086, with one of three differences passing
  while all three heat differences pass. A separate daily incoming-secant
  decomposition takes 36.1 seconds. Local one-step AMOC defects stay below
  `1.09e-7`, while final accumulated errors reach `1.33e-3`; transporting the
  incoming mismatch explains nearly all of that error. The six days expose an
  upstream mismatch rather than locating its introduction. Complete failure
  carries, parameters, and accumulated tangents are retained. The initial
  restart lookup failure is preserved separately; neither continuation repeats
  the first 1080 days or establishes ten-year acceptance.
  A daily early-field audit then reaches its diagnostic trigger at day four
  in 36.5 seconds with 3165 MiB peak. The `1e-5` TKE field relative error is
  `0.794`, while tracer errors remain small. Before/after carries and tangents
  are saved. A separate 25.7-second native linear attribution finds that surface
  TKE error alone produces output norm `0.001167857465`, versus
  `0.001167857487` for the complete incoming error. Its current-field gain is
  about `2.78e5`; the split products satisfy their linearity check. This
  independently confirms strong early surface-energy amplification without
  changing the primal trajectory. It does not validate a full-horizon remedy.
  A native damping-ratio arithmetic probe finds only `1.30e-15` maximum tangent
  difference on its own-buoyancy branch. That algebraic cancellation hypothesis
  does not justify another trajectory run. Its initial read-only-array reporting
  failure is retained; the corrected probe takes 18.1 seconds.
  A later saved-grid scope check takes 0.075 seconds and finds no single-wet-layer
  columns anywhere on this global grid. The new coastal energy projection factor
  is identically one there, and the TKE-amplification maximum has bottom index
  three of fifteen. This correction alone does not justify another long M1 run;
  the check makes no claim about other code changes.
* A refined polynomial inverse pilot takes 72.6 seconds. The arbitrary-RHS
  solve reaches original residual `1.29e-6` but its internal iteration limit;
  a smooth RHS converges with residual `9.46e-7`. The recorded pilot fails its
  full stopping requirement. A subsequent recycled polynomial LGMRES test clears
  original stopping and residual gates on three independent right-hand sides in
  110.7 seconds. Saved subspaces then support ordinary and harmonic Ritz
  extraction without repeated inverse solves. Neither extraction clears the
  original stability residual. Four bounded inverse refinements also converge
  internally but leave approximate eigenvectors unresolved. The saved basis
  images and augmentation vectors support cheaper future method pilots. No gate
  is waived. Combining saved subspaces and refining Rayleigh vectors then takes
  0.69 seconds with zero new ocean operator calls or inverse solves. Its best
  original-product residual is about `1.98e-4`, still unresolved. This rules out
  accepting the saved subspace solely by changing its small extraction problem.
  A sixteen-step orthogonal inverse Arnoldi experiment then takes 343.7 seconds
  with 1803 MiB peak. All sixteen original inverse-equation checks pass, but the
  independently evaluated original-map eigenpair residuals still miss the gate.
  Extracting directly from its saved inverse images takes another 0.64 seconds
  with no new operator calls. The best residual proxy is `1.03e-4`, with a
  conservative inverse-equation error bound below `9e-11`, still above `1e-5`.
  This proxy is not independent original-map verification or dominant-spectrum
  coverage. Neither accepting these vectors nor extending this run unchanged
  is justified.
  A targeted complex shift then passes its polynomial-identity parity check
  but fails the first shifted solve after its declared twelve outer iterations.
  The original-equation residual is `0.240`; no refined eigenpair is accepted.
  That bounded experiment takes 124.0 seconds with 2399 MiB peak. A subsequent
  0.33-second projection checks whether the saved inverse-image space alone can
  correct this shifted equation. Its best relative residual remains `0.992`
  in Euclidean norm, so reusing that space alone is insufficient. This check
  makes no new ocean operator calls or inverse solves. Further shifted solves
  need a materially different correction space or preconditioner.
  A subsequent projected Jacobi-Davidson pilot removes the approximate
  eigenvector from the correction space and verifies its projected polynomial
  identity within `7.6e-13`. Four bounded outer iterations still leave original
  projected-equation residual `0.773`, with stopping code four. This costs
  64.1 seconds and 2334 MiB peak on identical frozen physical sources. No
  corrected eigenpair is accepted; projection alone is not an adequate remedy.
* A fixed global-grid pressure pilot takes 15.1 seconds. Sparse LU factorization
  takes 5.4 milliseconds and solves take 0.2–0.4 milliseconds; original-equation
  residuals are near machine precision for both direct and iterative solvers.
  A paired native seven-day intervention then takes 149.4 seconds with 5070 MiB
  peak. Scalar values and tangents remain close, and the tested differences
  remain within tolerance, but the pressure change does not remove the early
  finite-difference discrepancy. Isolated solve timings do not establish a
  whole-trajectory speedup or a ten-year fix. Production pressure code is
  unchanged.
* A saved-state late TKE audit takes 1.08 seconds and no ocean operator calls.
  None of the four tested perturbations straddle a positivity branch at days
  1200 or 2400. Day 3600 has sparse, nonmonotonic crossings. These samples do not
  support positivity as a complete explanation of accumulated scalar error;
  they cannot rule out crossings between checkpoints.
* A 256-step powered-map stability investigation reaches its 600-second cap
  after 512 calls without accepted eigenpairs. Its operator is checked against
  explicit public-step composition. Refined equilibrium stability remains
  unresolved; do not repeat this run unchanged.
* A global forward pilot starts from the saved native ten-year endpoint and
  integrates two starts for ten more model years. It takes 389.7 seconds and
  peaks at 1875 MiB. The final annual-mean differences are 0.11074 Sv in AMOC
  and `1.21226e21` J in regional heat. Phase-matched last-year heat drifts are
  `-0.59277e21` and `-0.83839e21` J. Adjustment and independent-start agreement
  are still unresolved for invariant sampling. No ocean shadowing method is
  selected from these transient data.

**Statistical observation exclusion.** The full run passes the adjusted,
independent-climate, derivative-confidence, and finite-update gates but misses
its twenty-percent uncertainty-reduction target. A 111-second all-candidate
information experiment retains the full moment Jacobian and gives a maximum
reduction of 17.53%, even without the twelve-observation budget. A separate
immutable verification binds its model sources and gradient to the final stopped
case and independently recomputes the covariance bound. The worker was stopped
at 2261.8 seconds, after twenty checks, sixteen derivative forward runs, and
nine of sixty-four nonlinear-ensemble samples, with four baseline climates
reused. Its original error/stopped record and failed target remain intact.
The audit classifies the investigated exclusion separately from a completed
case. Fifty-five ensemble samples were not run.

**Discrete channel resolution.** In the adjusted basin's original four uniform
500-m levels, the grid transform bounds every top-layer width below by
`500 * exp(-0.3) = 370.41` m. The largest admissible channel opening is
`100 * exp(0.5) = 164.87` m. This lies below even half that lower width bound,
so every nearest-interface realization closes the passage. This source-keyed
algebraic check takes less than a millisecond and excludes an actually open
realization for those study coordinates. The global grid and the separately
verified 100-m-layer native fixture have different bounds. No inference about a
transport diagnostic's sensitivity follows from this geometric statement alone.

**Fitted-law screening.** Adjusted closure tasks now check the fitted branch
before refined transfer or invariant derivative experiments. A saved-data check
also shows why coefficient positivity alone is insufficient. For the historical
weights `(25.78, -94.53)`, the scalar buoyancy-flux reduction has negative flux
slope in part of its domain. A 0.11-second nonlinear-EOS column calculation
uses the preserved training and withheld states without any timesteps. It finds
small positive instantaneous column eigenvalues, at most `1.08e-10` per second;
the imposed ten-day restoring overwhelms them in that column diagnostic.
This neither certifies nor disproves full ocean stability. It cautions against
inferring transferability or refinement stability from positive diffusivity.
The full fitted-branch checks remain necessary.

**Execution pilots.** A four-member native CPU batch is roughly ten times slower
than separate runs and fails the strict complete-endpoint comparison in
`K_diss_bot` despite matching all moment arrays. Its TDMA batching experiment
and tests are preserved in source snapshots; the experimental production edits
were removed. Scalar compiled sampling passes the full twenty-year burn-in and
thirty-two-window state/moment comparison and measures a 13.6% repeated saving
in one timing pair. Compiling just the observer saves 14–16% in three short
pairs and passes the full-budget state/moment comparison, but its first full
budget timing does not establish a repeatable saving. Neither change is enabled.
The current improvement remains checked evidence reuse and early exclusions.

## Energy budgets and recoverable statistical execution

The energy projection now preserves nominal T-cell work in single-layer wet
columns, including nonuniform vertical metrics. Temperature/salinity source
work uses occupied volume, and enthalpy advection uses the conservative tracer
operator for partial cells. The
[energy verification](../../benchmarks/results/optimization-continuation/energy-projection-final.json)
passes nineteen tests covering column budgets, source work, native checkpoint
pullbacks, tracer and enthalpy advection, and Redi/GM work. An
[archived-source comparison](../../benchmarks/results/optimization-continuation/energy-legacy-parity-verified.json)
retains full-cell tracer/tendency parity across both advection schemes with
TKE enabled and disabled; enthalpy tendency differences are below `3.4e-21`.
This is a Python-source comparison, not a PyOM library run.
The source-only native timestep and checkpoint-pullback test also passes with
partial cells in a separate
[two-case verification](../../benchmarks/results/optimization-continuation/energy-native-partial-verification.json),
covering occupied-volume enthalpy work and single-layer columns. This isolated
trajectory enables the energy flag after setup for testing; it does not remove
the need for the public-API verification below.

Drag work now accounts for occupied velocity-cell volume. Harmonic no-slip
wall work is assigned to the wet velocity cell before projection. The preserved
pre-fix tests expose both errors. The
[friction verification](../../benchmarks/results/optimization-continuation/friction-source-energy-verification.json)
passes twenty-five tests covering drag, explicit/implicit vertical friction,
harmonic free-slip/no-slip friction, signed momentum sources, and selected
geometry/velocity JVPs and VJPs. The momentum-source tests first expose about
21% excess work in the partial-cell fixture for both injection and removal.
These isolated budgets do not establish compatible turbulence. The shallow-column
and wall corrections also affect full-cell physics. Earlier matrix reports retain
their recorded sources and do not establish acceptance of these changes.

The energy diagnostic now integrates kinetic energy and momentum work on native
U/V volumes and enthalpy on occupied T volumes. Its earlier centered kinetic
formula disagrees with native work even on full cells. The stepped-basin fixture
overstates kinetic energy by 26.4% on full cells and 52.5% on partial cells.
Those failures are preserved; the
[expanded suite](../../benchmarks/results/optimization-continuation/energy-diagnostic-volumes-verification.json)
passes twenty-seven tests after the volume corrections.
The existing energy and diagnostic regressions also pass all seven tests in
[a separate run](../../benchmarks/results/optimization-continuation/energy-diagnostic-regression.json).

Fixed-mixing partial cells now support energy exchanges and active energy
records through the public setup and prepared-integration APIs. The
[support suite](../../benchmarks/results/optimization-continuation/partial-energy-support-verification.json)
passes sixteen tests. These include locally divergence-free stepped-basin
momentum-advection and hydrostatic/enthalpy work identities; native linear and
nonlinear EOS runs with Redi/GM, mixing, friction, and energy records; source
power versus occupied-volume enthalpy change; geometry/source JVPs, finite
differences, and record-objective checkpoint replay. Full-cell parity and the
remaining unsupported-physics guards also pass. TKE, EKE, IDEMIX, TEM,
biharmonic operators, streamfunction, and overturning records remain guarded.

The first combined native mixing-work comparison uses a tolerance below the
precision available in tendencies recovered from large tracer values. The
preserved [roundoff measurement](../../benchmarks/results/optimization-continuation/partial-energy-roundoff.json)
finds discrepancies at most `1.1e-5`, below the weighted one-epsilon input scale
of about `2.2e-4`. The combined-rate test now includes that subtraction scale
and requires a work signal resolved to `1e-5` relatively. This scale is not a
certified solver-error bound. Strict separate flux/work identities remain;
no matrix derivative or scientific target is changed.

Optimizer callbacks now save completed stages and accepted iterates without
additional objective or constraint evaluations. The
[progress and response regression run](../../benchmarks/results/optimization-continuation/optimization-progress-verification.json)
passes forty-one tests. The
[continuation verification tests](../../benchmarks/results/optimization-continuation/statistical-continuation-final.json)
pass thirty tests, including rejection of changed sources, targets, runtime,
budgets, missing gates, and unsupported scope.

The original statistical perturbation run reaches its 7200-second guard with
thirty-two passing checks and its heat optimization finished. It remains
preserved as an [incomplete parent](../../benchmarks/results/optimization-continuation/statistics-perturbation/result.json).
The continuation uses verified copies of the parent's physical sources and
native extensions. It preserves thresholds, sampling budgets, scientific
program, and derivative/selected-branch gates while reusing checked saved roots,
the completed heat stage, and matching forward evaluations. Reused samples are
not independent new evidence.

A bounded [forward-gradient pilot](../../benchmarks/results/optimization-continuation/statistical-forward-gradient/result.json)
then assembles the four event-objective derivatives in 85.8 seconds, including
first-product compilation. It matches the independent parent VJP within the
declared `1e-7` relative/`1e-12` absolute tolerance on a verified saved orbit with
identical physical sources and thresholds. Eight targeted solver/response tests
pass in 6.6 guarded seconds. A broader verification attempt exceeds its 4500-MiB
memory cap after thirty tests; it does not count as a passing run. This pilot
does not measure a paired whole-case speedup.

The first continuation is intentionally stopped after four accepted event
iterations. Its guard records the signal exit as an error; the separate
[handoff record](../../benchmarks/results/optimization-continuation/statistics-gradient-handoff.json)
binds the reason and accepted checkpoint. A second continuation retains those
iterations, the eight-iteration total budget, original reverse/forward audits,
and all final checks while using sequential coordinate JVPs for subsequent
optimization gradients. Its audit accepts this lineage only after checking the
checkpoint, handoff, derivative pilot, optimizer-source verification, reused
checks, and unchanged event-history prefix. The
[checkpoint suite](../../benchmarks/results/optimization-continuation/statistical-checkpoint-scope-verification.json)
passes thirty-eight tests, including changed-checkpoint and derivative-proof
rejections.

The [final continuation](../../benchmarks/results/optimization-continuation/statistics-perturbation-forward-resume/result.json)
completes all sixty-seven original checks in 3466.9 seconds with 5697 MiB peak.
Its lineage verifies and sixty-five checks pass. Heat/event improvement,
independent derivatives, and both selected branches' state, stability, and
sensitivity gates pass. Three feasibility searches converge in six, seven,
and eight iterations near 5.53% overturning reduction. The required 10% target
and complementarity check fail; the selected state has mean overturning
`0.7961005 Sv`, against target `0.7584290 Sv`. This is a completed scientific
failure, not a global infeasibility certificate. No further fit is needed for
this recorded case.

Provenance collection now reads physical Python sources and native-extension
hashes from the imported Veros package. The frozen-source continuations had
already supplied those bytes explicitly; ordinary collection previously used
the checkout regardless of the imported package. Thirty-five
[provenance and lineage tests](../../benchmarks/results/optimization-continuation/provenance-verification-corrected.json)
pass. An initial variable-shadowing error is preserved in a separate report.

The remaining reverse-mode audit cost motivates a
[compiled-block pilot](../../benchmarks/results/optimization-continuation/statistical-block-reverse/result.json).
Its 24-step pullback matches the existing driver, but compiling distinct annual
block lengths exceeds the unchanged 5000-MiB cap at 192.6 seconds. This is a
resource stop, not an annual verification pass.

A subsequent
[hierarchical checkpoint pilot](../../benchmarks/results/optimization-continuation/statistical-hierarchical-reverse/result.json)
uses outer spacing twenty-four and shared eight-step reverse blocks. With a
reproducible random full-carry seed, both initial-carry and parameter cotangents
match the existing binomial driver over twenty-four and 1440 steps. The maximum
scaled error is `6.48e-16`. The annual existing pullback takes 33.18 seconds;
the blocked pullback takes 5.55 seconds and its repeat 5.63 seconds. At most
sixty-three explicit stored carries fit the sixty-four-slot budget; compiled
block activations are additional in this pilot. The process-tree
peak is 4112 MiB. The complete pilot takes 111.0 guarded seconds.
These timings cover one native annual pullback, including recomputation, rather
than a complete implicit gradient or case.

The production CPU driver now uses outer spacing thirty-two and shared
eight-step reverse blocks when the segment and RAM budget permit it. Its
accounting additionally reserves eight carry-sized slots for the reverse tape;
the annual basin uses at most fifty-seven slots within its sixty-four-slot
budget. Other segments retain binomial replay. Zero-length segments use the
identity pullback without tracing an unused timestep. Other AD activations,
cotangents, and executables remain additional to checkpoint storage.

A [native regression](../../benchmarks/results/optimization-continuation/cycle-reverse-native-verification.json)
passes full-state tangent/transpose, finite-difference, and binomial-pullback
comparisons. The
[annual implicit-gradient audit](../../benchmarks/results/optimization-continuation/cycle-reverse-implicit-case-budget/result.json)
then reproduces the independent parent heat and event VJPs exactly and matches
current directional JVPs, on unchanged frozen physical kernels. It takes
235.1 guarded seconds with 4672 MiB peak under the original 6500-MiB case cap.
The first whole-gradient attempt's 5000-MiB stop is retained. This does not
establish a paired whole-case speedup or current-source matrix acceptance.
Constrained optimization also retains every evaluated control/value/gradient
pair without additional numerical evaluations for later checked replay.
The [final cycle/progress/lineage regressions](../../benchmarks/results/optimization-continuation/cycle-reverse-progress-final.json)
pass sixty-two tests, including zero horizons, slot/tape bounds, CPU dispatch,
failure propagation, observer evaluation counts, and original-target lineage.
The [phase-zero audit](../../benchmarks/results/optimization-continuation/cycle-reverse-phase-zero/result.json)
also verifies the final identity path and annual event gradient while a rejection
guard prevents binomial replay. It takes 126.4 guarded seconds with 4110 MiB peak
and reproduces the parent VJP and current JVP on frozen physical sources.

## Retained long-window experiments and cost accounting

The triage audit now indexes ten preserved long-window M1 experiments, retaining
execution status, report hashes, configurations, arithmetic variants, and
endpoint finite differences. It recomputes the original tolerance checks rather
than treating an execution status as derivative acceptance. Empty endpoint
summaries remain explicitly unassessed. The
[history and cost regressions](../../benchmarks/results/optimization-continuation/experiment-history-cost-verification.json)
pass thirty-seven tests, including preservation of numerical failures and
resource stops, copied-budget deduplication, and thin guard reports with logs.

A [donor-form candidate](../../benchmarks/results/optimization-continuation/advection-donor-frontier/products.json)
reduces the day-four TKE field discrepancy from `0.794` to `7.18e-6` at the same
`1e-5` perturbation. Its 120-day diagnostic retains at least two agreeing small
finite differences for heat and AMOC at each checked day from day twelve onward.
Thirty-nine candidate flux/product/energy tests pass, while an optional PyOM
comparison returns no test result before its 150-second guard stops it.
The candidate only changes advection arithmetic on frozen parent sources.

These short-window results do not supersede the
[existing ten-year donor-form failure](../../benchmarks/results/optimization-m1/derivative-path/long-ablation-donor-superbee-3600-gpu.json).
That experiment already has zero agreeing endpoint heat/AMOC differences.
The [candidate decision](../../benchmarks/results/optimization-continuation/advection-donor-decision.json)
retains the distinct device, preparation, and masked-face arithmetic scopes;
it does not claim that the historical failure excludes every variant.
Production advection is restored to its original source. No additional long
run is justified by the early improvement alone. The repeated exploration and
verification cost 359.1 guarded seconds and do not advance M1 completion.

The [new cost audit](../../benchmarks/results/optimization-triage/assessment-continuation-experiment-history-and-cost.json)
totals 54.27 guarded worker-hours. Earlier accounting omitted thin guard reports
when their provenance was stored separately, including failures and resource
stops. Matching logs now identify those workers, and identical copied guard
budgets count once. This is still a retained elapsed-worker ledger, not CPU/GPU
utilization, money, or a complete history of every execution.

## Refined stability structure and bounded preconditioners

The [verified method index](../../benchmarks/results/optimization-continuation/fine-stability-methods-verified-index.json)
retains eleven reports with producer/helper hashes, identical saved state/input
arrays, and fresh root residuals below `1e-11`. The original residual remains
`9.89e-13`. Directly reconstructing the fine adapter from matching metadata and
its saved dynamic inputs avoids repeating the reference-training trajectories.
Rechecking the root and complex candidate image takes fifteen guarded seconds.
Horizontal velocity accounts for 97.6% of the candidate's squared scaled norm.

The new approximate models retain timestep histories and progressively add
Coriolis/drag, native staggered pressure, and reconstructed vertical velocity.
Their complex inverse algebra checks pass. A constrained inverse of the
projected approximate equation reaches relative residual `1.02e-13`, compared
with `0.815` for simply sandwiching its inverse between orthogonal projections.
These model checks do not establish native convergence. Native field diagnostics
show that pressure improves the velocity approximation while omitted tracer
couplings still dominate the full error.

| Bounded correction | Measured equation residual |
| --- | --- |
| Local history/Coriolis/drag | 1.354 |
| With sparse pressure coupling | 2.175 |
| With native vertical continuity | 363.6 |
| With constrained projected inverse | 332.4 |
| Right preconditioning | 0.999686 |
| Right block-triangular inverse with native velocity-to-tracer coupling | 0.998670 |
| Retained-coordinate block-triangular correction | 0.997581 |

Every solve retains the four-outer-iteration cap and fails its stopping and
original-equation gates. The last residual belongs to the retained-coordinate
equation; no lifted corrected candidate is accepted. Right preconditioning
minimizes the original Euclidean residual rather than its transformed counterpart,
but the recorded iteration histories still stagnate. Extending these trials
unchanged is not justified.

The retained-coordinate representation uses 20,544 variables. Current vertical
velocity follows native continuity, while current T/S/u/v, previous AB
tendencies, and two pressure slots remain explicit. Two independent inactive
history probes have zero retained feedback and vanish after three native
products. Native images satisfy the kinematic relation within `3.4e-17` on the
saved complex mode. Lifting that mode with reconstructed histories improves
its full-state residual from `1.03e-4` to `5.88e-5`, still above `1e-5`.
Largest-modulus Arnoldi requests four eigenpairs with 80 vectors, tolerance
`1e-10`, and twenty iterations. It returns no converged pairs after 1599 native
retained-coordinate products. The subsequent reduced correction also fails.
The structural checks do not certify dominant-spectrum coverage or branch
stability; the original full-state acceptance gates remain.

These probes consume 194.8 guarded worker-seconds, including two short setup
errors, and peak below 1329 MiB. The seven correction solves take roughly two to
four seconds each; most worker time is setup and compilation. All source and
failed-result evidence is retained. The verified index corrects an inherited
report counter: each correction performs one shifted-solve attempt, although
the restoration template's raw `new_inverse_solves` field remains zero.
No new reference-training trajectories or adjusted root solves are performed.
The [cost audit](../../benchmarks/results/optimization-triage/assessment-continuation-reduced-stability.json)
now records 54.32 guarded worker-hours. M1/M2 case counts remain unchanged.

## Geometry reference and observable preflight

A [native preflight](../../benchmarks/results/optimization-continuation/geometry-preflight-corrected/products.json)
identifies two prerequisites before a refined geometry solve. On the saved
uniform four-degree grid, aligned half-width cells have summed native tracer
areas smaller by `1 - cos(1 degree) = 0.00015230484`. The current projection
preserves native inventory to `1.75e-15`, but changes a constant tracer by that
relative amount and correctly rejects the geometry. Preserving both native
inventory and constants is impossible when the total native volumes differ.
A spherical reference needs an explicit common-measure policy; suppressing the
geometry check or silently normalizing the fields would conceal the discrepancy.
The metric calculation uses saved coordinates and no ocean timestep calls.

The basin geometry objective integrates signed zonal transport across its whole
north-south section. Four native partial-cell steps confirm that this quantity
equals minus the rate of free-surface storage west of the section, plus the
integrated continuity defect. The defect is below `5.7e-10 m3/s`; the absolute
local-defect bound is below `6.1e-9 m3/s`. Consequently, an exact equilibrium or
complete periodic mean with matching storage endpoints has zero physical net
section flow. A strict improvement can reflect storage transients or solver
defects rather than sustained exchange. This constraint does not exclude a
transient objective, gross exchange, a throughflow section, or the global
observable. Changing the basin configuration or objective would define a
separate study, not make the original objective pass.

The successful preflight takes 9.8 guarded seconds with 907 MiB peak and four
ocean timestep calls. An earlier 11.8-second reporting failure is preserved.
Neither result supplies the missing setup/reference implementation or changes
the five geometry case classifications.

## Remaining work

The current 35-case results contain eighteen all-checks-passing cases,
twelve completed scientific failures, one incomplete ten-year perturbation case,
and four geometry cases awaiting full validation. Statistical observation design
completes its original nonlinear ensemble and retains its excluded information
target as an ordinary scientific failure. Component and basin tests do not
establish default global support.

1. Extend the verified native periodic-statistics moments to task combinations,
   preserving parent reports and scientific checks. Reuse validated adjusted
   states and retain every forward statistic to avoid repeated solves.
2. Reuse unchanged expensive case evidence with its source and configuration
   limits stated. The affected existing integration/bathymetry regressions
   pass; broaden verification when subsequent changes justify it.
3. Continue the geometry reference and compatible-physics slices. Validate the
   research setup channel products and implement the independent refined-grid
   objective with an explicit common physical measure. Core channel relaxation, connectivity,
   gauges, and discrete realization now have native tests.
4. Continue finite-response reliability and refined stability research using
   new mechanisms or methods. Existing failed ablations and unresolved
   operator experiments remain evidence, not an infeasibility proof.
5. Establish global adjustment and statistical estimator validity before
   expensive chaotic-response or posterior ensembles. The new periodic
   provider supplies a limited stable baseline.

The active objective has not been marked complete or hard blocked. In
particular, missing geometry implementation is unfinished work.


## Production density and discrete realization verification

Centered evaluation of the GSW density anomaly retains the original rational
polynomial while reducing density-scale cancellation. Seven primitive tests
cover float32/float64 basin and broad physical values against an 80-digit oracle,
plus all three analytic EOS derivatives. Four additional gradient-harness tests
pass, including deliberate incorrect-AD rejection and smaller-scale Taylor
sampling after a central-difference plateau. The original tolerances are retained.
The [production equilibrium check](../../benchmarks/results/optimization-continuation/aligned-fine-equilibrium-density-root.json)
clears `1e-12` on three native evaluations at `5.1263e-13`. Fresh sparse assembly
and eight full-state modes pass, with arbitrary-RHS inverse error `2.14e-10`.
These component results do not complete corrected equilibrium closure.

The complete local geometry inverse converged in four iterations, but its
subsequent grid-error audit failed the original Taylor scales. Fresh smaller
forwards at the saved fitted point pass the existing order/floor criteria,
without a new AD product or inverse fit. The
[probe](../../benchmarks/results/optimization-continuation/global-geometry-fitted-taylor.json)
retains the original samples and source equivalence. Gradient checks now extend
the existing smaller-scale sweep when either the finite-difference plateau or
Taylor criterion remains unresolved.

A separate nonuniform whole-cell regression reproduces a discrete realization
failure before any timestep. Reverse cumulative widths select two layers while
rounded native interface comparisons recount three and fail the minimum-fraction
gate. Realization now retains the selected integer layer count and uses the
native full-column depth. Six [native cases](../../benchmarks/results/optimization-continuation/nonuniform-realization-corrected.json)
pass, covering all-depth endpoints, preservation of existing partial columns,
forward advancement and independent full-cell setup comparisons. Failed local
research carries are checked before observation. The original failed case is
preserved; its realized-transport values do not establish a completed trajectory.

Mapped observation objectives now retain the explicit checkpoint derivative
provider for bounded depth design. Four nonlinear-map tests compare scalar
JVP/VJP and vector Jacobians with direct AD across local/trajectory and held-out
windows, including fixed controls and checkpoint budgets. No complete geometry
case is accepted by these component checks.


The [four-day density probe](../../benchmarks/results/optimization-continuation/density-anomaly-global-pilot/products.json)
changes only density arithmetic on the frozen M1 parent model. Day-four TKE
relative derivative errors are `0.00538`, `12.84` and `7.94` at the three retained
scales. Scalar heat and AMOC checks pass on this short segment, as they did not
uniquely identify the earlier field defect. This 109.5-second guarded experiment
does not remove the early full-state problem or justify a ten-year rerun. It
also does not prove that the long-horizon scalar response is impossible.


The [fresh discrete-transport probe](../../benchmarks/results/optimization-continuation/geometry-realized-transport-current.json)
passes the original 10% comparison at the saved local inverse controls. All four
realized carries advance one native step with zero failure code. Their ACC and
AMOC transports differ from the relaxed values by at most `0.00116` in the
recorded observation units. This replaces an invalid-carry interpretation with
a valid forward component result; it does not complete the grid and depth
optimization stages. The probe costs 99.6 guarded seconds at 2437 MiB peak.


The [training-array comparison](../../benchmarks/results/optimization-continuation/closure-training-identity.json)
finds that every retained corrected seasonal dataset array is identical to its
trajectory counterpart. Those two completed tendency fits need not be repeated
to investigate training behavior. Their response-specific circulation targets
remain distinct. The statistical dataset still differs in physical coordinates,
forcing targets and training arrays, so this comparison does not validate reuse
of its old shifted-domain fit or complete its corrected reference. The audit
uses no ocean calls or fits.


The [corrected equilibrium spectrum](../../benchmarks/results/optimization-continuation/aligned-fine-density-spectrum-certificate.json)
now covers all 20,224 represented eigenvalues, with radius
`0.9982547135818121` and no values on or outside the unit circle. Its largest
values match fresh full-state modes, and native omitted-history checks pass.
The dense worker takes 1431.3 guarded seconds at 3294 MiB peak. The original
closure case independently reaches its requested fine state at `9.87e-13`,
with native operator holdouts below `9.16e-15`, stability residual `1.05e-12`
and sensitivity residual `1.03e-6`. Final complete-program checks are required
before accepting the case; its circulation-transfer target already fails.

A first 30-day geometry primal probe stops at its 5000 MiB process limit,
peaking at 5134 MiB. The
[synchronized retry](../../benchmarks/results/optimization-continuation/global-geometry-trajectory-primal-bounded.json)
completes the same 30 coarse and 60 fine native timesteps at 3869 MiB peak.
All eight physical initialization, projection and finite-endpoint gates pass,
with zero native failure codes and error `0.53537948`. Waiting for each carried
state before enqueueing another step bounds queued forward states. The public
reference provider now uses this execution policy. Its native endpoint parity,
JVP, checkpoint VJP, finite differences, control Jacobian, JIT and replay tests
pass in [verification](../../benchmarks/results/optimization-continuation/geometry-synchronous-reference-verification.json).
These are primal and API component results, not a completed trajectory fit.


The [corrected equilibrium case attempt](../../benchmarks/results/optimization-continuation/closure-equilibrium-aligned-density/result.json)
terminates after 28 checks at the final circulation-objective Taylor gate.
Its finite-difference plateau passes, but remainders across all nine scales
range from `2.24e-10` to `1.47e-9` without a second-order interval. The original
`1e-9` floor criterion also fails. Circulation transfer fails independently,
with loss `0.90039639` to `0.90034359`. The guarded attempt takes 1475.5 seconds
and peaks at 6483 MiB. The failed acceptance-verifier invocation is retained;
there is no complete corrected equilibrium case acceptance.

Closure reports now retain their fine circulation target, baseline, learned
observations, scale and training history before the derivative audit, so a
later failure need not discard the context needed for a focused probe. No
scientific target or derivative tolerance changes. The
[public 30-day geometry reference](../../benchmarks/results/optimization-continuation/global-geometry-trajectory-public-primal.json)
passes its four original finite-error, inventory, physical-projection and
operator-change gates in 91.2 guarded seconds at 4775 MiB peak. Derivatives and
complete trajectory optimization remain separate work.


## Corrected equilibrium staged completion

The [completion](../../benchmarks/results/optimization-continuation/closure-equilibrium-aligned-resume/result.json)
retains the terminal case's first 27 checks and original derivative evidence.
The [focused probe](../../benchmarks/results/optimization-continuation/equilibrium-rollout-taylor-probe.json)
rechecks the fine component root and matches the canonical fitted objective
within `1.51e-14`. Fresh `0.1` and `0.03` perturbations pass finite differences
at the original tolerance and give Taylor order `2.00489`. The unresolved
small-scale samples remain in the record; no tolerance is loosened. Completing
the original control-budget checks yields all 36 original checks, with
circulation transfer as the only failure. Probe and completion total 56.2
guarded seconds, with no new fit or spectrum.

The [verification](../../benchmarks/results/optimization-continuation/closure-equilibrium-aligned-deep-verification.json)
checks exact retained-prefix equality, both source archives, native physical
source equality, unchanged closure-target/response-map definitions, bound
probe samples, canonical primal, corrected geometry and full native gates.
It rejects 36 damaged copies. Sampling and metrics may evolve without claiming
that the physical model or target changed; native physics and target code remain
bound. The audit now selects this verified completion and retains the failed
parent. M2 has seven all-checks-passing programs and seven complete scientific
failures on the recorded configurations. Global adjusted support is unverified.

The local geometry warm retry stops at the host memory reserve after three
checkpoint products, peaking at 10956 MiB. Completed phase states and control
pullbacks are released before constructing the next phase; eight recurrence/
mapped-objective product tests and two global cleanup-path tests pass. A serial
full-case retry is active. No complete geometry case is accepted.

The Taylor probe reuses the validated objective gradient. Its forward equilibrium
solves still perform their own Newton products; the probe's zero-new-derivative
field refers to objective derivative products, not all internal native products.

### Geometry reference execution and callback initialization

The serial local phase-release attempt stops at the process memory limit after
574.3 guarded seconds, with a sampled peak of 11020.8 MiB. Its first 23 checks
pass, including the inverse fit, realized transport and grid-error derivative
product comparisons. The grid finite-difference audit retains four sampled
pairs before termination. Grid and depth optimization remain unfinished.
The [terminal guard](../../benchmarks/results/optimization-continuation/geometry-local-phase-release-current-guard.json)
is authoritative even though the interrupted producer retains `running`.

A [callback profile](../../benchmarks/results/optimization-continuation/geometry-reference-callback-profile.json)
measures five ordinary evaluations at the saved fit. The tested callback pairs
do not overlap (`peak_active_callbacks=1`). The canonical error agrees with the
parent, while endpoint RSS grows from about 4136 to 5535 MiB. This observation
does not distinguish live state, allocator retention and executable storage.
It does not support callback overlap as the explanation for this attempt.
The 46.8-second guard peaks at 5860 MiB.

Finite reference evaluation now releases retired cached endpoints before
constructing a new candidate and synchronizes each tangent timestep. Geometry
validation releases fine-grid reference objects before depth design. Two native
[regressions](../../benchmarks/results/optimization-continuation/geometry-reference-memory-current.json)
pass, covering ordinary endpoint fields, checkpoint replay, JVP/VJP, finite
differences, JIT and reconstruction after release. This verifies numerical
behavior on the fixture; the global memory claim still requires execution.

The adjusted geometry prototype exposes equilibrium and periodic coarse/fine
field comparisons using native implicit responses. Its first equilibrium
fixture passes derivative checks but fails under JIT because a fresh callback
thread allocates state before entering tracing. Routine context defaults now
initialize independently in every thread. Three thread allocation/policy/stack
[regressions](../../benchmarks/results/optimization-continuation/routine-context-current.json)
and the complete native equilibrium
[fixture](../../benchmarks/results/optimization-continuation/adjusted-geometry-equilibrium-callback-current.json)
pass. The seasonal and statistical
[fixtures](../../benchmarks/results/optimization-continuation/adjusted-geometry-periodic-preflight.json)
subsequently pass, including two independently initialized forward climates.
Their joint guard takes 301.8 seconds and peaks at 6365 MiB. Public dispatch is
enabled for the three adjusted modes, with an explicit invariant-periodic
method required for statistical geometry. Nine focused
[dispatch and control-product checks](../../benchmarks/results/optimization-continuation/adjusted-geometry-dispatch-current.json)
pass. These are numerical fixtures and API checks; none establishes annual or
global adjusted geometry acceptance. The complete local validation-stage resume
is running with the retained inverse prefix and exact archived parent Veros
package.


The public equilibrium fixture first stops because its test enters AD without
preparing a concrete reference. The corrected
[prepared public fixture](../../benchmarks/results/optimization-continuation/adjusted-geometry-equilibrium-public-prepared.json)
passes ordinary values, native implicit JVP/VJP, finite differences and JIT.
The failed fixture report is preserved. Two current public finite-reference
[regressions](../../benchmarks/results/optimization-continuation/geometry-reference-public-memory-current.json)
also pass after dispatch integration.

The local validation resume passes its full nine-scale grid audit, bringing its
retained prefix to 25 checks. Its guard peaks at 8138 MiB and finishes after
214.2 seconds. The producer reports an error during the first grid-design
iteration: a native wet-geometry rejection aborts backtracking. A 30.7-second
[control-only probe](../../benchmarks/results/optimization-continuation/geometry-grid-trial-admissibility.json)
confirms the rejected coordinate `0.0166667` has bottom fraction `0.0174999`,
below the original `0.1` minimum. This is an inadmissible candidate, not an
accepted model state or a derivative remedy. Other sampled candidates retain
native success codes.

Grid backtracking now records and rejects native geometry codes 4, 5 and 6
before allocating a refined reference. The derivative audits still reject
nonfinite differences, and all other execution errors propagate. Grid and depth
design have separate entry points so a source-bound stage resume need not repeat
the fit or grid finite-difference audit. Three complete analytic geometry
[workflow regressions](../../benchmarks/results/optimization-continuation/geometry-admissible-stages-current.json)
pass with the original derivative/design checks active. The new design-stage
resume retains the exact 25-check prefix, archived parent Veros package and
admissible-point accuracy definition. A fresh canonical value and first native
gradient must match the saved audit before optimization proceeds. Completion
remains unproven while that worker runs.

The CUDA backend needs device access outside the execution sandbox. The initial
sandbox probe fails with `CUDA_ERROR_NO_DEVICE` despite `nvidia-smi` exposing a
12 GiB RTX 3060. The same bounded
[host preflight](../../benchmarks/results/optimization-continuation/gpu-native-geometry-host-preflight.json)
passes masked native tridiagonal values against NumPy and verifies JVP/VJP and
two finite-difference scales. Its guard takes 4.6 seconds and peaks at 849 MiB
host memory. This establishes an available alternative execution device; it does
not establish ocean geometry parity, a speedup or global fine-state adjoint fit.
Clear those gates before assigning a full geometry case to the GPU.


The [design-stage resume](../../benchmarks/results/optimization-continuation/geometry-local-design-resume/result.json)
completes all 33 original local geometry checks with no failures. Grid error
falls from `1.02310034` to `0.12921509`, and the bounded depth exchange diagnostic
rises from `22.89268127` to `28.83595733`, with final depth-control norm one.
Grid backtracking exhausts the declared step list near the native admissibility
boundary; depth design uses its original eight-iteration budget. Neither result
is a global optimality certificate. The guard takes 824.6 seconds and peaks at
8412 MiB. This is incremental design-stage cost; the retained inverse and grid
verification required their earlier workers.

The [completion verifier](../../benchmarks/results/optimization-continuation/geometry-local-completion-verified.json)
binds the full 33-check program, exact retained prefix, source archives, physical
model, native regression versions, canonical grid value and fresh gradient. It
recomputes finite-difference/Taylor criteria and design improvements, rejects 23
damaged copies and passes 43 inventory/evidence tests. The first verification
producer has a pytest-hook signature error after its 23 damaged-copy checks;
that terminal guard and partial report remain preserved. The corrected verifier
requires no new ocean evaluations. The
[updated audit](../../benchmarks/results/optimization-triage/assessment-local-geometry-completed.json)
records 18 all-checks-passing cases, ten completed failures, four unverified
geometry cases, one unresolved ten-year derivative, one unresolved closure
reference and one scientific exclusion with an incomplete ensemble. Its
retained guarded-worker ledger is 59.07 hours at the recorded snapshot.

The first GPU ocean fixture lacks the CPU backend required by JAX host
callbacks. Enabling both CUDA and CPU exposes a device-placement defect:
callbacks run in a CPU default context, while the native TDMA path is selected
for the GPU model. Its CPU lowering receives a missing system-depth argument.
Finite-geometry and implicit-response callbacks now explicitly restore their
model device and transfer arguments there. Native CPU and GPU regressions are
still running; no global GPU geometry or memory-fit result is established yet.

CPU model-device callback verification passes 28 tests, including native finite
geometry and implicit-response/stability checks. The complete small GPU fixture
hits a 240-second guard, and an isolated 100-iteration BiCGSTAB pilot also times
out. The pilot changes no residual or derivative criterion and is not adopted.
Small and large-buffer reentry probes pass, excluding those simple callback
patterns as sufficient explanations for the ocean test's budget stop.

An instrumented [GPU primal profile](../../benchmarks/results/optimization-continuation/gpu-geometry-primal-profile.json)
passes ordinary and wrapped reference evaluation. A subsequent partial
[derivative profile](../../benchmarks/results/optimization-continuation/gpu-geometry-derivative-profile.json)
passes direct and wrapped JVPs and a native checkpoint VJP contraction before
its budget expires during a repeated wrapped transpose. Its traces identify
backend compilation at the first tangent product. The focused
[public transpose completion](../../benchmarks/results/optimization-continuation/gpu-geometry-transpose-current.json)
uses four CPU cores and existing compilation caches, matches the independently
measured contraction, passes both original finite-difference tolerances, JIT
and checkpoint replay. Its guard takes 53.4 seconds and peaks at 2721 MiB host
memory. This is staged verification on the small fixture, not a cold-run speedup,
a complete global GPU case or proof that the global fine-state adjoint fits.

Statistical responses and refined periodic references now accept a supplied
stability eigensolver, retaining the periodic API's native eigenpair residual
checks. Seventeen [API/estimator tests](../../benchmarks/results/optimization-continuation/statistical-stability-provider-current.json)
pass. The [native reference fixture](../../benchmarks/results/optimization-continuation/statistical-reference-provider-native-current.json)
also passes with a supplied solver, four independent ordinary climates, all
three moments, changed-start agreement and rejection of insufficient burn-in.
This supplies a way to reuse spectral work for the corrected statistical
closure reference after native operator checks; that reference remains
unverified. Do not repeat tendency fits before clearing this reference gate.

### Thirty-day geometry inverse prerequisites

The [initial audit](../../benchmarks/results/optimization-continuation/geometry-trajectory-initial-derivative-preflight/result.json)
passes all seven original primal, product, finite-difference and Taylor checks
in 174.9 guarded seconds with 7564 MiB peak. The subsequent
[cold inverse](../../benchmarks/results/optimization-continuation/geometry-trajectory-inverse-resume/result.json)
terminates at an inadmissible native geometry trial after ten iterations. Loss
falls only from 1 to 0.929, with unresolved projected gradient. Its 558.7 guarded
seconds and complete failed evidence remain recorded.

An independent [linear-model diagnostic](../../benchmarks/results/optimization-continuation/geometry-trajectory-matrix-diagnostic/result.json)
checks the grouped Jacobian against the original checkpoint adjoint and a
separate streamed directional product. Relative errors are `3.29e-13` and
`4.00e-14`. SLSQP agrees with an independent norm-constrained quadratic solve.
The quadratic model is accurate for its own subproblem but predicts the nonlinear
objective poorly away from the initial point. A normalized negative-gradient
step of 0.3 reaches ordinary loss 0.310, versus 0.949 for the Gauss–Newton trial.
The synthetic truth remains feasible and has zero measured loss. This diagnostic
costs 141.0 guarded seconds; no infeasibility claim follows from the cold stall.

Geometry inverse backtracking now rejects native codes 4, 5 and 6 before model
execution. Other native failures still propagate. A bounded search along the
independently checked initial gradient selects the trajectory geometry start;
it changes no objective, norm bound or convergence gate. Forty-one focused
admissibility regressions pass, and the subsequent initialization verification
passes 51 tests. The [corrected inverse stage](../../benchmarks/results/optimization-continuation/geometry-trajectory-gradient-start-resume/result.json)
passes all 17 checks, retaining the exact seven-check prefix and native model,
with a fresh matching canonical initial value. Nine accepted iterations reach
loss `2.80e-20` and projected gradient `1.82e-9`. Withheld loss is `1.86e-19`;
observable recovery, transport and all control budgets pass. The guard takes
530.0 seconds and peaks at 7992 MiB. Independent refined-reference and grid
derivative validation then runs at the saved fit before design optimization.

The [validation](../../benchmarks/results/optimization-continuation/geometry-trajectory-validation-resume/result.json)
passes the four refined-reference and discrete-realization checks, followed by
primal/product agreement and gradient finiteness. Its finite-difference plateau
fails: none of nine scales from `1e-2` through `1e-6` matches tangent `102.08286`
at the original tolerance. Differences range from `-476.36` to `246.23`, with
the two largest-scale estimates near 43. The original Taylor criterion passes
on two sampled intervals; that does not override the failed plateau. The guard
takes 940.1 seconds and peaks at 9066 MiB. Grid and depth optimization do not run.
An [offline audit](../../benchmarks/results/optimization-continuation/geometry-trajectory-grid-gate-audit.json)
checks source archives, exact retained prefixes, canonical controls and the
declared thirty-day configuration, and independently recomputes zero matching
finite differences without ocean evaluations. This is a numerical blocker for
this fitted reference objective, not a unique mechanism or infeasibility proof.

Forty-six guarded inventory, feasibility and provider-scope regressions pass in
2.4 seconds at 582 MiB. The first corrected statistical-reference preflight stops
before ocean setup at an exact research-source mismatch. An AST comparison
identifies only an added post-advance native status check; numerical expressions
are unchanged. Its source-checked successor stops while requesting diagnostic
metadata from a value-only baseline response. Both failed producers and guards
remain. The next producer verifies and saves the freshly solved native baseline
root, uses its mean/variance to freeze the original event thresholds, and retains
the fine operator, eigenpair, sensitivity and independent-climate gates. It is
complete. The [corrected statistical reference](../../benchmarks/results/optimization-continuation/closure-statistics-aligned-reference-baseline-current/result.json)
passes its fresh fine roots, native operator holdouts, eigenpair and sensitivity
checks, four ordinary climates and changed-start comparison. Fine root residuals
are `1.64e-12` and `1.84e-12`; operator holdouts agree within `4.72e-12`.
The retained supplied spectrum has radius `0.00653501`, with fresh native pair
residual `8.63e-6` and sensitivity residual `1.71e-8`. This is conditional reuse
of the bound historical dominant spectrum after current native checks, not a
new largest-modulus search. The four climates preserve the declared twenty-year
burn-in and thirty-two sampling windows. Changed-start error is `4.55e-13`.
The guard takes 1420.0 seconds and peaks at 2506 MiB.

The fresh aligned statistical training arrays differ from the completed seasonal
case by up to `6.43e-13` in tracers and `4.88e-23` in instantaneous tendencies.
Those arrays are not bit-identical, so the complete corrected statistical case
runs a fresh fit. It freezes the reference preflight's native sources and
reuses its fine target only after exact newly generated dataset arrays, native
settings, event thresholds and sampling budgets match. This avoids repeating
the four fine climates. Coarse validation, fitted-branch checks, transfer and
independent statistical derivative ensembles execute. The complete corrected
case passes forty of its forty-one original checks. Circulation transfer remains
the sole failure, with loss `0.64830195` before fitting and `0.64818505` after
fitting, missing the required 50% reduction. Fit gradient norm is `5.70e-13`.
All twenty coarse climate records, including the sixteen derivative records,
retain original controls, burn-in and sampling budgets. Both original derivative
confidence checks pass. The guard takes 1620.1 seconds and peaks at 4407 MiB.
The [reference verification](../../benchmarks/results/optimization-continuation/statistical-aligned-reference-verification.json)
rejects twenty damaged copies, and the
[full-case verification](../../benchmarks/results/optimization-continuation/statistical-aligned-closure-verification.json)
rejects twenty-seven. These reconstruct evidence without new ocean evaluations.
Fifty-nine inventory, feasibility and reference regressions pass.

M1 remains at seven passes, two completed failures and one unresolved derivative.
M2's fourteen recorded programs all complete with seven passes and seven
scientific failures. The corrected references and completed programs close M2's
numerical inventory; they do not establish all scientific targets or global
adjusted support. The recent complete local geometry case advances M3.

### Saved-column damping and narrower trajectory probes

Four [additional grid finite differences](../../benchmarks/results/optimization-continuation/geometry-trajectory-grid-finer-probe/result.json)
at `1e-7`, `3e-8`, `1e-8` and `3e-9` reproduce the canonical objective but still
miss the original derivative tolerance. Their values are `93.65951`, `13.95398`,
`104.24243` and `107.31077`, against tangent `102.08286`. The guard takes 305.6
seconds at 4608 MiB. No new objective AD product is computed. Preserve the failed
grid gate before any grid or depth optimization.

The [independent TKE damping audit](../../benchmarks/results/optimization-continuation/tke-surface-damping-audit.json)
uses the saved day-three/four snapshots and archived physics, without an ocean
evaluation. Moving the mixing-length floor before neighbor limiting leaves the
surface-error directional derivative unchanged. The worst column has surface
energy `6.5754e-23`, mixing length `1e-8`, viscosity fixed at its lower bound and
zero mixing-length directional derivative. The raw implicit surface solution is
`-8.8746e-5`, before the existing surface clipping. Differentiating its damping
coefficient and independently solving the vertical column predicts exactly the
native one-below-surface error `-0.0011678403798534667`. Its matrix condition
number is 7.57. The singular square-root rate, rather than poor conditioning of
this matrix, explains this particular amplification. An algebraic surface
constraint removes this coefficient contribution, but changes the discretization
and requires native derivative, correction-energy and trajectory tests before
adoption. This establishes neither a unique ten-year mechanism nor a remedy.

The [frozen surface-constraint prototype](../../benchmarks/results/optimization-continuation/tke-surface-constraint-pilot/result.json)
passes native column energy balance, surface complementarity and JVP/VJP/finite
differences, including single-wet-layer columns. The correction-energy residual
is `5.52e-14`. On the saved global timestep, surface-error output norm falls from
`0.00116786` to `1.50186e-9`, a ratio of `1.286e-6`. Its guard takes 40.3 seconds
at 2762 MiB. Only the frozen archived TKE module changes; production physics is
unchanged. This is a correction-discretization experiment, not a new energy floor.

The [daily field audit](../../benchmarks/results/optimization-continuation/tke-surface-constraint-frontier/products.json)
then completes thirty days from the same historical prepared carry without the
original TKE error trigger. Across all three scales, maximum temperature,
salinity and TKE relative errors are `1.38e-4`, `1.48e-5` and `2.54e-4`.
Its guard takes 48.6 seconds at 4116 MiB. These short-window results do not
replace the ten-year derivative gate. A one-year diagnostic retains intermediate
scalar gates and complete restart snapshots before any longer experiment.

The [one-year pilot](../../benchmarks/results/optimization-continuation/tke-surface-constraint-annual/result.json)
completes in 187.6 guarded seconds at 3859 MiB. All three finite differences
match terminal heat, terminal overturning and sampled mean heat at the original
`rtol=2e-3`, `atol=1e-8`. The intermediate day-120 and day-240 scalar gates also
pass. Terminal heat tangent is `3.98657767`, with differences from `3.98658597`
to `3.98658976`; overturning tangent is `-0.26524665`, with differences from
`-0.26550701` to `-0.26517712`. Complete paired and tangent states are retained.
These are modified-discretization diagnostics, not an accepted M1 matrix case.

An [independent column source audit](../../benchmarks/results/optimization-continuation/tke-surface-constraint-column-audit.json)
reconstructs the old native dissipation to `4.14e-25` and verifies the experimental
correction energy balance to `8.67e-19`, with no model evaluations. The surface
correction changes from `1.72562e-6` to `3.49929e-6`; one-below-surface energy
remains negative. This is a substantive correction-discretization change and
does not establish full TKE positivity.

The [saved-field audit](../../benchmarks/results/optimization-continuation/tke-surface-constraint-field-audit.json)
checks twenty-one complete annual restart files without new model evaluations.
At day 360 the smallest-scale relative errors are `0.0032744` in temperature,
`0.0004981` in salinity, `0.0014104` in TKE and `0.0001753` in EKE. At `1e-5`,
temperature and TKE errors are about 0.98 and 2.24. The passing scalar products
therefore do not establish uniform full-field derivative agreement. The longer
diagnostic retains its original scalar stopping rule and complete failure
restarts; no model adoption or M1 acceptance follows from these pilots alone.

The [longer continuation](../../benchmarks/results/optimization-continuation/tke-surface-constraint-long/result.json)
verifies the complete day-360 restart values and tangents, then clears its scalar
gates through day 960. It stops at day 1080 with zero matching scales for both
heat and overturning. Heat AD is `5.08391085`, against differences `5.12147`,
`5.11901` and `5.11965`; overturning AD is `-0.49108727`, against `-0.45441`,
`-0.45537` and `-0.45525`. The guard takes 324.5 seconds at 3913 MiB. Seven
complete paired/tangent failure restarts are saved. The remaining 2520 days of
the proposed ten-year diagnostic do not run.

The [forward-only probe](../../benchmarks/results/optimization-continuation/tke-surface-constraint-finer/result.json)
at `1e-7` gives heat `5.11955` and overturning `-0.45544`, still outside original
tolerances. It takes 109.2 guarded seconds at 1489 MiB and uses no AD trajectory.
Its conditional `3e-8` pair does not run. These measurements preserve the failed
gate; the prototype is not adopted and supplies no ten-year remedy.

An [independent field audit](../../benchmarks/results/optimization-continuation/tke-surface-constraint-failure-field-audit.json)
reconstructs relative errors near one in all four fields at the failed endpoint.
Temperature tangent norm is about 212,254, compared with secant norms 45–196.
The [localization](../../benchmarks/results/optimization-continuation/tke-surface-constraint-failure-localization.json)
places all four largest discrepancies in interior column `[72, 12]`. Its
positive level-11 TKE and tangent give a linearized endpoint zero-crossing
control radius `2.11e-8`. This neither locates the first trajectory defect nor
guarantees an appropriate finite-difference scale over the full response.
Earlier growth into this column is the next diagnostic, before another long
model variant. This sequence changes no M1/M2 case acceptance count.

### Interior TKE branch decomposition

The [target-column replay](../../benchmarks/results/optimization-continuation/tke-surface-constraint-column-growth/result.json)
restores the complete day-360 state and smallest saved control pair. The suspect
column agrees closely through day 630. Its temperature error first exceeds the
declared localization trigger at day 852. Nearly all of that step's error is
transported from incoming TKE. The replay costs 154.4 guarded seconds at 2926
MiB, saves both transition states and stops. These thresholds localize a defect;
they do not replace a matrix acceptance gate.

The [independent column reconstruction](../../benchmarks/results/optimization-continuation/tke-interior-branch-decomposition.json)
uses the saved day-851 timestep histories to inspect the preceding step without
another replay. All three primal columns agree within `1.09e-19`; the native
tangent agrees within `1.70e-21`. Base and plus-side old TKE at level 11 are
negative, while the minus side is positive. Its lagged buoyancy-limited damping
rate changes from zero to `3.65e-5`. The positive branch reaches that rate across
a floor-transition energy of about `2.73e-25` in this column.

Removing only that coefficient branch explains about 90.2% of the paired TKE
defect, contradicting the initial 99% expectation. The failed expectation source
is retained. An exact matrix/source/advection decomposition closes within
`5.49e-14`. The remaining contribution is dominated by numerical advection-work
redistribution: the native strict `TKE > 0` eligibility mask allocates nonzero
work to the minus cell and zero to the base/plus cells. The actual masked work
and its native tangent match this formula across the saved global fields.
These are primal model branches; changing their adjoint without changing the
forward model would give an inconsistent derivative.

### Continuous column reference equations

A coupled, unadopted reference extends the buoyancy-limited damping rate through
zero old TKE and applies dissipation to positive updated energy. An active-set
column solve retains the implicit surface correction and nonnegative
dissipation. Numerical work is allocated as `C E+ / (E+ + dt |C|)` in interior
cells, with the existing always-eligible surface reservoir. A scalar conservation
equation determines `C`. This makes interior allocation continuous and bounds
its magnitude by available TKE per timestep, without an energy-floor parameter.
It changes the model's correction equations and does not ensure full TKE positivity.

The [NumPy/SciPy verification](../../benchmarks/results/optimization-continuation/consistent-tke-reference-verification.json)
checks 48 columns against an independent convex minimization, energy balance,
surface complementarity, nonnegative dissipation and implicit derivatives. The
largest oracle difference is `1.57e-7` in the dimensionless tests, and at most
three active-set iterations are needed. Allocation conservation and derivatives
pass for positive, negative and zero integrated work. No ocean timestep runs.

The [native-kernel verification](../../benchmarks/results/optimization-continuation/consistent-tke-native-verification-current.json)
then checks the serial JAX/TDMA implementation against the independent reference.
Allocation JVP/VJP/finite differences include cell-volume sensitivities. Column
JVP/VJP/finite differences and JIT pass, including single-wet-layer columns.
Native column differences are at most `1.12e-16`. Its guard takes 9.4 seconds at
784 MiB. The same kernel checks also pass on the RTX 3060. Distributed
implementation and acceptance remain unverified.

### Native integration and current-source trajectories

The [native stage check](../../benchmarks/results/optimization-continuation/consistent-tke-stage-native-islands/result.json)
matches the independent saved-column reference within `1.1e-19`. The
[full CPU timestep](../../benchmarks/results/optimization-continuation/consistent-tke-full-step/result.json)
and [GPU timestep](../../benchmarks/results/optimization-continuation/consistent-tke-full-step-gpu/result.json)
pass primal/JIT, tangent/adjoint contractions and finite differences for
temperature, salinity, velocity, TKE and EKE. Each field has at least two
matching scales at the original `2e-3` relative tolerance. The largest scale
still fails for TKE/EKE. These are affine perturbations of one saved carry,
rather than complete forcing trajectories. CPU and GPU guards take 90.8 and
169.6 seconds respectively; cold GPU execution is not a measured speedup.

A [120-day field diagnostic](../../benchmarks/results/optimization-continuation/consistent-tke-field-frontier/products.json)
does not trigger its `0.1` field-error threshold. Its largest TKE errors over
the whole window are `0.0172`, `0.0124` and `0.000191` at the three scales.
The diagnostic threshold does not replace stricter matrix acceptance gates.

The prototype is then ported to frozen current sources, including centered
density arithmetic. Ten [occupied-energy tests](../../benchmarks/results/optimization-continuation/consistent-tke-current-energy/result.json)
pass. Four additional [actual redistribution-stage tests](../../benchmarks/results/optimization-continuation/consistent-tke-partial-work-verification.json)
check signed work, conservation, occupied-energy drain bounds and geometry
JVP/VJP/finite differences in closed and cyclic configurations. Their
manufactured raw work does not validate upstream advection-energy calculation.

The [fresh GPU annual pilot](../../benchmarks/results/optimization-continuation/consistent-tke-current-annual-gpu/result.json)
uses 360 days of preparation on this model, followed by 360 response days.
Heat and overturning derivatives match all three finite-difference scales at
days 120, 240 and 360, as does mean heat. Complete preparation and paired/tangent
restart states are retained. The guard takes 188.6 seconds at 2041 MiB.
Passing these scalar checks does not establish uniform full-field agreement.

The [longer GPU continuation](../../benchmarks/results/optimization-continuation/consistent-tke-current-long-gpu/result.json)
passes both scalar products at all three scales through day 840, then stops
on a native pressure-solver failure. A [forward-only recovery](../../benchmarks/results/optimization-continuation/consistent-tke-solver-failure-recovery/result.json)
reproduces it in the minus-`3e-6` trajectory at response day 863 and saves the
complete before/after states and pressure coefficients. The earlier continuation
did not serialize its previous passing boundary on this exception path; those
missing states cannot be claimed as retained evidence. The model remains
unadopted, and M1 acceptance counts are unchanged.

### Pressure fallback accuracy

The [independent matrix reconstruction](../../benchmarks/results/optimization-continuation/pressure-failure-matrix-audit/result.json)
uses the saved tendencies and coefficients without another ocean step. Cyclic
ghost enforcement after the solve changes identity boundary rows, so those
rows are restored to their prescribed right-hand side before evaluating the
saved interior residual. That residual is `1.01663e-8`, above the physical
`1e-8` gate but below the old inner acceptance limit `1.09380e-6`. Sparse LU
solves the same problem to `1.53e-13`; the gate is attainable.

Fallback selection now requires both the original relative accuracy for small
sensitivity right-hand sides and the final physical residual criterion.
The final criterion is unchanged. The [five focused regressions](../../benchmarks/results/optimization-continuation/pressure-fallback-regression-verified.json)
pass, including tiny right-hand sides, tangent/adjoint products and rejection
when the fallback also fails. The original regression reproduces the primal
failure. An intermediate test additionally demanded `1e-12` adjoint accuracy
from a mocked candidate meeting the solver's `1e-8` contract; the verified test
uses that contract for the adjoint assertion.

The recovered matrix passes native [CPU](../../benchmarks/results/optimization-continuation/pressure-failure-native-cpu/result.json)
and [GPU](../../benchmarks/results/optimization-continuation/pressure-failure-native-gpu/result.json)
primal/JIT/JVP/VJP checks. Residuals are `8.04e-13` and `2.17e-12`, with
derivative errors below `2e-13`, including a `1e-100` tangent right-hand side.
An [exact failed-step replay](../../benchmarks/results/optimization-continuation/pressure-failure-step-replay/result.json)
changes only this solver file in the frozen prototype. The formerly failed
step passes, and forward continuation to day 960 remains finite and passes
native status checks. Its guard takes 36.2 seconds at 1706 MiB. This clears
the reproduced solver failure; it does not establish a ten-year derivative
remedy or adopt the experimental TKE equations.

A [fresh pressure-corrected annual run](../../benchmarks/results/optimization-continuation/consistent-tke-pressure-fixed-annual-gpu/result.json)
repeats preparation rather than importing a trajectory from the older solver.
Both scalar products and mean heat pass all three scales. Its guard takes
170.8 seconds at 2724 MiB, including 32.7 seconds of producer preparation.
The successor longer driver checks native status daily and saves complete
current and last passing paired/tangent carries on solver exceptions as well
as derivative failures.

The [pressure-corrected continuation](../../benchmarks/results/optimization-continuation/consistent-tke-pressure-fixed-long-gpu/result.json)
passes both scalar gates at all three scales through day 840. At day 960 heat
still matches three scales, but overturning matches none: AD is `-0.32088767`
against finite differences `-0.32557408`, `-0.32563613` and `-0.32548264`.
Temperature tangent norm is about 43,159 against secant norms 35–161; the worst
discrepancy again occupies interior column `[72, 12]`. The run stops at that
unchanged gate, retaining all seven complete current states and all seven
last-passing day-840 states. The remaining 2640 proposed days do not run.
The guard takes 206.2 seconds at 2538 MiB. Resolving pressure fallback does not
resolve this derivative failure; localize its growth within the saved segment
before another model change or long experiment.

The existing four-configuration 400-by-200 CPU solver regression suite reaches
its [240-second cap](../../benchmarks/results/optimization-continuation/pressure-solver-native-regressions-guard.json)
after one completed test. The producer is therefore incomplete. A
[32-by-24 native configuration check](../../benchmarks/results/optimization-continuation/pressure-solver-small-native-regressions/result.json)
then passes all four pressure/streamfunction and closed/cyclic configurations,
including nonzero boundary values and independent assembled-matrix residuals,
in 10.0 guarded seconds. This supplies inexpensive configuration coverage; it
does not complete the larger-grid suite. Start with this smaller coverage
before budgeting another large-grid repeat.

### Convective diffusivity curvature

The [saved-segment replay](../../benchmarks/results/optimization-continuation/consistent-tke-pressure-fixed-column-growth/result.json)
starts at day 840 and first triggers its target-column temperature diagnostic
at day 847. It saves both sides of that transition after only seven replayed
days, costing 39.8 guarded seconds at 2017 MiB. Incoming tangent/secant error
transport contributes temperature-error norm `2.86`, compared with total error
`82.73`. The earlier incoming-TKE explanation therefore does not account for
most of this particular transition.

An [independent diffusivity reconstruction](../../benchmarks/results/optimization-continuation/consistent-tke-convective-diffusivity-audit.json)
matches the native mixing-length columns and target coefficients in all three
states. The suspect convective level has a fixed 100 m mixing length and
Prandtl number one, so both viscosity and tracer diffusivity equal `10 sqrt(E)`.
Its native derivative `2522.4044` matches the analytic derivative. The old
positive energy is `2.70e-7`, with control tangent `0.262`; the linearized
zero-crossing radius is about `1.03e-6`. Affine perturbations at `1e-6` span
substantial square-root curvature, whereas the local coefficient differences
match at `1e-7` and smaller. This verifies one coefficient path, not attribution
of the complete timestep error or a usable full-trajectory scale. Test smaller
complete forcing pairs using the saved prepared initial state and existing AD
product before considering a further model change.

The [first smaller complete forcing pairs](../../benchmarks/results/optimization-continuation/consistent-tke-pressure-fixed-finer-gpu/result.json)
reuse that prepared initial state and recorded day-960 AD product. Both heat
differences pass, but overturning still fails: `-0.32557928` at `1e-7` and
`-0.32407748` at `1e-8`, against AD `-0.32088767`. Temperature secant norms
increase to 1256 and 8472, still unlike the tangent norm 43,159. The local
coefficient's smaller-scale agreement therefore does not resolve the whole
trajectory. The guard takes 105.3 seconds at 1476 MiB, without any new AD
trajectory. The `1e-8` result moves toward AD, so a further forward-only
`1e-9`/`1e-10` pair ladder tests convergence before another model change.

That [further ladder](../../benchmarks/results/optimization-continuation/consistent-tke-pressure-fixed-finer-small-gpu/result.json)
fails both products at both scales. Overturning differences are `-0.43903725`
and `-0.33576697`; temperature secant norms are about 104,015 and 5,395,696.
The results become irregular rather than approaching a verified plateau.
The guard takes 104.7 seconds at 1469 MiB. No smaller forcing pair is justified
by these results alone. These seven tested scales establish failure of the
recorded gate, not an impossibility theorem for all derivative methods.

An [offline pressure-accuracy audit](../../benchmarks/results/optimization-continuation/consistent-tke-saved-pressure-accuracy.json)
reconstructs 28 retained pressure problems, verifying identical static geometry
and restoring cyclic ghost identity rows. The largest instantaneous residual
is `1.06e-11`, well below the unchanged physical gate. The largest sparse-LU
solution difference norm is `4.70e-11`. Paired instantaneous error secant norms
range from `9.71e-5` at `1e-7` to `0.1294` at `1e-10`; the recorded base pressure
tangent norm is about 176,658. These endpoint defects do not explain the large
field discrepancies by themselves. Their accumulation is unmeasured. The audit
takes 1.2 guarded seconds and no ocean steps. Measure fixed-control segment
sensitivity to representable state perturbations before another precision or
physics intervention.

The [fixed-control segment probe](../../benchmarks/results/optimization-continuation/consistent-tke-roundoff-segment-probe/result.json)
restores day 840 and repeats 120 native steps. Its unmodified endpoint matches
all four retained field arrays and both scalar observations exactly. Moving one
temperature at the suspect level upward by one ULP (`1.78e-15`) changes day-960
overturning by `8.24e-12`; a downward ULP changes it by `1.35e-12`. Perturbing
all interior wet temperatures by one ULP also changes the endpoint. The five
segments cost 39.3 guarded seconds at 1314 MiB, with no AD trajectory.

For comparison, dividing the single upward-ULP output change by a central
difference denominator `2e-10` gives `0.0412`, while the original overturning
derivative allowance is about `0.000642`. This is a deterministic sensitivity
comparison, not a stochastic-noise model or proof that all finite-difference
scales are impossible. It supplies a measured reason to stop shrinking the
control steps. A localized tangent for that single state coordinate can next
distinguish formal response amplification from finite-arithmetic effects before
another solver-precision or physics intervention. The experimental TKE model
remains unadopted and the original M1 gate remains failed.

The [updated evidence index](../../benchmarks/results/optimization-triage/assessment-pressure-fallback-and-tke-curvature.json)
includes these successes, failed derivative gates and the larger solver-suite
resource stop. Its acceptance tally remains 18 passing cells, eleven completed
scientific failures, one unresolved derivative, four unverified geometry cells
and one statistical exclusion with an unfinished ensemble. Retained guarded
worker elapsed time totals 61.93 hours; this is not GPU time, monetary cost or
a complete execution ledger. Fifty-nine evidence/feasibility regressions pass.

The [localized tangent](../../benchmarks/results/optimization-continuation/consistent-tke-roundoff-tangent-probe/result.json)
then propagates a unit temperature seed at that exact coordinate through the
same 120 days. The unmodified scalar values match the saved endpoint exactly.
Its formal overturning derivative is `-1.22115e-6` per temperature unit,
predicting `-2.17e-21` for the upward ULP. The measured change is `8.24e-12`.
This nine-order discrepancy does not match the formal linear response; it
motivates a precision intervention rather than another smaller forcing pair.
The guard takes 36.2 seconds at 1480 MiB. This is a localized tangent segment,
not a fresh full-horizon AD trajectory.

### Fixed-matrix pressure precision oracle

A serial frozen oracle replaces only pressure solves with a SciPy sparse-LU
factorization, retaining the native matrix product, implicit derivative and
final residual gate. Separate callbacks implement forward and transpose
solves. It is restricted to fixed geometry; no MPI, changing-coefficient,
batching or production acceptance is claimed. The
[GPU matrix verification](../../benchmarks/results/optimization-continuation/pressure-lu-oracle-native-gpu/result.json)
passes primal/JVP/VJP and `1e-100` tangent tests, with residual `1.71e-13` and
derivative errors below `1.6e-15`, in 2.1 guarded seconds.

The [same five fixed-control segments](../../benchmarks/results/optimization-continuation/pressure-lu-roundoff-segment/result.json)
then compare ULP responses against the oracle's own unperturbed repeat. They
take 40.4 guarded seconds at 1654 MiB. The upward single-cell ULP response
decreases to `-5.76e-13`, but the other three responses increase in magnitude:
single downward `-4.21e-12`, wet upward `-5.44e-12` and wet downward
`-6.30e-12`. Greater pressure accuracy therefore does not consistently remove
the measured resolution effect. This does not isolate its remaining source or
exclude accumulated pressure errors; it supplies no measured reason for a
fresh long LU run or an additional production solver change.

The [paired-observation reconstruction](../../benchmarks/results/optimization-continuation/consistent-tke-paired-observation-audit.json)
also tests a cheaper explanation without new ocean steps. It projects saved
temperature, velocity and GM-streamfunction differences directly with extended-
precision weights and sums, avoiding subtraction of independently accumulated
scalars. Both primal observations and their native tangent reconstructions
agree. None of the seven overturning differences passes; the smallest two
heat differences still fail. The discrepancy is predominantly Eulerian:
overturning AD splits into `-0.32210367` Eulerian and `0.00121600` GM, while
the `1e-7` pair gives `-0.32682852` and `0.00124923`. More accurate observation
summation does not resolve the gate. The audit takes 0.6 guarded seconds.

The [current index](../../benchmarks/results/optimization-triage/assessment-pressure-precision-and-paired-observations.json)
retains the precision experiments without promoting the prototype. M1 and M2
acceptance counts remain unchanged. Further attribution should inspect saved
momentum/pressure-forcing arithmetic before budgeting another long trajectory
or changing the physical equations.

### Hydrostatic arithmetic and larger solver coverage

The [saved momentum audit](../../benchmarks/results/optimization-continuation/momentum-arithmetic-audit.json)
reconstructs ten states without ocean steps. Integrating horizontal density
differences before forming pressure gradients is mathematically equivalent on
wet full-cell faces and reduces measured gradient error roughly 160–650 times.
The island system condition number is only 8.77. Native velocity updates
reconstruct within `2.8e-17`; accumulated arithmetic effects remain unmeasured.

A frozen equivalent-force helper passes independent 80-digit column checks,
uniform-profile zeros, density linearity and metric JVP/VJP/finite differences
on [CPU](../../benchmarks/results/optimization-continuation/hydrostatic-gradient-verification-cpu.json)
and [GPU](../../benchmarks/results/optimization-continuation/hydrostatic-gradient-stage-verification-gpu.json).
The [actual forcing caller](../../benchmarks/results/optimization-continuation/hydrostatic-gradient-caller-verification/result.json)
also passes extended-precision and derivative checks with other momentum
tendencies zeroed; maximum reconstruction error is `3.68e-21`.

The [fixed-control segments](../../benchmarks/results/optimization-continuation/hydrostatic-gradient-roundoff-segment/result.json)
give mixed ULP responses: three decrease, one increases, and the largest
overturning difference from the formulation's own repeat remains `4.12e-12`.
A [local restart-state ray](../../benchmarks/results/optimization-continuation/hydrostatic-gradient-local-ray/result.json)
uses the old day-840 base/tangent with full states and parameters perturbed
affinely at `1e-7`, `1e-8` and `1e-9`. After 120 days heat matches all scales
but overturning matches none. AD is `-0.32088767`; differences are
`-0.32546650`, `-0.32211727` and `-0.33253755`. These rays remove earlier
finite-difference truncation; they are not complete forcing trajectories.
The guard takes 82.1 seconds at 2450 MiB. The reformulation remains unadopted.

The [400-by-200 GPU solver suite](../../benchmarks/results/optimization-continuation/pressure-solver-native-regressions-gpu.json)
completes all four native JAX pressure/streamfunction and closed/cyclic cases,
including nonzero boundaries. All pass in 88.2 guarded seconds at 1127 MiB.
This completes larger-grid GPU coverage for the production fallback fix;
the CPU suite's 240-second resource stop remains incomplete.

### Signed TKE diffusion and a conservative column reference

The [transition budget](../../benchmarks/results/optimization-continuation/consistent-tke-transition-budget.json)
reconstructs all three day-846/847 columns within `1.09e-19` and checks native
AD against linearized active-set equations. The affected cell starts at
`2.70e-7` and receives `1.14e-6` from forcing. Diffusion involving negative
implicit energies contributes `-4.93e-6`, compared with `6.29e-10` from positive
energies and `-5.38e-9` from advection. Final TKE is `-3.53e-6`; its neighbor
is about `-3.11e-4`. The viscosity-coefficient tangent acting on negative
energies contributes `-2.2147`, versus `0.000286` on positive energies, in a
total native tangent `-1.9061`. These exact budget terms do not attribute the
complete nonlinear finite-difference defect. The audit costs 1.2 guarded seconds.

A separate unadopted reference changes the column equation to
`E + (L + R) max(E, 0) = rhs`, retaining the existing surface correction.
Here `I + L` is the diffusion matrix and `R` contains implicit damping.
Negative stored values do not enter this vertical diffusive flux. Advection
and other stages are unchanged; full TKE/EKE positivity is not established.
The positive part solves a linear complementarity problem with matrix
`I + L + R`. Its volume-weighted quadratic is strictly convex. An active policy
starts with positive-RHS cells and only adds cells, terminating after at most
one addition per cell. Column diffusion conserves signed energy, without an
interior energy floor or source.

The [independent reference](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-reference-verification.json)
checks 64 columns against a nonnegative least-squares solve of that quadratic.
Maximum solution difference is `4.45e-16`, budget residual `1.12e-15`,
complementarity violation `5.63e-16` and tangent relative error `1.09e-8`;
at most three policy iterations are needed. The
[saved-column counterfactual](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-saved-transition.json)
keeps incoming states, sources, coefficients and advection fixed. Final target
energies become positive in all three cases, with base `1.36e-6` and signed-
budget residuals below `2.1e-18`. This changes the forward equation and does
not establish an ocean-model remedy.

Native [CPU](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-native-verification-cpu.json)
and [GPU](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-native-verification-gpu.json)
checks cover 32 columns, dry bottom levels, single wet layers, signed/zero
sources, JIT/JVP/VJP/finite differences and positive scaling through `1e-100`.
Values match the independent reference within `6.67e-16`. The
[integrated stage](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-stage/result.json)
passes all ten occupied-volume budget, correction, geometry-derivative and
full-cell identity tests in 22.3 guarded seconds.

The [complete GPU timestep](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-full-step-gpu/result.json)
matches the independent saved-column result and passes primal/JIT, tangent and
two transpose contractions, with relative transpose errors below `8.66e-13`.
All six fields have two matching finite-difference scales (`1e-7`, `3e-8`) at
the original `2e-3` tolerance; `1e-6` fails. The guard takes 167.2 seconds at
5876 MiB. This is one affine saved-state step; fresh preparation and full-
horizon forcing validation remain open.

The [120-day local continuation](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-local-ray/result.json)
subsequently passes both scalar gates, with three matching heat scales and two
matching overturning scales. At `1e-7` and `1e-8`, temperature, salinity, TKE
and EKE field differences also agree at `2e-3`. Temperature tangent norm falls
from about 43,159 in the previous prototype to 33.95. The incoming day-840 state
and tangent belong to the old model, so this remains a hybrid diagnostic. It
costs 80.7 guarded seconds at 2424 MiB and justifies fresh preparation.

The [fresh annual attempt](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-annual-gpu/result.json)
performs 360 new-model preparation days, then stops at response day 120.
Heat matches all three original scales but overturning matches only `1e-6`.
Its errors decrease approximately quadratically with perturbation size rather
than becoming irregular. Complete day-120 paired/tangent states are retained.
The guard takes 81.2 seconds at 2107 MiB. A
[forward-only finer pair](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-annual-finer/result.json)
at `3e-7` yields overturning `0.25765404` against AD `0.25766406`, passing the
unchanged tolerance; heat and the four recorded field comparisons also pass.
It costs 29.8 guarded seconds with no new preparation or AD trajectory.
The original two-scale criterion now has two passing scales at day 120.
A staged annual completion can reuse that exact prefix and add the finer pair
while retaining the original coarse failures.

The [staged annual completion](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-annual-resume/result.json)
checks exact source agreement between the stopped attempt and finer pair,
restores complete day-120 carries and tangent, and recomputes both original
scalar products. The fourth pair supplies the second matching overturning
scale without changing the tolerance. All original prefix measurements remain
separate and unchanged. Continuation passes three overturning scales at day
240 and all four at day 360; heat and mean heat pass all four. Terminal
overturning AD is `-0.26099040`, against differences `-0.26087342`,
`-0.26097828`, `-0.26098475` and `-0.26097135`. The staged guard takes
103.7 seconds at 2132 MiB, excluding retained preparation/prefix and finer-pair
cost. Complete day-240 and day-360 states are saved.

The [longer diagnostic](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-long-gpu/result.json)
retains `3e-6`, `1e-6` and `3e-7`, saving two forward steps per day while
preserving the original two-match criterion. It stops at day 1080 with three
matching heat scales and one matching overturning scale. Complete current and
last-passing day-960 states are retained. At day 960, the finest temperature
secant norm is 1094.5 against tangent norm 44.46; scalar agreement alone does
not imply field agreement. This diagnostic costs 190.9 guarded seconds at
2511 MiB and does not complete the ten-year case.

A [matched annual comparison](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-forward-comparison.json)
verifies identical settings, geometry and controls between the two unadopted
coupled-TKE models. The additional positive-diffusion change gives a
volume-weighted temperature difference of 0.00524 K and changes overturning
by -0.306%. Negative stored TKE still occupies about 53.35% of wet volume,
with minimum -0.0113. This comparison is not stock-model or physical validation;
vertical diffusion of the positive part does not ensure full energy positivity.

The [ice-branch replay](../../benchmarks/results/optimization-continuation/positive-tke-ice-branch-recovery/result.json)
finds the first differing stock ice mask at response day 945, interior surface
cell `[58, 3]`. Base temperature is -1.80000351 C and raw cooling flux is
`-2.0952e-5` K m/s. The plus perturbation remains below -1.8 C while the minus
perturbation rises above it. The stock rule switches the nonzero cooling flux
off below that threshold. A one-step counterfactual freezes stock ice and
research eligibility masks to the base decisions, retaining each member's
state-dependent raw fluxes. Temperature secant-transport defect falls from
59,820 to `7.16e-7`, and salinity from 3666 to `3.08e-6`. This identifies a
local field-error jump, not the sole cause of the day-1080 scalar failure.
The 74.6-second replay does not adopt fixed masks or change model physics.

The measured incoming temperature secant estimates a threshold-crossing
radius of `1.83e-7` at that cell. One [smaller complete forcing pair](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-long-finer/result.json)
at `3e-8`, starting from the exact freshly prepared initial state, passes heat
and overturning at all nine sampled boundaries through day 1080. Endpoint
field relative errors range from `4.87e-5` to `6.59e-4`. Together with the
existing `3e-7` scalar pass, the stopped endpoint now has two matching scales
at unchanged tolerances. The guard takes 69.7 seconds with no new preparation
or tangent trajectory. Original coarse failures remain recorded. Continuation
can reuse both complete pairs and the saved day-1080 tangent; full-horizon,
checkpoint-adjoint, optimization and model-adoption gates remain open.

The [day-1080 restart continuation](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-long-resume/result.json)
rechecks the canonical restart value, tangent and both passing scales, then
passes every sampled scalar gate through day 1920. It stops at day 2040:
heat matches both scales, while overturning at `3e-7` is `-0.61278094` against
AD `-0.61478170`, failing the original tolerance. The `3e-8` result
`-0.61533759` passes, and its four field relative errors remain below `3.99e-4`.
The larger pair retains substantial inherited field error. Complete current
and prior day-1920 states are saved. The guard takes 198.0 seconds at 2268 MiB.
The [intermediate `1e-7` pair](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-intermediate-pair/result.json)
passes both scalar gates at all seventeen sampled boundaries through day 2040.
Endpoint overturning is `-0.61477767` against AD `-0.61478170`; field relative
errors lie between `2.08e-5` and `1.21e-4`. The guard takes 109.4 seconds at
1411 MiB, without another tangent trajectory. The measured ice-crossing radius
motivates this choice but does not certify the entire trajectory. The original
`3e-7` failure remains retained; no dependent optimization runs after that gate.
The source-bound continuation can resume day 2040 with `3e-8` and `1e-7` at
unchanged tolerances.

The [day-2040 continuation](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-long-completion/result.json)
rechecks the saved value, tangent and both passing pairs, then reaches response
day 3600. Both heat and overturning pass at every sampled boundary from day
2160 through 3600. Terminal heat AD is `3.90184442` against differences
`3.90177775` and `3.90199261`; overturning AD is `-1.12180720` against
`-1.12171069` and `-1.12174636`. All four endpoint field relative errors lie
below `9.19e-4`. Native status is checked daily and complete states are saved
at each response year. The guard takes 293.4 seconds at 1950 MiB. This completes
the staged ten-year tangent/forward-pair diagnostic in the frozen experimental
model, retaining the original failed attempts and smaller-pair costs. It does
not establish checkpoint adjoint/replay, finite-update validity, optimization,
MPI/backend portability or physical adoption. Those gates remain separate.

The [public auxiliary ten-year checkpoint adjoint](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-ten-year-adjoint/result.json)
passes all 25 checks. The mean-heat control gradient is
`[35.27428193, 3.32356086, -2.11091026, -2.71481753]`; its canonical directional
contraction `4.514950574` agrees with the independently retained streamed tangent
`4.514950514`. The two complete forcing pairs give mean-heat differences
`4.514775911` and `4.514985600` at the original response days 1200/2400/3600.
Both pass unchanged scalar tolerances. All three public checkpoint segments
reproduce the canonical heat and overturning observations exactly, with zero
recorded replay discrepancy. The guard takes 937.4 seconds at 5124 MiB. Each
1200-step segment uses sixteen RAM slots (about 1.01 GB of checkpoint payload)
and 4275 recomputed steps, for 12,825 total replay steps. This verifies the
experimental model's three-boundary-average heat adjoint, not its terminal
case objective or complete perturbation
optimization or all control families. Its subsequent finite-update trials apply
to that auxiliary functional. The original trajectory objective selects terminal
heat, as bound by the
[scope audit](../../benchmarks/results/optimization-continuation/terminal-objective-scope-audit.json).
Physical validation remains separate from the public implementation checks below.

Two [ordinary finite updates](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-finite-updates/result.json)
reuse that gradient with no new AD. At control norm `1e-3`, actual mean-heat
increase is `0.03427031` against predicted `0.03559701`; error `0.00132670`
exceeds the existing `1e-8 + 0.005 * abs(prediction)` allowance `0.00017800`.
At unit norm, actual improvement is `34.81888`, with all nine control and
applied-budget checks passing in both trials. The larger trial is a heat-improving proposal from the auxiliary gradient;
it is not a verified terminal-objective optimizer step. The
187.7-second guard peaks at 1266 MiB. The small-update prediction failure remains.

A [full-window mask counterfactual](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-finite-update-mask-attribution/result.json)
then replays the ordinary base while holding stock ice and research eligibility
masks to that base's daily decisions in the `1e-3` trajectory. All state-dependent
raw fluxes and zero-budget research projection remain. Canonical base
observations replay exactly. Although 506 stock-ice and 513 research-eligibility
decisions differ, mean-heat prediction error changes only from `0.0013267014`
to `0.0013266747`, a factor of 1.000020. Both applied budgets pass. The guard
takes 216.2 seconds at 1321 MiB. The earlier day-945 local mask attribution does
not explain this mean-heat finite-update failure; it supplies no reason to
change ice physics for this objective. Test a bounded smaller update range
before dependent repeated-gradient work.

The optional programmatic `gradient_finer_scales` audit extension retains every
original sample and uses unchanged plateau/Taylor gates. Extra pairs execute
only if the existing sweep fails. The [current affected-module verification](../../benchmarks/results/optimization-continuation/finite-scale-regressions-current/result.json)
passes all 63 tests in 255.2 guarded seconds at 3487 MiB, including the bounded
branch probe and rejection of consistent but incorrect AD at both default and
additional scales. 
The [bounded update probe](../../benchmarks/results/optimization-continuation/positive-tke-diffusion-finite-update-range/result.json)
passes at `1e-5`: actual mean-heat change `0.00035479165` versus predicted
`0.00035597011`, with error `1.17846e-6` below allowance `1.78985e-6`.
All control and applied-budget checks pass. The predeclared conditional `1e-7`
trajectory is skipped. The guard costs 99.0 seconds at 1249 MiB. This supplies
a measured usable local update scale, while retaining the failed `1e-3`
prediction. It does not imply linear prediction at unit control norm or a
completed constrained optimization.

The [checkpoint action audit](../../benchmarks/results/optimization-continuation/ten-year-checkpoint-cost-audit.json)
validates schedules for three separate 1200-step reverse segments without ocean
calls and reproduces the measured sixteen-slot count. Thirty-two RAM slots require 10,194 ten-year replay steps; sixty-four
require 7131, versus the measured 12,825 at sixteen. Ninety-six save only 21
further steps while adding about 1.9 GiB of payload. The sixty-four-slot peak
payload is about 3.76 GiB, giving an estimated process peak near 8014 MiB when
added to the measured sixteen-slot worker. That estimate is not native memory
verification. These counts apply to the auxiliary three-segment functional.
The original terminal objective can use one 3600-step checkpoint traversal,
whose capacity must be evaluated separately. Avoid a repeated baseline solely
for timing. The tested
sixteen-slot periodic-disk schedules require more replay than sixty-four RAM
slots and introduce unmeasured I/O costs. Keep the verified public adjoint and
its observations as the correctness reference. This audit costs 0.6 guarded
seconds, not another ocean trajectory.

### Public positive-energy diffusion policy

The candidate is implemented behind the default-off
`enable_tke_positive_diffusion` setting and research-runner
`--tke-policy positive_diffusion` option. Positive-energy diffusion and damping
use the implicit constrained column solve; numerical work uses continuous
allocation with global volume sums. Signed interior energy debt remains stored.
The Fortran compatibility path rejects the enabled policy.

The [public GPU timestep](../../benchmarks/results/optimization-continuation/positive-tke-public-full-step-gpu/result.json)
exactly reproduces every saved prototype primal field and its two transpose
contractions. Field finite differences pass at two retained scales. Fresh public
preparation and annual integration
[reproduce default and candidate states](../../benchmarks/results/optimization-continuation/public-tke-annual-parity/result.json)
with zero field differences. The corrected independent
[native energy audit](../../benchmarks/results/optimization-continuation/positive-tke-stock-budget-verification.json)
passes both TKE and EKE budgets. The matched annual candidate changes
volume-weighted temperature by 0.00532 K RMS and overturning by -0.3065%; these
are sensitivity measurements, not physical-accuracy guarantees.

The [regression batch](../../benchmarks/results/optimization-continuation/public-tke-regressions/result.json)
passes 62 tests, including independent column/work oracles, native callers,
geometry, default-path energy and singleton NumPy TDMA coverage. Complete
[NumPy/JAX ordinary timestep parity](../../benchmarks/results/optimization-continuation/public-tke-backend-parity-native-grid/result.json)
passes for all 100 state fields on the declared three-step ACC fixture.
[Distributed kernel products](../../benchmarks/results/optimization-continuation/public-tke-mpi-verification-single-wet-cell/result.json)
pass on one/two/four ranks. The small complete
[one/two-rank ocean fixture](../../benchmarks/results/optimization-continuation/public-tke-ocean-mpi-verification-runtime-parameter/result.json)
passes compiled/ordinary parity, active mixing-parameter derivatives, checkpoint
replay, finite differences and partition independence. None establishes a full
global MPI trajectory.

A [four-control Jacobian profile](../../benchmarks/results/optimization-continuation/public-tke-jacobian-profile/result.json)
passes grouped/individual product agreement. Warm grouped and individual medians
are 3.52 and 4.95 seconds on a twelve-day workload, but a concurrent MPI worker
shared CPU affinity during part of this profile. This is mathematical batching
verification, not an isolated performance comparison or a ten-year speedup.

At the unit-norm auxiliary-gradient proposal, a public directional probe stops
at extra monthly diagnostic gates. A source-bound continuation isolates a
stock-ice mask crossing at response day 351, with a local control radius near
`2.00e-7`. Holding both local masks fixed removes the large one-step temperature,
salinity and TKE secant defects. The
[local counterfactual](../../benchmarks/results/optimization-continuation/public-tke-perturbed-ice-recovery/result.json)
does not certify a whole trajectory or exclude the original terminal objective.
Do not spend on further monthly gate recovery before that exact objective's
numerical checks. The auxiliary proposal still falls short of the original
10% overturning target; it does not demonstrate infeasibility.

The [source compatibility audit](../../benchmarks/results/optimization-continuation/public-tke-source-compatibility.json)
checks current numerical sources against the public GPU timestep, annual parity
and regression archives. The only physical-source difference is confined by AST
comparison to the NumPy-only tridiagonal function. Current regressions cover its
empty and single-wet-cell cases. This permits reuse of the JAX evidence without
another GPU replay solely for that NumPy correction; it does not extend any
horizon or scientific claim. The
[updated inventory](../../benchmarks/results/optimization-triage/assessment-terminal-heat-audit-and-first-step.json)
indexes the public policy results and objective-scope audit while retaining the
original case counts. Its completed-work snapshot totals 64.16 guarded
worker-hours; ongoing experiments are excluded until their guards terminate. The separate
151.46-second interrupted unguarded test run is outside that total.

### Original terminal heat objective

The [public terminal preflight](../../benchmarks/results/optimization-continuation/public-tke-terminal-objective/result.json)
uses the actual trajectory heat loss and controls `(2, 3, 6, 7)`. It reuses the
prepared state independently reproduced by fresh public preparation, streams
one canonical tangent, and advances two complete signed forcing pairs to day
3600. Intermediate observations remain diagnostic. At the endpoint, heat AD
`3.901844425` matches secants `3.901992613` and `3.901777745`; overturning AD
`-1.121807204` matches `-1.121746358` and `-1.121710695`. The selected heat
remainders are `1.90e-10` and `1.60e-11`. These pairs are retained in full at all
three original observation boundaries.

The single 3600-step terminal checkpoint solve returns loss gradient
`[-36.76157508, -4.54991367, 2.45378458, 4.28219099]`. Its contraction
`-3.901844909` agrees with the independent `-3.901844425` tangent to `1.24e-7`
relative. Canonical objective value is zero and every final carry field agrees
exactly with the independent forward trajectory. All five preflight checks pass.
The separate original scale audit and first optimizer iteration below supply
additional evidence; the complete perturbation program remains unfinished.

Exact schedule counts select 84 RAM slots for this single traversal: 7116
recomputed steps versus 9245 at 64 slots and 7128 at 96. Actual raw checkpoint
peak is 5,303,512,032 bytes. The checkpoint phase takes 732.2 seconds; the whole
preflight takes 1323.8 guarded seconds with peak process-tree RSS 9181 MiB,
within its 10,000-MiB guard. The earlier auxiliary three-segment solve measures
a different objective and schedule, so these timings do not establish an
isolated speedup. Reuse the verified gradient, tangent and fine-scale curves
for the original scale audit rather than repeating any AD trajectory.

The trajectory perturbation program now uses `Response.terminal_feature` for
its affine terminal heat and overturning objectives. The factory chooses between
one complete checkpoint traversal and existing boundary composition using
validated forward/replay counts. Both pull initial-carry and runtime-parameter
cotangents through the original control transform. General observation
objectives retain their boundary composition. The
[129-check regression batch](../../benchmarks/results/optimization-continuation/terminal-feature-schedule-regressions/result.json)
passes in 249.9 guarded seconds at 3632 MiB peak, including native default,
positive-diffusion and fixed-mixing comparisons against direct AD. Recurrence
checks cover held-out phases, state/parameter controls and disk/RAM replay, and
reject a separate primal traversal during reverse evaluation. The
[source compatibility audit](../../benchmarks/results/optimization-continuation/terminal-feature-schedule-source-compatibility.json)
verifies unchanged model sources, control maps, observations and audit criteria.
AST differences in the case program are confined to the three explicit terminal
objective dispatches. No full-horizon replay is needed solely for that wrapper.

For the next necessary reverse solve, retain the physical initial-carry and
parameter cotangents as well as the projected control gradient. At the same
physical point, preparation, phase and objective, those cotangents can be pulled
through another applicable control family without repeating the ocean solve.
A different terminal objective still requires a new seed. When several outputs
are needed, compare this cost with one grouped control Jacobian; the short
concurrent profile alone does not establish the faster full-horizon choice.

The [full terminal heat scale audit](../../benchmarks/results/optimization-continuation/public-tke-terminal-scale-audit/result.json)
executes the original `common.gradient_checks` with all nine default scales and
two additional fine scales. Every default-scale central difference misses the
`2e-3`/`1e-8` tolerance. The two source-bound fine pairs pass, and Taylor orders
include 1.84098 and 2.05977 at the resolved range. All five original checks pass;
all coarse failures remain visible. Nine fresh complete pairs cost 1363.9
guarded seconds at 1170 MiB. Reusing the independently verified zero-point
adjoint, tangent and fine pairs avoids any repeated AD trajectory.

The [first original heat iteration](../../benchmarks/results/optimization-continuation/public-tke-terminal-heat-first-step/result.json)
uses unchanged normalized descent, radius-one projection and backtracking, with
the verified zero-point gradient. The first trial is accepted: controls are
`[0.98373424, 0.12175501, -0.06566291, -0.11459079]`, terminal heat is
1243.96957 versus baseline 1208.31105, and loss decreases by 35.65852. All eleven
improvement and prescribed/applied-budget checks pass. Identical scalar
reevaluations reuse that ordinary trajectory. The guard takes 98.8 seconds at
1269 MiB, with no new adjoint. This is one of eight original heat iterations;
initial-state and constrained optimization remain. Its terminal overturning
12.02510 Sv is about 9.47% below baseline, still above the 11.95414-Sv target.
It does not establish constraint infeasibility.

The [fixed-budget action comparison](../../benchmarks/results/optimization-continuation/terminal-objective-checkpoint-cost.json)
includes each scalar adapter's complete primal work. At four RAM slots, direct
execution requires 46,160 forward/recomputed steps versus 41,775 for the generic
segmented scalar path. At 84 slots, direct requires 10,716 versus 17,865.
Both have 3600 reverse steps. The terminal-feature factory retains segmentation
when its modeled work is lower. The current 129-test batch covers both choices
and verifies the segmented numerical products against independent direct AD.
These counts do not predict wall time, executable memory or I/O cost. A
redundant unguarded name-filtered test run was interrupted after 151.46 reported
pytest seconds; its [record](../../benchmarks/results/optimization-continuation/terminal-feature-redundant-targeted-tests.json)
is indexed separately from the guarded-worker ledger.

The [accepted-point terminal adjoint](../../benchmarks/results/optimization-continuation/public-tke-terminal-accepted-point-adjoint/result.json)
passes exact all-field replay and tangent agreement at `5.9e-8` relative. The
`1e-7` finite-difference failure remains recorded; the retained `3e-8` and one
fresh `1e-8` pair resolve the selected plateau. The necessary reverse solve
costs 678.1 guarded seconds at 7436 MiB and saves the full physical initial-state
and parameter cotangents. They support reuse only at the same physical point,
phase and terminal objective.

The [second original heat iteration](../../benchmarks/results/optimization-continuation/public-tke-terminal-heat-second-step/result.json)
uses that gradient without another reverse solve. The first trial is accepted,
and all eleven improvement/budget checks pass in 98.9 guarded seconds at
1271 MiB. Original history is `[0, -35.65851827, -35.88294006]`; six heat iterations
remain. The [terminal AMOC audit](../../benchmarks/results/optimization-continuation/public-tke-terminal-overturning-audit/result.json)
passes the public checkpoint, tangent and replay comparisons plus all five
original numerical checks. Retained scalar curves are reused, and one additional
`1.5e-7` pair resolves the Taylor gate. The reverse worker costs 664.9 guarded
seconds at 7445 MiB. Its saved full control pullback supplies the initial-state
AMOC components for an independent two-column Jacobian comparison.

The [constraint evaluation regression](../../benchmarks/results/optimization-continuation/constraint-value-gradient-verified/result.json)
separates scalar line-search trials from requested gradients while retaining the
SLSQP problem, starts, tolerances and KKT checks. The nonlinear reference problem
reaches the identical optimum with twenty gradient calls instead of thirty-two
and thirty additional scalar calls. This call pattern saves time when a gradient
costs more than 2.5 scalar evaluations; no ocean speedup is claimed. All sixty-four
inverse/progress regressions pass. Physical model and control-map sources are
unchanged by the optimizer edit.

The [initial-control preflight](../../benchmarks/results/optimization-continuation/public-tke-terminal-initial-jacobian/result.json)
passes eighteen required checks over all 3600 timesteps. Its public two-column
Jacobian matches the saved independent initial-control AMOC adjoint components,
all canonical fields replay exactly, and the terminal heat directional product
matches an independent tangent and complete `3e-8`/`1e-8` pairs. Auxiliary terminal
AMOC finite differences fail at both small scales and remain diagnostic failures.
The grouped Jacobian takes 473.0 seconds; the whole worker takes 1082.5 guarded
seconds at 2800 MiB. The original initial-heat scale audit and optimization remain.

The [first actual SLSQP feasibility trial](../../benchmarks/results/optimization-continuation/public-tke-terminal-constraint-first-trial/result.json)
uses the verified zero-point gradient and one ordinary trajectory. It misses the
ten-percent target by `0.03114` Sv at forcing norm `0.26862`; all ten physical and
budget checks pass. A separate predeclared `1.05` radial extension then provides a
[nonlinear feasible witness](../../benchmarks/results/optimization-continuation/public-tke-terminal-constraint-radial-witness/result.json):
overturning is 11.92125 Sv against target 11.95414 Sv, a 10.2477% baseline
reduction. Norm is `0.28205` and scaled cost `0.0397771`; all eleven physical and
budget checks pass. The first trial and witness take 103.6 and 97.2 guarded
seconds respectively, with no new adjoint. This establishes feasibility for the
tested positive-diffusion TKE model; it is neither a completed optimizer step nor
a minimum-cost/KKT certificate. The original solver retains its starts and can
reuse its exact first ordinary trial when continuing.

### Statistical observation ensemble completion

The [original ensemble](../../benchmarks/results/optimization-continuation/statistics-observation-ensemble-completion/result.json)
now completes all 64 posterior climates and twenty-one original checks. Twenty
checks pass. Empirical future-transport variance `1.8733990e-7` lies inside the
unchanged `[1.2411946e-7, 2.5092371e-7]` confidence interval. The 20% information
target remains the sole failed check, consistent with the existing 17.53%
all-candidate information bound.

A zero-ocean reconstruction recovers the entire greedy variance history and all
seeded controls exactly. Archived-source replay of the first retained climate
reproduces every statistic bit for bit after restoring its recorded event
thresholds. The successful profile also supplies the first missing climate.
Completion reuses those ten climates and runs only the remaining 54, taking
1952.7 guarded seconds at 1032 MiB. Original source manifests, native extensions,
runtime versions, controls, phase seed, thresholds, burn-in and sampling windows
are retained. The [independent verifier](../../benchmarks/results/optimization-continuation/statistics-observation-ensemble-verification.json)
recomputes selection, covariance, seeded controls, empirical variance and its
original confidence interval, preserves all twenty original checks, and rejects
35 damaged copies. The terminal guard confirms successful worker completion;
the copied report retains its parent's stop metadata. This closes historical
basin execution while preserving the scientific failure. It does not establish
current-source, global-ocean or chaotic-statistics support.

The [current inventory](../../benchmarks/results/optimization-triage/assessment-initial-controls-and-statistical-ensemble.json)
records eighteen passing cells, twelve completed scientific failures, one
incomplete ten-year case and four unverified geometry cases. M1 remains seven
passes, two completed failures and one incomplete case; M2 remains fourteen
completed programs, seven passing and seven with scientific failures. The
recorded guarded-worker ledger totals 65.75 hours and excludes the live
initial-heat scale audit. It is not project elapsed time or a utilization,
energy or monetary-cost measurement.

### Full-response and ten-year physical validation

The [full-response expanding-map benchmark](chaotic-response-feasibility.md)
resolves analytic derivatives `-0.5` and `-1` that bounded shadowing omits.
Density grids at 64, 128 and 256 points and independent tangent/adjoint solves
agree with analytic formulas. Eight independent forward comparisons use two
parameter scales and two sampling budgets, retaining nonlinear finite-step
bias separately from sampling uncertainty. All forty checks pass in 8.6 guarded
seconds; ten focused regressions pass. A separate saved-data verifier confirms
all finer-scale infinitesimal responses within three standard errors at both
budgets. No ocean step or estimator adoption is involved.

The initial-heat original scale audit now passes all five checks in 1401.4
guarded seconds at 1178 MiB. All nine original scales remain. Unlike the forcing
family, this family resolves the derivative at `1e-5`, `3e-6` and `1e-6`, with
Taylor order 1.928; its additional fine scales need not run. Reuse those recorded
products in the initial-state optimizer rather than applying a global small-step
rule to every control family.

The [retained-state budget audit](../../benchmarks/results/optimization-continuation/public-tke-long-budget-validation.json)
uses the exact previously verified independent NumPy source reconstruction at
six saved states. All twelve TKE/EKE budgets close, including both accepted heat
points and the feasible AMOC witness. Maximum relative residual is `9.7e-14`;
no ocean integration is repeated. Negative TKE still occupies 63.8% of the
weighted baseline volume at day 3600.

The [matched current-source comparison](../../benchmarks/results/optimization-continuation/public-tke-ten-year-forward-comparison-current/result.json)
then adds one ordinary default-policy trajectory in 99.3 guarded seconds at
1449 MiB. Physical settings differ only by the diffusion flag, with matching
policy-specific preparation. At the ten-year endpoint, optional-policy heat and
AMOC differ by `-0.00490%` and `-0.11705%`; temperature's weighted RMS difference
is `0.00482` degrees and its wet maximum difference is `0.372` degrees. Both
policies' sampled turbulence budgets close and both retain negative TKE over
about 64% of weighted volume. The option does not establish full TKE positivity,
total ocean energy closure or physical-policy acceptance.

The [updated evidence index](../../benchmarks/results/optimization-triage/assessment-initial-audit-full-response-and-physical-budgets.json)
retains eighteen passing cells, twelve completed scientific failures, one
incomplete ten-year case and four unverified geometry cases. Guarded-worker
elapsed time totals 66.17 hours and excludes the live initial-state optimization.
That original eight-step program now uses its verified zero-point cache and
necessary public two-column Jacobians, retaining all final gradient diagnostics.
Its first ordinary trial increases terminal heat by `8.91052948`; the next
Jacobian remains live. These stages do not change the M1/M2 case tally.

### Adjusted GPU diagnostics

The public native adjusted GPU fixture now passes ordinary and JIT diagnostics
without manual priming or a timestep override. All five diagnostic context
entries retain `cuda:0`; the root residual is `1.95e-14`, dominant radius is
`0.8`, pair residual is `2.45e-15`, and sensitivity residual is `4.73e-9`.
The [public verification](../../benchmarks/results/optimization-continuation/gpu-adjusted-diagnostics-public-current.json)
takes 14.4 guarded seconds at 1174 MiB. Concrete GPU solves execute outside host
callbacks, while traced diagnostics restore the captured model device. Earlier
cold compilation timeouts and the primed CPU-placement failure remain preserved.
The one-step execution pilot was not adopted. Current CPU dispatch passes its
fourteen focused tests; the earlier sixteen-node native suite has separate
source-bound completion after its last node hit an accumulated-memory cap.
These are fixture and dispatch results, not annual/global GPU or cold implicit
AD acceptance.

### Initial-state optimization and geometry rollout conditioning

The original initial-state heat optimization completes under its unchanged
stopping rule. After one accepted update, all seven prescribed backtracking
trials fail to improve terminal heat. Gain is `8.91052948`, while the final
projected gradient norm `0.68531` excludes a minimum certificate. Its necessary
two-column Jacobian and complete ordinary trajectories cost 1164.9 guarded
seconds at 1644 MiB. A single additional `1e-8` pair then resolves the selected
point's second finite-difference match. Both numerical gates pass in the
[continuation](../../benchmarks/results/optimization-continuation/public-tke-initial-selected-point-finer/result.json),
which costs 177.9 guarded seconds at 1283 MiB and retains all four earlier scales.

The [cached search verification](../../benchmarks/results/optimization-continuation/initial-heat-optimization-verification-current.json)
replays every original trial, acceptance decision and final diagnostic without
an ocean step. The first exact CPU replay fails because a GPU-normalized control
differs by `3.1e-17`. Its producer and guard log remain preserved. The successor
requires one unique cached control within `1e-14`, while all scientific gates
retain their original tolerances. It checks all nine stage checks, Jacobian
entries, complete endpoint hashes, source archives and selected-point scale
calculations. Forty triage regressions pass. The original constrained solver is
running with its verified zero-point gradient and cached first ordinary trial.
The six remaining forcing-heat iterations and physical-policy validation remain.

The archived thirty-day geometry error still has no two-scale plateau. The
last three scalar probes retain one match at `3e-10`, with both neighboring
scales failed. No objective derivative or fit was repeated. An all-floating-field
initial-map audit adds 31.1 guarded seconds at 5412 MiB. Coarse fields pass two
scales; fine `L_rossby` passes at `1e-5` but misses at `1e-7`. Both maps' prognostic
fields pass these scales. Preserve the narrower earlier audit, which omitted
that diagnostic.

The [native rollout frontier](../../benchmarks/results/optimization-continuation/geometry-trajectory-rollout-frontier/result.json)
advances complete geometry tangents and ordinary pairs only until an early
field gate fails. Coarse day four fails in TKE and its history at `1e-5`, while
`1e-7` passes. Fine day one fails in temperature, salinity, TKE and EKE at
`1e-5`, while `1e-7` passes. The worker costs 163.4 guarded seconds and peaks at
8947 MiB. Twelve complete endpoint states and tangents are retained. The
[independent reconstruction](../../benchmarks/results/optimization-continuation/geometry-rollout-frontier-verification.json)
recomputes all recorded endpoint field tests, with six coarse and one fine
active TKE sign crossings at `1e-5`, and none at `1e-7`. It adds no ocean calls.
Endpoint evidence does not distinguish newly generated errors from incoming
ones or establish a unique mechanism for the thirty-day scalar failure.
Grid/depth optimization remains behind that numerical gate.

The finite geometry archive also precedes the current pressure fallback's
physical-residual selection. The current default TKE path has a new, disabled
policy branch; the pressure selection can affect a large tangent right-hand
side. A fresh original nine-scale fitted-grid audit is queued on current
sources, with unchanged tolerances and no optimizer. The archived failures
remain measurements of their recorded versions.

The public current-source `geometry_statistics` study now stops before setup
with `NotImplementedError: Statistical geometry requires a declared, validated
invariant_periodic method`. Its
[report](../../benchmarks/results/optimization-continuation/geometry-statistics-current/result.json)
retains the declared global/default configuration and source snapshot. Native
basin periodic fixtures do not resolve this global estimator blocker. The
[updated audit](../../benchmarks/results/optimization-triage/assessment-initial-completion-geometry-frontier-and-statistical-gate.json)
retains the case tally, includes the new staged evidence, and excludes the live
constrained worker from completed-worker cost accounting.

### Annual geometry references and stability arithmetic

The annual positive-control work exposes a cancellation defect in the stability
operator. Reconstructing `A v` as `v - (v - A v)` erases small annual multipliers.
The production diagnostic now calls the existing native map product directly,
including separate real and imaginary products for complex vectors. The
[independent arithmetic verification](../../benchmarks/results/optimization-continuation/stability-direct-map-verification.json)
binds the old source archive and the corrected source. Four real/complex examples
with two and four coordinates recover their `1e-30` multipliers. The old dense
path loses precision and the old Arnoldi path fails. Only the stability routine
differs in that module; state, sensitivity and residual gates are unchanged.
All 28 [core regressions](../../benchmarks/results/optimization-continuation/stability-direct-map-regressions-current.json)
and three [public native dispatch checks](../../benchmarks/results/optimization-continuation/stability-direct-map-native-current.json)
pass, retaining invalid-eigenpair rejection.

The first annual native fixture has a separate failure: nonzero annual-map
tangents become nonfinite although its primal root residual is zero. The
[diagnostic](../../benchmarks/results/optimization-continuation/annual-geometry-native-product-diagnostic.json)
retains 816 nonfinite coordinates in each of two nonzero products and an exact
zero product for the zero direction. Increasing the timestep without changing
the short fixture's explicit diffusion gives a coarse horizontal factor of
5.4. Those inputs and both failed spectrum attempts remain preserved.

The annual positive control instead retains the short fixture's horizontal and
Coriolis timestep factors. It uses a 360-day forcing year, 360 coarse and 720
fine native steps, twelve matched phases and a five-day tracer relaxation.
Its first run hits a 3500-MiB process cap. Releasing completed JAX caches between
derivative stages and using a 4500-MiB cap permits the
[complete annual verification](../../benchmarks/results/optimization-continuation/adjusted-geometry-annual-progress-preflight.json).
Both seasonal and invariant-periodic statistical cases pass implicit JVP/VJP,
two original-tolerance finite differences, JIT and the independent seeded
statistical forward climates. The guarded run costs 1163.9 seconds at 4221 MiB
peak. This verifies the declared damped native fixture; it does not complete a
global geometry matrix cell.

The global constrained solver records three new adjoints, with exact ordinary
endpoint replay. Its restoration shortfall reaches `0.00022319` Sv at norm
`0.27525338`, inside its unchanged restoration tolerance but outside the final
target gate. The cost-start gradient changes sharply from the preceding nearby
point. Eight complete forward pairs retain only one directional match at the
original finite-difference tolerance. Independent streamed native tangent and
adjoint agree to relative `2.12e-7`, with exact ordinary endpoint replay. The
[field audit](../../benchmarks/results/optimization-continuation/constraint-cost-start-field-verification.json)
shows a finite-difference error floor at the smallest scales and no endpoint TKE
sign crossings. The [observation audit](../../benchmarks/results/optimization-continuation/constraint-cost-start-observation-precision.json)
subtracts fields before an extended-precision linear reduction and still retains
only one match. Preserve this unresolved conditioning evidence without treating
it as an original zero-point acceptance failure.

The original process was terminated after its recorded scheduling pause. A
[cache-only replay](../../benchmarks/results/optimization-continuation/constraint-prefix-replay.json)
reproduces every original progress entry and its interrupted next control
exactly. The successor reuses the three adjoints and completed ordinary trials
and completes the original solver's own stopping rule after sixteen cost
iterations and sixteen new adjoints. It takes 13275.5 guarded seconds at
7484 MiB. The returned norm is `0.27524825`, with target slack `5.99e-6` Sv.
Target, complementarity, independent ordinary endpoint and all budget checks
pass. Stationarity is the sole failed check, at `0.0078913` against `0.001`.
The [completed replay](../../benchmarks/results/optimization-continuation/constraint-completed-replay.json)
matches every progress entry, final control, evaluation count and KKT diagnostic
using cached evaluations in 2.4 guarded seconds, without ocean steps. Preserve
the stationarity failure and separate cost-start derivative limitation. No
minimum or complete perturbation case is claimed.

### Global adjusted-geometry execution limits

The original global equilibrium and seasonal CPU programs both reach their
1200-second caps. Equilibrium performs 1675 native products without completing
the first Newton solve. Its last full-state residual is `19.8830`. Seasonal
adjustment completes four warmup years and its first baseline map, with residual
`10.0360`, but no complete annual product returns before the cap. These measured
execution limits establish neither a root nor nonexistence of one.

The [GPU saved-state experiment](../../benchmarks/results/optimization-continuation/global-seasonal-saved-product-gpu-current/result.json)
restores the exact seasonal inputs and warm state, avoiding four repeated years.
The first normalized Newton direction yields a finite full annual product in
110.0 guarded seconds at 2723 MiB. Construction takes 4.09 seconds, the cold
first native step 46.24 seconds, and later steps about 0.073 seconds. The final
packed product maximum is `110169.7`; the primal map differs from the CPU result
by relative `1.89e-8`. Large amplification alone does not establish a dominant
eigenvalue or invalidate an implicit response at an uncomputed root.

The [saved-field partition](../../benchmarks/results/optimization-continuation/global-seasonal-residual-fields.json)
reconstructs native packing independently for every field except the
connected-basin pressure gauge. EKE supplies the largest scaled annual residual,
`10.03595`, corresponding to `0.01004 m²/s²`. Temperature and salinity change by
up to `2.8178 °C` and `0.7155 psu` between the fourth and fifth annual states.
The normalized first Newton direction produces a full product norm `567199`;
EKE also supplies its largest coordinate. This is evidence of unresolved
physical-field preparation, not a pressure-gauge artifact or a spectral-radius
certificate. An ordinary GPU preparation through at most twenty years is queued
before further global root work. It keeps the original annual map and residual
threshold and introduces no derivative solve.

The [metadata-only storage calculation](../../benchmarks/results/optimization-continuation/global-adjustment-storage-preflight.json)
counts 2,332,800 coarse and 18,619,200 fine state coordinates. An uncompressed
121-vector fine GMRES basis would occupy 16.79 GiB against 15.04 GiB physical
RAM. This bound does not demonstrate an actual fine-grid OOM or exclude early
convergence or a reduced-memory method. Saved native masks identify 1,204,607
active coarse coordinates, a 48.36% reduction. The
[native support certificate](../../benchmarks/results/optimization-continuation/native-dry-coordinate-certificate-verified.json)
checks every omitted construction column on a small closed/open partial-cell
fixture, plus complete four-step products and transpose products. All 312 omitted
columns and both geometries pass in 46.6 guarded seconds at 2176 MiB. No reduced
solver is accepted on these support checks alone.

### Wet-coordinate Krylov storage

The native partial-cell response now supplies an input-dependent wet support
to `ImplicitResponse`. Pack and unpack already zero both sides of the dry state
Jacobian. GMRES and polynomial fallback therefore store active coordinates and
solve the dry identity block exactly, including nonzero dry right-hand sides.
Every solve retains its independent residual on the complete native equation.
The built-in Arnoldi method uses the same reduced coordinates and restores full
eigenvectors for the original residual check. Omitted eigenvalues are zero under
the mask contract. External eigensolvers retain the full-operator interface.

The [current native comparison](../../benchmarks/results/optimization-continuation/native-wet-krylov-current.json)
checks four-step closed and opened geometries with 735/777 active coordinates
out of 912. Full and reduced forward/transpose solves agree with their prescribed
solutions. Full residuals pass `1e-5`, and both methods recover matching stability
radii with original-map eigenpair residuals. It costs 44.4 guarded seconds at
1848 MiB and retains a current source archive. The earlier 47.6-second comparison
is preserved separately. All 34 [core/new-wet regressions](../../benchmarks/results/optimization-continuation/wet-krylov-regressions-current.json)
pass, including input-dependent support, tiny sensitivity units, polynomial
fallback and invalid-projection rejection. Three [public dispatch checks](../../benchmarks/results/optimization-continuation/wet-krylov-public-native-current.json)
pass. Their tested production ASTs match current sources after formatting.

The global equilibrium GPU program is queued after the constrained stage and
before the remaining heat iterations.
It retains the original root and sensitivity tolerances and will check an exact
zero native dry product before the first reduced Newton solve. No global root,
stability spectrum or fine-grid memory result is accepted yet. The earlier
uncompressed-basis capacity bound does not exclude this reduced implementation.

A complete initial-map storage preflight hits its 3500-MiB process cap after
39.9 seconds. The [geometry-only successor](../../benchmarks/results/optimization-continuation/global-wet-krylov-geometry-storage/result.json)
releases setup caches and executes the native topology and partial-cell geometry
prefix, which determines support without remapping physical fields. It measures
9,720,256 active fine coordinates out of 18,619,200, giving an 8.76-GiB basis.
It costs 32.6 guarded seconds at 1745 MiB. The
[independent reconstruction](../../benchmarks/results/optimization-continuation/global-wet-storage-verification-current.json)
matches every mask in a preserved complete refined trajectory state, then uses
the saved baseline coarse depth on the same fixed refined grid to reproduce
the native fine-support count. It adds no model setup or ocean steps. The first
verification's full-module source comparison fails on the added, inactive
TKE-policy parser; the retained successor proves the remaining AST identical
and both configurations use the default policy. Neither count measures actual
Krylov memory residency, a complete initial remap, or fine-state convergence.

### Batched checkpoint-transfer measurements

The [isolated transfer pilot](../../benchmarks/results/optimization-continuation/checkpoint-bulk-transfer-pilot-gpu/result.json)
compares the current store with a two-assignment prototype that batches RAM
transfers across leaves. It uses complete 63,137,048-byte public carries, fresh
GPU copies, alternating order and bitwise roundtrips. Eight-slot median save
times are `0.3915` and `0.2749` seconds; restore times are `0.1309` and `0.1200`
seconds. The 1.32-fold transfer speedup is a component measurement.

The [native comparison](../../benchmarks/results/optimization-continuation/checkpoint-bulk-native-adjoint-gpu/result.json)
then runs eight alternating 120-day terminal-heat adjoints, with sixteen RAM
slots and the exact fixed 360-day prepared carry. Endpoints, complete physical
and parameter cotangents, control gradients and checkpoint statistics agree
bitwise. Median synchronized adjoint time, including the control pullback,
falls from `21.4033` to `18.7183` seconds, a 12.54% reduction. This worker takes
204.0 guarded seconds at 3713 MiB. The measured performance scope is 120 days;
the ten-year saving remains a projection. Production now uses those two transfer
assignments. The [verification](../../benchmarks/results/optimization-continuation/checkpoint-bulk-production-verification-focused/result.json)
matches the complete production class to the native prototype and proves that
the remaining module AST is unchanged. Twenty-five focused CPU storage/replay
regressions pass. An earlier full CPU module attempt reaches the host reserve
without a failed assertion; its two ocean-physics tests are outside the focused
run. The eight paired native GPU ocean adjoints supply the native parity check.
The required ten-year heat continuation explicitly binds this proof before
reusing completed work.

### Current global numerical gates

The [current-source thirty-day grid audit](../../benchmarks/results/optimization-continuation/geometry-trajectory-current-grid-audit-expanded-memory/result.json)
completes all nine original scales and retains its failed plateau. AD gives
`102.0828567`; no scale matches. Taylor and the other three numerical checks
pass. Its guard records 1012.4 seconds and 8816 MiB. Preserve the preceding
9000-MiB stop as a separate resource attempt.

Ordinary annual preparation completes years six through twenty with 5400 new
steps in 186.9 guarded seconds at 1372 MiB. The final annual residual is
`3.7665`, including `0.9234 °C` temperature and `0.2428 psu` salinity changes.
These full-state differences do not constitute a stationarity test. The
[annual state-product audit](../../benchmarks/results/optimization-continuation/global-seasonal-prepared-product-audit-gpu/result.json)
then retains a finite tangent of norm `1.916e30`, with all fields failing the
three paired scales. It costs 194.2 guarded seconds at 2255 MiB. The
[input-rounding survey](../../benchmarks/results/optimization-continuation/annual-product-input-resolution.json)
adds no ocean calls: the `5.30e-26` input step predicting a unit relative output
change leaves every float64 coordinate unchanged. This is conditioning evidence
at the saved state, not a spectral estimate or proof that no periodic state exists.

The reduced global equilibrium GPU run completes one original 4800-product
GMRES attempt with `info=40` and native residual `0.11424`, above its `0.1`
Newton-admission threshold. Forward relaxation lowers the full-state residual
from `19.8830` to `13.8350`. The second solve is incomplete at the 1800-second
cap after 8350 total products, with 3946 MiB peak. Completed linear data and
the latest state are retained for further diagnosis. No root or spectrum passes.
The [saved-state one-day product audit](../../benchmarks/results/optimization-continuation/global-equilibrium-saved-product-audit-gpu/result.json)
then matches all three paired full-field scales at that unresolved Newton state
in 63.9 guarded seconds at 1934 MiB. This verifies the local product there,
without resolving GMRES or validating the separate twentieth-year annual map.

The first refined checkpoint reverse reaches a CUDA allocator failure requesting
`5.81 GiB`. Its guarded host peak is 5154 MiB. A fresh default allocator probe
reports about `8.7 GiB`; this does not exclude execution within physical VRAM.
The [process-local `0.90` allocation](../../benchmarks/results/optimization-continuation/global-fine-checkpoint-vjp-gpu-expanded-allocator/result.json)
then completes the actual fine native one-step reverse in 61.1 guarded seconds
at 3456 MiB host peak. All 125 floating physical cotangents and both parameter
gradients are finite. The saved pullback is reused by an
[independent directional audit](../../benchmarks/results/optimization-continuation/global-fine-checkpoint-pullback-audit-gpu/result.json)
with a physically consistent geometry tangent and relative `K_iso_0` and `c_k`
directions. All nine primal, transpose and two-scale finite-difference checks
pass in 89.1 guarded seconds at 3155 MiB. This clears the one-step execution
and tested directional gates, without completing a thirty-day geometry case,
global adjustment, or all Jacobian entries. Production allocation defaults
remain unchanged. The adaptive serial queue waits for host-memory headroom
and an idle CUDA compute queue without interrupting unrelated CI jobs.

## Native GPU repeatability and remaining global gates

The [current source comparison](../../benchmarks/results/optimization-continuation/current-global-source-compatibility.json)
binds 131 numerical and driver files to the saved global experiment. Its scope
requires float64, SciPy-JAX pressure solves, native non-PyOM compatibility mode
and serial execution. It excludes the changed PETSc implementation and verifies
the two checkpoint-transfer assignments separately. It does not establish
compatibility for other solvers or runtime modes.

The annual observation [extended scale verification](../../benchmarks/results/optimization-continuation/observation-profile-scale-verification.json)
reconstructs nine saved forward-difference scales. All twelve T/S profile groups
match the saved directional derivative at `3e-7` and `1e-7`; none of the seven
larger scales matches every group. The original `1e-3` update replays bitwise and
retains its failed check. Remainder orders do not establish a clean Taylor
plateau. This forward-only diagnosis accepts neither a full Jacobian nor a
completed case; the original nonlinear transport-variance check already passed.

Ordinary uninstrumented native annual maps from identical saved inputs differ
by up to `0.03375` in packed scaled coordinates. A shorter probe detects
one-step differences of `5.95e-14`. The process-local
`--xla_gpu_deterministic_ops=true` variant instead gives bitwise-identical
one-step and annual repeats across all sixteen packed fields. Independent
[array verification](../../benchmarks/results/optimization-continuation/gpu-determinism-verification.json)
also checks close one-step parity between variants. This is a measured execution
variant, without a production default change or annual derivative acceptance.

[Monthly sampling](../../benchmarks/results/optimization-continuation/global-seasonal-monthly-deterministic-gpu/result.json)
on that variant passes the strict first-endpoint comparison and completes
10,800 ordinary steps through years 21–50. All three half-window drift screens
fail: heat changes by `10.7121` observation units, ACC by `-7.64391 Sv` and AMOC
by `0.266881 Sv`, approximately six conditional block standard errors each.
An independent saved-array verification reproduces these failures. The tested
window does not support a stationary claim; later stationarity and a full
statistical response remain unresolved.

Four further polynomial corrections under deterministic execution retain a
passing local full-field product audit, but worsen the native linear residual
from `0.10745` to `0.11307`–`0.11621`. None clears the original `0.1`
Newton-admission gate. No Newton step, global root, stability result or
implicit sensitivity is accepted by that experiment.

The [steady-map preparation](../../benchmarks/results/optimization-continuation/global-equilibrium-forward-preparation-deterministic-gpu/result.json)
then performs 3,600 additional applications of the original phase-reset one-day
map from the last saved global linear state, with two initial evaluations for
repeatability and residual measurement. This is fixed-phase equilibrium
relaxation, not a seasonal ten-year trajectory. First-map replay is bitwise.
The sampled residuals are `13.8350` initially, `1.10727` at 128 maps, `0.524655`
at 720, `2.02685` at 1,440 and `0.418631` at 3,600. Root acceptance requires a
residual below `1e-12`, one tenth of the `1e-11` tolerance parameter, and remains
failed. The preparation report labels the tolerance parameter as its gate;
the correction leaves its failure classification unchanged. EKE has the largest
final scaled residual;
salt, TKE and other fields also retain substantial one-day changes.

The [independent reconstruction](../../benchmarks/results/optimization-continuation/equilibrium-forward-preparation-verification.json)
checks all sixteen field residuals and identical inputs across eleven saved
checkpoints, binds source snapshots and parents, and confirms the failed state
gate without new ocean steps. The final packed prognostic histories contain
28,156 negative TKE coordinates, with minimum `-0.0154155`; this includes all
packed history slots rather than only the current time slot. EKE histories are
nonnegative there. The preparation costs 271.9 guarded seconds at 1736 MiB
host peak, and the independent verification costs 2.81 guarded seconds. Neither
forward relaxation nor this diagnostic adopts a physical remedy, accepts a
root, or proves that another solve cannot converge.

The [prepared-state linear comparison](../../benchmarks/results/optimization-continuation/global-equilibrium-prepared-linear-gpu/result.json)
replays the final native map bitwise and passes its one-day product audit in
all sixteen fields at `1e-4` and `1e-5`. Two trials start from zero, each with
a 120-product Krylov budget: the native equation reaches residual `0.117523`
and the fourth-degree polynomial equation reaches native residual `0.152919`.
Both fail the original `<0.1` Newton-admission gate, so neither tries a Newton
line search. Including audits and residual evaluations, the run uses 255 native
products and costs 92.2 guarded seconds at 3356 MiB host peak. No larger solve
budget or production preconditioner is evaluated at this state.

An [independent saved-product verification](../../benchmarks/results/optimization-continuation/prepared-linear-verification.json)
reconstructs both native residuals and checks the field-audit arithmetic. It
also reads the archived production solver AST: convergence requires strict
residual `<0.1*tolerance`, hence `<1e-12` for the recorded `1e-11` tolerance
parameter. The earlier preparation report labels the parameter as its state
gate; the saved candidate fails both thresholds. Preserve that measured report
and its failure while using the actual solver acceptance threshold in further
work. This verification executes no new ocean steps.

## Localization of the fitted trajectory grid derivative failure

The original thirty-day grid-objective derivative failure remains unchanged.
A [coarse input-topology audit](../../benchmarks/results/optimization-continuation/geometry-grid-control-topology-verified/result.json)
constructs both sides of all nine original perturbation scales. Every native
construction succeeds; wet masks, bottom indices and the zero/one sets of
partial-cell fractions match the fitted baseline. It costs 53.6 guarded
seconds at 1450 MiB host peak without an ocean step. Preserve the earlier
Boolean-comparison error as a failed diagnostic attempt with no samples.

The [initial control-map JVP audit](../../benchmarks/results/optimization-continuation/geometry-grid-initial-product/result.json)
then matches paired differences at `0.01` and `0.003` in all 22 groups:
sixteen packed prognostic fields, five geometry groups and observations.
It stops after those two matches under its declared per-group tolerance
`2e-3*norm+1e-8`, costing 42.8 guarded seconds at 1861 MiB host peak. An
[independent reconstruction](../../benchmarks/results/optimization-continuation/geometry-initial-product-verification.json)
verifies every group from saved tangent and paired-primal arrays without
new ocean work. This does not establish the integrated error derivative.

A [saved-array refined-bottom survey](../../benchmarks/results/optimization-continuation/geometry-refined-bottom-survey.json)
also finds unchanged initial fine bottom indices at those two scales. The
closest wet depth is about `2.14 m` from a fixed fine face. A native
one-dimensional grid check reproduces all thirty reconstructed widths and
faces bitwise; the survey does not execute a three-dimensional fine setup.
Together these checks narrow the next diagnosis toward refined initial
reconstruction, integration and endpoint comparison, without clearing the
original gate or excluding other branch effects.

The [refined initial-state JVP](../../benchmarks/results/optimization-continuation/geometry-refined-initial-product-gpu/result.json)
completes and saves all 125 floating fields. Its first process stops at the
2700-MiB host cap, with 2742 MiB sampled peak, before recording a finite
difference. A [forward-only continuation](../../benchmarks/results/optimization-continuation/geometry-refined-initial-product-resume-gpu/result.json)
replays all 125 primal fields bitwise, forbids new AD and evaluates the nine
original scales. It costs 105.8 guarded seconds at 2545 MiB host peak. No ocean
step is executed. The initial memory cap is not a physical-VRAM exclusion.

All fields agree at `1e-5`, but no second all-field scale passes. The other
123 fields pass at every tested scale; `Prandtlnumber` fails the six largest,
and `L_rossby` fails eight. An [independent array reconstruction](../../benchmarks/results/optimization-continuation/refined-initial-product-verification.json)
verifies every comparison without adopting the failed two-scale gate. A
[diagnostic analysis](../../benchmarks/results/optimization-continuation/refined-initial-diagnostic-analysis.json)
reconstructs the clipped Prandtl law and attributes 95.7%–100% of the squared
Rossby-radius secant discrepancy to columns with stratification sign changes.
At the three smallest scales, four fine columns switch signs; the worst
column has positive baseline stratification as small as `3.65e-19`.

These diagnostic discrepancies do not establish the cause of the thirty-day
objective failure. Paired initial `kappaH`, `K_gm` and `eke_len` are bitwise
equal, and their tangents vanish at every tested scale. Native timestep code
recomputes both failing diagnostics before dynamics. The original integrated
objective and its numerical gates therefore still require direct validation.

The [deterministic GPU thirty-day audit](../../benchmarks/results/optimization-continuation/geometry-trajectory-grid-audit-deterministic-gpu/result.json)
then re-evaluates the original fitted grid objective. Two fresh ordinary
evaluations give exactly the same scalar `6.435842989152735`. The complete
forward/transpose control-space derivative prefix passes, with derivative
`102.08273935`, close to the CPU measurement `102.08285671`. Its first six
paired finite differences miss the original tolerance. The available-memory
reserve stops this process at 429.8 guarded seconds, with 3667 MiB peak host
memory; it does not finish the original nine-scale audit. Its completed
derivative and paired values are retained for forward-only continuation.

The [continued finite-difference sweep](../../benchmarks/results/optimization-continuation/geometry-grid-gpu-finer-window/result.json)
replays the canonical scalar exactly and finishes the three remaining original
pairs without new AD. All nine original scales miss tolerance. It then tests
the first two of five predeclared scales around the archived CPU's sole
fine-scale match. At `4e-10` the derivative is `101.94564637`; at `3e-10` it is
`102.03482059`, both within the unchanged `2e-3` relative plus `1e-8` absolute
tolerance of AD `102.08273935`. Their one-sided remainders meet the original
unresolved floor, so the declared two-consecutive-match stopping rule fires.
This resolves a narrow numerical interval, without establishing a clean
second-order Taylor plateau. The continuation costs 135.7 guarded seconds
at 2502 MiB host peak.

An [independent reconstruction](../../benchmarks/results/optimization-continuation/geometry-gpu-grid-audit-verification.json)
keeps the failed nine-scale gate separate from this supplementary interval.
The [configured gate replay](../../benchmarks/results/optimization-continuation/geometry-gpu-configured-gate-replay.json)
then executes the unchanged `gradient_checks` routine against all eleven
preserved pairs and its three measured AD checks. All five checks pass when
the explicit additional scales are `(4e-10, 3e-10)`. It performs no new ocean
or AD evaluation and accepts neither a CPU case nor a complete geometry case.

A [fresh complete trajectory program](../../benchmarks/results/optimization-continuation/geometry-trajectory-deterministic-gpu-complete/execution.json)
declares that GPU configuration and the two additional gradient scales. Its
inverse fit, held-out tests, refined reference, discrete realization and
grid/depth optimizations are recomputed rather than composed from earlier
case prefixes. The fitted-point probe alone does not establish those stages.

The four-slot fresh execution stops at the 4000-MiB host cap after 170.3
guarded seconds, with 4155 MiB sampled peak. Only its response-window and
finite-response checks are complete; it has not completed the initial inverse
adjoint audit. Preserve the terminal guard rather than treating its last
`running` report as a live job. A separate one-slot execution retains the same
physical, inverse and design program, adds observation-only adjoint call
boundaries, and uses the same host cap and available-memory reserve. Changing
checkpoint storage does not resolve or relax a numerical acceptance gate.

The one-slot execution also stops at that host cap, after 157.7 guarded
seconds with 4083 MiB sampled peak. Its trace locates the stop inside the
first ten-step checkpoint adjoint, starting at about 1299 MiB RSS after the
observation pullback. No additional scientific check completes. A separate
ten-step coarse adjoint probe uses the same native global geometry after
twenty ordinary steps and requests one compiler thread. It isolates this
resource question without another inverse fit or a relaxed numerical gate.

The [isolated adjoint](../../benchmarks/results/optimization-continuation/geometry-coarse-adjoint-serial-compile-gpu/result.json)
completes with `--xla_gpu_force_compilation_parallelism=1`: 224.6 guarded
seconds and 2835 MiB sampled host peak. All 124 floating physical cotangents
and both parameter gradients are finite. Its seed is a nonzero temperature
cotangent, not the full inverse objective, so this is neither a matched memory
comparison nor a derivative-accuracy certificate. The compiler flag is
documented in [OpenXLA's flag definitions](https://raw.githubusercontent.com/openxla/xla/main/xla/debug_options_flags.cc)
and accepted by the installed runtime.

A fresh full original trajectory execution declares that compiler setting
alongside deterministic GPU operations, one RAM checkpoint and the two
additional grid scales. It retains all inverse, response, refined-reference,
realization, grid/depth design and numerical gates. The isolated successful
adjoint does not complete those stages.

## Initial geometry inverse transpose failure

The [single-thread-compiler full case](../../benchmarks/results/optimization-continuation/geometry-trajectory-deterministic-gpu-serial-compile/result.json)
clears the resource obstacle, ending after 292.3 guarded seconds at 2967 MiB
host peak. It stops at the initial inverse transpose gate: native JVP
`-2.5194621897901315` versus adjoint contraction `-2.5229610866411996`, outside
the unchanged `rtol=1e-5`, `atol=1e-9`. Its finite-difference plateau and Taylor
checks pass under their own tolerances; they do not excuse this failed gate.
Only seven checks complete, so neither the inverse fit nor subsequent design
stages are accepted. The earlier fitted-point grid audit retains its separate
scope.

A [targeted native-window replay](../../benchmarks/results/optimization-continuation/geometry-inverse-transpose-localization-gpu/result.json)
reproduces both directional values exactly without another inverse fit or
finite-difference sweep. All 124 floating checkpoint endpoint fields match
ordinary integration bitwise in each of the three ten-step windows. Saved
extended-precision contractions agree through the initial control pullback
within `1.33e-15`, but each native dynamics window fails its transpose test.
Their discrepancies sum to `-0.003498896851068745`, accounting for the full
loss gap within `1e-12`. This localization costs 162.6 guarded seconds at
3082 MiB host peak; the contraction reconstruction costs 1.81 guarded seconds.

The [evidence check](../../benchmarks/results/optimization-continuation/geometry-inverse-transpose-evidence.json)
binds those arrays, sources and terminal outcomes without new ocean work.
The discrepancy is localized to native timestep products, but no unique
primitive or numerical remedy is established. A prepared one-step comparison
of checkpoint, visible-primal and host pullbacks retains the original
tolerance. Resource admission requires 5000 MiB available RAM and no numerical
GPU job; only the identified small desktop-portal context is permitted.

## Isolated pressure coefficient checks

A [saved-geometry pressure reconstruction](../../benchmarks/results/optimization-continuation/geometry-pressure-operator-conditioning.json)
uses the source-bound NumPy assembly with partial-cell wet masks reconstructed
from positive fractions. Its 4,136-coordinate Jacobi-preconditioned operator
has an estimated one-norm condition lower bound of `1950.04`. Independent
sparse-LU primal and transpose relative residuals are below `1.1e-15`; the
random-RHS transpose contraction differs by `1.14e-13`. The calculation takes
0.60 guarded seconds at 70 MiB peak, with no ocean steps or AD products. The
estimate is not an upper error bound or a cause for the timestep discrepancy.

Three new four-coordinate nonsymmetric pressure regressions independently
check primal, coefficient/preconditioner JVP and boundary-value pullback
against dense solves of the linearized equation. Amplitudes `1`, `1e8` and
`1e-100` pass with outer JIT enabled and in staged eager execution. The
isolated [compiled run](../../benchmarks/results/optimization-continuation/geometry-pressure-coefficient-compiled-tests.json)
takes 9.24 guarded seconds at 828 MiB peak. The first combined compiled
attempt stops at the shared-memory reserve after the five existing tests pass;
the first eager attempt passes amplitude one before its 800-MiB cap stops it.
A separate run completes only the two remaining eager amplitudes.

The [source and outcome verification](../../benchmarks/results/optimization-continuation/geometry-pressure-isolation-verification.json)
preserves both resource stops and verifies all three compiled and staged eager
checks at the same test source. These checks do not exercise the native GPU
pressure call with its actual timestep right-hand side and cotangent. The
trajectory transpose failure and pending native one-step comparison remain.

## Native probe admission recovery

On October 26, the original admission session and its queue/child processes
are absent, with neither a native probe report nor a guard report. Its saved
`waiting_for_resources` status is stale. The
[recovery record](../../benchmarks/results/optimization-continuation/geometry-step-transpose-admission-recovery-oct26.json)
preserves that report and the missing-process observation. Package versions,
native extensions and 132 numerical/runtime source hashes still match the
localization evidence; the one-step producer is unchanged.

A new bounded [admission queue](../../benchmarks/results/optimization-continuation/geometry-step-transpose-admission-oct26.json)
runs independently of its launching terminal. Its 5000-MiB admission threshold,
1500-MiB reserve, 4000-MiB child cap, 600-second child limit and six-hour
admission limit are unchanged. The queue's process is confirmed live after
the launcher exits. Admission status alone is not evidence that the numerical
probe ran; inspect the process and native result before restarting it.

## GPU pressure products and native timestep primal

The three isolated coefficient, preconditioner and boundary regressions also
pass on `cuda:0` with JIT enabled and the failed trajectory's deterministic,
single-thread compiler flags. The first recorder attempt stops before testing
because of a pytest hook signature error. Its report is retained separately
from the corrected 21.2-second, 914-MiB run.

A [full-size pressure audit](../../benchmarks/results/optimization-continuation/geometry-native-pressure-transpose-gpu/result.json)
uses the saved initial geometry and its actual control direction. All seven
native operator diagonals match the independent NumPy assembly bitwise.
Sparse LU and a complex-step operator derivative independently validate its
primal, JVP and scalar adjoint. All eleven checks pass in 13.8 guarded seconds
at 951 MiB peak. The JVP, adjoint and independent contractions agree within
`9e-12`; this audit uses synthetic forcing and a synthetic cotangent.

An [ordinary native pressure capture](../../benchmarks/results/optimization-continuation/geometry-native-pressure-capture-gpu/result.json)
then preserves the actual first-step coefficients, forcing, boundary and raw
solution. All 124 floating endpoint fields replay bitwise with the callback.
The two ordinary steps cost 53.1 guarded seconds at 1365 MiB. A separate
[captured-problem audit](../../benchmarks/results/optimization-continuation/geometry-native-pressure-actual-problem-gpu/result.json)
replays that pressure solution bitwise and passes five primal/product checks
against independent sparse solves. Its joint coefficient, preconditioner and
forcing directions and cotangent are synthetic. It costs 10.5 guarded seconds
at 918 MiB, with no ocean steps.

The [native one-step JVP](../../benchmarks/results/optimization-continuation/geometry-native-step-jvp-primal-gpu/result.json)
is separated from reverse compilation and releases initialization caches.
Its returned primal matches the ordinary timestep bitwise in all 124 floating
variables. The contraction against the saved first-window seed is
`-2.5353567590306003`. This takes 35.0 guarded seconds at 1587 MiB peak and
saves the physical tangent for independent reconstruction.

A standalone unchanged checkpoint reverse uses that measured JVP reference
but hits its 1800-MiB cap at 1832 MiB after 42.0 guarded seconds. No gradient
returns, so no one-step transpose gate passes or fails. The original full
trajectory discrepancy remains unresolved. The
[independent verification](../../benchmarks/results/optimization-continuation/geometry-gpu-pressure-jvp-verification.json)
binds all reports, sources and arrays, reconstructs the actual-pressure and
native-JVP contractions, and retains the recorder error and reverse resource
stop. These scoped passes do not establish correctness of the actual full
control tangent/adjoint pressure inputs, other days, or the complete timestep
reverse. The full three-mode probe retains its original resource admission.

## One-step native adjoint counterexample

The unchanged standalone checkpoint reverse completes under the original
4000-MiB ceiling and 1500-MiB available-memory reserve: 43.1 guarded seconds
at 1902 MiB peak. Its earlier 1800-MiB cap stop remains separate evidence.
The [completed reverse](../../benchmarks/results/optimization-continuation/geometry-native-step-checkpoint-reverse-reserve-gpu/result.json)
fails the original one-step transpose tolerance, `rtol=1e-5`, `atol=1e-9`:

| Product against the fixed recorded seed | Contraction |
| --- | ---: |
| Native JVP | -2.5353567590306003 |
| Native checkpoint adjoint | -2.5354200107695535 |
| Adjoint minus JVP | -0.00006325173895316283 |

Independent extended-precision reconstruction of the saved float64 tangent,
cotangent and gradient preserves that gap. The input contraction's absolute
product sum is about 15.86 times its magnitude. This supplies a one-step
counterexample at the original baseline geometry without another inverse fit.

An [ordinary finite-difference diagnostic](../../benchmarks/results/optimization-continuation/geometry-native-step-finite-difference-gpu/result.json)
uses the original four geometry controls and direction, with the fixed recorded
seed as a linear observation of the one-step carry. It forms paired field
differences in extended precision. The canonical primal replays bitwise, and
all five measured pairs retain identical coarse input topology. The predeclared
strict two-scale plateau supports JVP and excludes the adjoint: `-2.5353520830`
at `3e-4`, and `-2.5353551980` at `1e-4`. Their difference is below one quarter
of the unchanged strict tolerance. The diagnostic stops by its predeclared rule
after eleven ordinary steps, with no new AD: 65.1 guarded seconds at 1709 MiB.
This is a one-step control-ray result, not full-trajectory finite-difference or
Taylor acceptance.

The unmodified host-created VJP forward pass matches all 124 ordinary floating
fields bitwise, then its reverse compilation hits the 1800-MiB probe cap.
Releasing its forward caches lowers RSS from 1240 to 1113 MiB but still gives
no gradient within that cap. The visible-primal compiled reverse is terminal
at the actual available-memory reserve, peaking at 2172 MiB under a 4000-MiB
ceiling. Neither run supplies a completed reverse comparison.

The native neutral-coefficient map passes a separate tangent-aligned seed
test, with both reconstructed contractions equal to one. That covers its
tested initial state, preparation and seed. Stage-snapshot attempts retain
their metadata/launch errors and cap stops. A streamed stage callback fits
at 1745 MiB but fails the required native replay: primal `P_diss_iso` and `eke`
and tangent `eke` differ bitwise. Its retained EKE tangent change contributes
only `-4.74e-23` against this seed. Those snapshots are rejected for native
staged reverse diagnosis; their small projected change does not account for
the one-step counterexample.

The [one-step evidence verification](../../benchmarks/results/optimization-continuation/geometry-one-step-transpose-verification.json)
reconstructs both native products, the ordinary FD discrimination and the
neutral seed test, while preserving resource stops and rejected replay.
The full thirty-day inverse transpose remains failed, and no unique pressure,
TDMA, mixing or compiler cause is established.

## Pressure-solve accuracy experiment

A process-local pressure-solve observer passes a small compiled CPU smoke
test, including primal and transposed solves. Its attempted native checkpoint
reverse stops at the available-memory reserve after 169.6 guarded seconds,
peaking at 2177 MiB. No native solve records return. The prefix report's
`running` label is superseded by its terminal
[resource guard](../../benchmarks/results/optimization-continuation/geometry-native-pressure-reverse-observer-gpu-guard.json).
This attempt supplies no native residual attribution.

An [analytic regression](../../benchmarks/results/optimization-continuation/pressure-accuracy-regression/result.json)
uses the real pressure-solver wrapper with a deliberately inexact BiCGSTAB
return on a two-coordinate diagonal system and an exact fallback. The existing
physical gate accepts the solve, while the implicit JVP and VJP contractions
are `1e-4` and zero. Tightening only the relative BiCGSTAB admission from
`max(1e-8, 100*eps)` to `100*eps` restores the exact primal and both zero
products. The physical residual gate, requested iterative tolerances and
fallback are unchanged. This demonstrates a possible mechanism; it does not
identify the cause of the ocean timestep failure.

The first [native ordinary/JVP accuracy attempt](../../benchmarks/results/optimization-continuation/geometry-native-step-pressure-accuracy-jvp-gpu-guard.json)
stops at the same available-memory reserve after 85.3 guarded seconds,
peaking at 1930 MiB. It returns no comparison. The experiment changes only a
process-local method, preserves original source hashes, and records the
generated method and helper hashes explicitly. No production accuracy change
or geometry case is accepted from these tests.

Separating the evaluations permits the native forward checks to finish.
The [ordinary step](../../benchmarks/results/optimization-continuation/geometry-native-step-pressure-accuracy-ordinary-gpu/result.json)
takes 30.7 guarded seconds at 1254 MiB. All 124 floating fields are bitwise
identical to the original production timestep. The separate
[JVP](../../benchmarks/results/optimization-continuation/geometry-native-step-pressure-accuracy-jvp-split-gpu/result.json)
takes 99.0 guarded seconds at 2111 MiB. Its returned primal matches that
ordinary step, and all 124 floating tangents are bitwise unchanged, including
the contraction `-2.5353567590306003`.

The matching full checkpoint reverse stops at the available-memory reserve
after 67.1 seconds at 2101 MiB, with no gradient. A compiled variant returning
only per-field input contractions also stops at that reserve after 62.7 seconds
at 2055 MiB. Both retain the 4000-MiB ceiling and 1500-MiB reserve. The
[accuracy verification](../../benchmarks/results/optimization-continuation/geometry-pressure-accuracy-verification.json)
independently checks the sole method change, reconstructs native primal and
tangent parity from arrays, and preserves all reverse resource stops. Native
forward parity alone does not determine whether tighter solve admission
repairs the failed adjoint.

## Independent pressure oracle in the native timestep

A process-local sparse-LU oracle replaces only the iterative solve callbacks
inside the native implicit pressure primitive. The numerical operator,
coefficient derivatives and outer physical gate remain unchanged. Its
[nonsymmetric CPU smoke test](../../benchmarks/results/optimization-continuation/pressure-sparse-lu-smoke/result.json)
checks coefficient and forcing derivatives against an analytic dense solve,
including the transposed solve.

The [native ordinary/JVP run](../../benchmarks/results/optimization-continuation/geometry-native-step-pressure-lu-jvp-gpu/result.json)
completes in 100.7 guarded seconds at 1789 MiB. All 124 JVP primal fields
match its own ordinary step bitwise. Relative to the original iterative
pressure policy, five fields differ: `u`, `v`, `w`, `ssh` and `psi`. Its
contraction is `-2.535356759030636`, differing from the original JVP by
`-3.55e-14`. This counterfactual pressure policy is not adopted.

The run records the actual ordinary and physical-tangent pressure problems.
Independent reconstruction matches every original operator diagonal and the
ordinary right-hand side bitwise. Sparse residuals are `1.30e-15` for both
ordinary solves and `3.06e-16` for the tangent solve. This extends the earlier
synthetic-direction pressure evidence to the actual native physical tangent.
The matching checkpoint reverse stops before any solve executes, at the
available-memory reserve after 63.5 seconds and 2099 MiB. No transpose RHS
or gradient returns. The [oracle verification](../../benchmarks/results/optimization-continuation/geometry-pressure-lu-verification.json)
preserves that terminal stop and independently reconstructs the forward
pressure solves and physical JVP contraction. It establishes no failure cause
or remedy for the original adjoint.

One [serial admission queue](../../benchmarks/results/optimization-continuation/geometry-pressure-probes-admission-oct26.json)
now prioritizes the pressure-oracle reverse at 4000 MiB available host RAM,
followed by the original three-mode probe at its 5000-MiB threshold. Both
retain the 4000-MiB child ceiling and 1500-MiB reserve. The earlier idle
admission process was confirmed childless and terminated; its report and
the [handoff record](../../benchmarks/results/optimization-continuation/geometry-pressure-probes-admission-handoff-oct26.json)
remain preserved. Inspect the replacement process or terminal guards before
waiting or restarting. A waiting JSON alone does not establish a live job.

## Single-entry salinity adjoint counterexample

A [forward-only input decomposition](../../benchmarks/results/optimization-continuation/geometry-native-step-input-fields-gpu/result.json)
reuses the saved native checkpoint gradient and separates all 21 nonzero
initial-field tangents. Twenty-three JVPs reproduce the complete physical
tangent, return zero for a zero direction, and retain bitwise ordinary
primals. The field contractions sum to the full JVP within `1.38e-14`.
The salinity field contributes an adjoint-minus-JVP gap of `-6.59e-5`, larger
than the full discrepancy. This costs 38.9 guarded seconds at 1566 MiB,
with no new reverse product.

History and depth partitions followed by horizontal bisection isolate a
single salinity entry at `[87, 29, 4, 1]`: longitude 342 degrees, latitude
30 degrees, depth -2495 m. Every partition passes its independent additivity
check. The [corrected localization](../../benchmarks/results/optimization-continuation/geometry-native-step-salt-localization-unique-gpu/result.json)
reproduces all 45 original contractions exactly in 42.0 guarded seconds at
1534 MiB. The earlier run used one filename for both final leaf tangents;
its first leaf reference is invalid and remains rejected. Both corrected
leaf files have distinct names and verified hashes.

| Selected single-entry ray | Contraction |
| --- | ---: |
| Native JVP | -0.008040711191639016 |
| Saved native checkpoint gradient | -0.007911168135138893 |
| Ordinary FD, `3e-4` | -0.008040715916449183 |
| Ordinary FD, `1e-4` | -0.008040711717193151 |

This partial-input ray changes only that initial salinity entry by the
corresponding saved tangent amplitude, `-0.5646577595`. It does not reconstruct
the other geometry-control fields. The original `rtol=1e-5`, `atol=1e-9`
transpose gate fails by about 1.6%. An
[ordinary finite-difference sweep](../../benchmarks/results/optimization-continuation/geometry-native-step-salt-cell-finite-difference-gpu/result.json)
resolves a strict two-scale plateau supporting JVP and excluding the adjoint.
Eleven ordinary steps take 31.2 guarded seconds at 1498 MiB; no new AD is used.

An observation-only [post-momentum capture](../../benchmarks/results/optimization-continuation/geometry-native-post-momentum-capture-gpu/result.json)
preserves all 124 baseline endpoint fields bitwise and exactly reproduces
the saved plus/minus output differences at `1e-4`. All post-momentum variables
except salinity remain bitwise unchanged. The native salinity-field tangent
also has exactly zero velocity, sea-surface-height and pressure-solution
outputs. These measurements narrow the selected ray to the later dynamics;
they do not identify a unique failing primitive.

The [propagated-prefix/suffix experiment](../../benchmarks/results/optimization-continuation/geometry-native-thermo-suffix-propagated-salt-gpu/result.json)
splits the unchanged dynamics at thermodynamics. Its generated prefix and
suffix recombine to the original method AST. The prefix JVP returns the
captured state bitwise and has nonzero tangent only in salinity. Feeding that
actual tangent to the suffix reproduces all 124 original primal and selected
physical-tangent fields bitwise. A preceding attempt with hand-built zero
tangents fails the strict comparison in `dv_cor` and `forc_tke_surface`;
their native zero tangents include negative zeros. That failed gate remains
preserved. Actual prefix propagation restores the exact signs.

The suffix salinity reverse still stops at the shared-memory reserve after
110.5 guarded seconds at 2098 MiB, before returning a gradient. A complete
salinity-only reverse also stops at that reserve at 2054 MiB. Disabling
backend optimization preserves the measured forward products but does not
complete its reverse at the reserve. A setup profile measures only 26.8 MiB
of retained control-construction overhead; its snapshot attempt then fails
a diagnostics assumption and supplies no reusable initial-state snapshot.
These attempts do not establish a memory impossibility on another host.

The [single-entry verification](../../benchmarks/results/optimization-continuation/geometry-salt-cell-verification.json)
independently reconstructs saved products, field and spatial partitions,
finite-difference discrimination, and prefix/suffix fidelity. It rejects
the overwritten leaf reference and retains all failed gates.

A fresh [reverse-only suffix process](../../benchmarks/results/optimization-continuation/geometry-native-thermo-suffix-salt-reverse-released-gpu/result.json)
subsequently completes at 1935 MiB in 100.7 guarded seconds, with the same
4000-MiB ceiling and 1500-MiB reserve. It restores the exact forward-verified
post-momentum state and identical suffix source. Explicit heap controls use
`MALLOC_ARENA_MAX=2` and `MALLOC_TRIM_THRESHOLD_=65536`. Fresh-process
execution, these controls and improved shared memory are combined in this
run; their individual effects are not separated.

Its salinity reverse contraction is `-0.008040711191639016`, exactly matching
the native selected-entry JVP and the ordinary FD plateau. The original
full-step checkpoint contraction remains `-0.007911168135138893` and fails.
The [completed suffix verification](../../benchmarks/results/optimization-continuation/geometry-suffix-reverse-verification.json)
binds the forward factorization, saved gradient, original counterexample,
source lineage and unchanged gates. This shows an execution/factorization
distinction on the tested ray. It does not establish a unique compiler cause,
general suffix Jacobian or production remedy. The next investigation should
compare the full-step reverse's requested inputs, objective construction and
execution boundaries against this validated factorization. The original
thirty-day trajectory gate remains failed.

The [per-step rematerialization ablation](../../benchmarks/results/optimization-continuation/geometry-no-remat-verification.json)
uses the existing public `checkpoint=False` integrator option while retaining
host checkpoint replay. Its ordinary state, full physical tangent and selected
salinity tangent match the original measurements bitwise in all 124 fields.
The full native checkpoint reverse completes in 174.7 guarded seconds at
2138 MiB, but all 124 carry-gradient fields are also bitwise identical to
the original failing gradient. Both the physical-ray and selected-entry
transpose gates still fail. This option is not a remedy on the tested
configuration; no production policy is changed.

## Native reverse execution comparison and TKE adoption decision

The [backend execution reconstruction](../../benchmarks/results/optimization-continuation/geometry-backend-execution-verification.json)
independently reopens the newer completed records rather than repeating ocean
runs. Adding temperature to the passing salinity-plus-parameters reverse also
passes. More decisively, retaining only salinity from the full-input scalar
reverse gives the same salinity array as restricted differentiation. Requested
input activity is therefore insufficient to explain the discrepancy.

The fresh backend-optimization-level-zero checkpoint reverse returns full-state
contraction `-2.53535675903063`, versus native JVP `-2.5353567590306003`.
Reconstruction from saved arrays passes every one of the 21 original active-field
rays at the original `rtol=1e-5`, `atol=1e-9`. The selected salinity entry agrees
exactly with JVP and its ordinary two-scale FD plateau. All 124 native primal
and tangent fields are bitwise unchanged. Its full salinity gradient agrees
bitwise with the projected and restricted reverses. The original full-state
contraction remains failed at `-2.5354200107695535`.

This distinguishes compiled executions without proving a unique primitive,
compiler pass, or compiler bug. Unobserved reverse intermediates may differ even
when endpoint primals agree. No production change is adopted. The reconstruction
costs 1.10 wall seconds at 54 MiB RSS and no ocean steps. Its initial wrong report
filename fails before numerical work; that log remains preserved alongside the
corrected verification. The measured reverse it verifies costs 151.2 guarded
seconds at 2211 MiB. Triage now indexes these newer measurements and the new
verification; its 42 focused tests pass in 1.35 seconds.

The [next composition specification](../../benchmarks/results/optimization-continuation/geometry-backend-composition-experiment.json)
binds a runnable source for the original thirty-day inverse objective, its three
ten-step checkpoint windows, and all saved boundary primals/tangents. Only backend
optimization changes. All original physical and numerical criteria remain. The
original matching composition cost 162.6 guarded seconds at 3082 MiB; the new
budget is 600 seconds, 4000 MiB process memory and the unchanged 1500 MiB reserve,
with admission at 5000 MiB available host RAM. Source and evidence prerequisites
are checked before model execution. No inverse fit or complete geometry case is
included. The experiment is specified but has not been launched. Host inspection
finds no live numerical Python job or admission queue; approximately 1.6 GiB
available RAM is below admission. No waiting JSON is treated as a live process.

Relevant caller families are the full-state reverse inside
`CheckpointedIntegrator`, finite-response window adjoints, and the direct and
block full-state `OceanMap` reverses. This identifies paths needing configuration-
and objective-specific validation, not failures across every caller. Historical
annual, basin, periodic, kernel, and local-geometry checks keep their recorded
scope. One-step success does not settle the separate ten-year derivative or
annual finite-profile-update limitations.

A separate [saved-state energy reconstruction](../../benchmarks/results/optimization-continuation/tke-admissibility-reconstruction.json)
verifies the historical source archive and all six matched default/experimental
TKE snapshots. Negative energy magnitudes exceed positive energy by factors
56.20–139.58 across response steps 1200, 2400 and 3600. Every signed global mean
is negative. At step 3600, replacing negative TKE by zero would add about
`3.22e17 J` under the default policy and `3.67e17 J` under the experimental one.
This accounting difference excludes a negligible-roundoff interpretation. It
is not a simulated repair or a diagnosis of every negative-energy source.
The calculation costs 0.35 wall seconds at 40 MiB RSS and no ocean steps.
An initial current-source assertion fails because the source-frozen report
contains historical hashes. The completed calculation verifies its complete
archive and lists current-source differences explicitly.

The [formulation decision](neutral-tke-formulation-decision.md) requires physical
TKE to be nonnegative and any work at exhausted energy to have an explicit source
or coupled flux limit. Both tested policies remain research configurations.
Neither becomes a default. Further ten-year constrained optimization is deferred
pending that reformulation. This closes the physical adoption investigation at
its existing budget while leaving the replacement capability open. The named
nonstable neutral policy remains separate, with its surface/interior physical
scope and horizontal-mixing choices explicit. Closed discrete budgets and
historical optimization witnesses remain preserved.

The [global sampling reconstruction](../../benchmarks/results/optimization-continuation/global-sampling-reconstruction.json)
then reproduces the annual means and calendar-matched split changes directly
from all 360 monthly observations in years 21–50. Heat, ACC and AMOC retain their
respective drift signs in all twelve matched months. Descriptive annual trend
fits account for 97.9–99.8% of the annual-mean variation. These finite-window
summaries distinguish the measured changes from seasonal-sampling effects; they
do not establish the cause of drift, stationarity or its absence. The audit
costs 0.13 wall seconds at 39 MiB RSS, with no ocean steps. The
[bounded feasibility decision](global-response-feasibility-decision.md) defers
unchanged global root, annual-orbit and chaotic-response runs at their tested
budgets. An admissible physical formulation and a discriminating new solver or
sampling hypothesis are required for another run. Basin periodic and
reference-system full-response evidence retain their narrower scope.

## Separate native passage geometry and ordinary finite response

The next goal turn confirms no live numerical Python job and approximately
1.9 GiB available host RAM, below the specified native reverse-composition
admission. The previous goal turn is classified as progress: its independent
backend, TKE and sampling reconstructions changed the next decisions. The
reverse experiment remains unlaunched, and no waiting report is treated as live.

Independent geometry work now implements the
[two-reservoir passage](../../benchmarks/ad_demos/passage.py), its
[preflight](../../benchmarks/results/optimization-continuation/passage-native-preflight-v1/result.json),
and an [ordinary forward pilot](../../benchmarks/results/optimization-continuation/passage-whole-forward-v1/result.json).
The [separate specifications](geometry-study-specifications.md) distinguish
this physical domain change from fixed-domain global grid accuracy. The new
Cartesian setup is 120 km × 120 km × 800 m on 12 × 12 × 16 cells, with a
four-column aperture in a transverse ridge and 50 m layers. Native faces
connect the two reservoirs for the tested positive depths below 300 m; closed
geometry has two components. All 32 preflight checks pass. Whole-layer rounding
of the 175 and 225 m openings removes `1e10 m³` of excavation each, so they are
explicitly inequivalent realizations.

At four hours, the 100, 200 and 300 m whole-cell initial-value problems have
paired exchange 0.0557642, 0.232239 and 0.528621 Sv. These are independent
prescribed geometries with fixed initial concentrations and a one-Kelvin
reservoir contrast, not an inventory-conserving excavation from a common ocean.
No external forcing is applied. Tracer inventory and CFL checks pass. Net
section flow balances transient surface storage and is not forced to zero.

The original forward report remains failed at its stratified resting-control
criterion: `1.58e-7 m/s` exceeds `1e-12 m/s` after sixteen steps. The
[bounded diagnosis](../../benchmarks/results/optimization-continuation/passage-rest-diagnosis-v1/result.json)
changes only diffusivity or the initial vertical profile. With original
mixing, the first temperature update is `1.1999856e-6 K` at zero velocity,
and motion appears on the next step. Zero diffusivity with stratification
and original diffusivity with uniform temperature both stay at rest through
48 steps under unchanged tolerances. An independent Neumann-boundary column
solve reproduces the first mixed temperature update. The source of motion
is consistent with a nonstationary diffusing profile over differing column
depths; it is not evidence for a pressure or native reverse remedy.

The [independent verifier](../../benchmarks/results/optimization-continuation/passage-native-verification.json)
checks complete source archives, ten saved native geometries with a separate
sparse-graph connectivity calculation, and all finite endpoint exchange,
tracer and free-surface storage balances. Endpoint storage-balance residuals
are below `7e-10 m³/s`. It preserves the original failed gate rather than
relabelling the original program as passing. Eighteen native geometry and
zero-flux rest regressions pass. The initial sandbox test process terminates
before reporting tests; its log is preserved. Host regressions complete.

The preflight, initial forward worker and controlled diagnosis take 0.837,
2.087 and 1.666 guarded seconds, with sampled peaks 224, 237 and 234 MiB.
All retain a 1500 MiB available-memory reserve and a 384 MiB process cap.
They use 272 ordinary steps in total and no AD products. Independent array
verification takes 0.42 wall seconds at 67 MiB RSS. The ordinary finite
responses justify continuing this separate study, with AD, refinement,
moving-domain remaps and equivalent realization still open. No original
matrix cell is promoted and no global support follows.

The [refreshed audit](../../benchmarks/results/optimization-triage/assessment-passage-native-oct26.json)
indexes the native execution and passage evidence, retains original outcome
counts 18/12/1/4, and totals 78.65 guarded worker-hours across the historical
inventory. Its own guarded run takes 3.76 seconds at 187 MiB and uses no ocean
steps. The paper retains its 18 complete, 11 scientific misses, three unresolved
and three incomplete classifications.

## Independent tendency-history differences and metadata device initialization

This goal turn revalidates approximately 1.9 GiB available host RAM and no live
numerical job. The preceding turn is progress: it implements and verifies the
separate passage and changes its physical-control interpretation. The required
5000 MiB native GPU composition admission remains unmet.

Saved full-state gradients also differ on previous tracer tendencies. The
[boundary reconstruction](../../benchmarks/results/optimization-continuation/geometry-history-boundary-reconstruction.json)
verifies the two native `taum1` reads and the source-bound coefficient
`-(0.5 + AB_eps) * dt_tracer = -51840`. Previous tendency inputs enter the
Adams–Bashforth update and retain their identity outputs. After subtracting the
terminal identity seed, the two executions imply different effective cotangents
at this boundary. This narrows a subsequent stage comparison to thermodynamics
without identifying a unique operation or excluding earlier execution effects
on later arithmetic.

The first [ordinary NumPy suffix attempt](../../benchmarks/results/optimization-continuation/geometry-numpy-history-probe-guard.json)
stops at its 384 MiB process cap, sampling 424.5 MiB after 1.29 seconds. It returns
no baseline or finite difference. A source-frozen preparation profile reaches
the point before metadata collection at 311.6 MiB RSS, with JAX and JAX NumPy
incidentally imported although the configured backend is NumPy. The metadata
collector calls `jax.devices()` based on import presence, initializing an unused
client. The profile itself executes no timestep.

The [controlled metadata run](../../benchmarks/results/optimization-continuation/geometry-numpy-history-metadata-isolated-v2-probe/result.json)
adds only a configured-backend guard to that device query. It completes nine
ordinary post-momentum suffix evaluations in 11.05 guarded seconds at 342 MiB,
with the same 384 MiB cap and 1500 MiB reserve. No pressure solve or AD product
is used. All 124 endpoint fields agree with the saved native GPU reference at
the original primal criterion, `rtol=1e-10`, `atol=1e-9`. This is a separate
NumPy execution comparison, not bitwise GPU replay or acceptance of the original
checkpoint composition.

| Previous tendency entry | Ordinary FD at `1e-8` | Optimization-disabled adjoint | Original adjoint |
| --- | ---: | ---: | ---: |
| `dtemp[87,29,5,0]` | -578.1336038106513 | -578.1336038074112 | -578.3457056542838 |
| `dsalt[82,33,12,0]` | -22.79437781228727 | -22.79437781251468 | -22.304755182892375 |

Both `3e-8` and `1e-8` differences discriminate the same way at unchanged
`rtol=1e-5`, `atol=1e-9`. The
[independent verifier](../../benchmarks/results/optimization-continuation/geometry-history-probe-verification.json)
reconstructs every seeded difference from saved endpoint arrays, checks that
the retained history changes only at the intended entry, verifies the complete
source archive and generated suffix, and binds the metadata-only AST change.
The history rays add full-carry inputs beyond the original geometry-control
counterexample; they do not invalidate every historical result or verify an
arbitrary full Jacobian. Verification takes 2.20 wall seconds at 53 MiB RSS.

The metadata guard is now implemented in `provenance.collect`. NumPy reports
do not query an incidental JAX backend; JAX reports retain their device query.
Two focused regressions use a fake device provider that fails if NumPy invokes
it. Together with the existing evidence regressions, all 44 tests pass in
1.07 seconds. The controlled function and adopted function match by AST.
All numerical source hashes remain unchanged. The pending native GPU composition
script verifies this explicit before/after metadata compatibility while keeping
its remaining source comparisons and all numerical/resource criteria.

Preserve the original process-cap stop, the preliminary AST-control assertion
failure and the launch error before the repository import path was supplied.
The corrected control changes no numerical policy and does not relax the
original failed history or geometry gates. The next justified numerical work
remains the full native GPU composition and a stage comparison after the
Adams–Bashforth update; its resource prerequisite is still open.

The final [resource audit](../../benchmarks/results/optimization-continuation/native-resource-block-audit-oct26.json)
records 1991 MiB available host RAM and no live numerical worker. This is the
third consecutive goal turn with the same unmet native admission prerequisite.
The specified GPU composition requires 5000 MiB available, based on its measured
3082 MiB original workflow peak and the preserved 1500 MiB reserve. The existing
verified annual calibration path records 3456 MiB peak plus that reserve.
Those are measured configuration-specific requirements, not universal lower
bounds for every possible implementation. The metadata fix admits the bounded
NumPy diagnostic but does not admit these remaining GPU workflows.

Useful independent investigations at the current budget are complete. The
native compiled cause/remedy and its regression, checkpoint/objective validation,
the noisy annual pilot and the dependent fixed-coordinate grid experiment remain
open. No numerical job is queued. Goal work is blocked on this external resource
condition; resume by rechecking admission after sufficient host memory is freed.
The refreshed history-input audit retains all original matrix outcomes and
records 78.66 guarded historical worker-hours. All 62 targeted metadata,
evidence-accounting, native passage and rest regressions pass in 1.67 seconds.


## Native composition and mixing-coefficient replay

Host memory admission recovers to 10.5 GiB after resumption. The specified
[backend-opt0 composition](../../benchmarks/results/optimization-continuation/geometry-backend-composition-verification.json)
passes the original zero-control thirty-day inverse transpose and all three
ten-step native checkpoint-window transposes. The complete adjoint contraction
is `-2.5194621897923026`, against JVP `-2.5194621897901315`. All 124 primal
and tangent fields at boundaries 0, 10, 20 and 30 remain bitwise unchanged.
The guarded run takes 191.2 seconds and peaks at 3123 MiB, below the unchanged
4000 MiB cap with 1500 MiB reserve. Independent reconstruction takes 3.36 seconds
and no ocean calls. This scopes the execution workaround to that composition;
the original finite-scale failures, fitted-point and useful finite-update gates
and full geometry case remain unresolved.

The combined metadata, provenance, evidence-accounting and passage regressions
pass all 64 tests in 1.96 seconds. This includes the two original provenance tests,
which were restored alongside the two new backend cases after an earlier edit
had replaced them. The previous count of 62 omitted those original tests.

The [seed-partition reconstruction](../../benchmarks/results/optimization-continuation/geometry-seed-partition-verification.json)
finds native transpose failures in direct tracers, density, stability and EKE
partitions. The original full gradient replays bitwise and the partitioned history
gradients add back to it. The zero reported JIT-cache size does not establish a
single executable identity across every partition. This diagnostic costs 58.4
guarded seconds at 1895 MiB. Two native reductions retain both tracers and
coefficient derivatives. Frozen two-stage Redi/vertical matrices pass independent
dense transposes and the two saved ordinary history differences. Including
[diagonal construction](../../benchmarks/results/optimization-continuation/geometry-native-mixing-construction-reduction-gpu/result.json)
also passes. These reductions take 2.07 and 2.90 guarded seconds at 829 and
862 MiB, respectively, with no ocean integration.

An identity barrier at the TDMA transpose operands leaves all 124 fields of the
failing gradient bitwise unchanged. Reject it as a remedy. Its 179.8-second guard
peaks at 2232 MiB. Preserve the initial generated override's pre-gradient
`UnboundLocalError` separately; the corrected override uses a distinct local
diagonal name and changes no numerical formula.

The [native transpose observer](../../benchmarks/results/optimization-continuation/geometry-transpose-observer-verification.json)
passes exact AST and all-124-field gradient replay checks. Its eight recorded
tridiagonal solves have independently reconstructed relative residuals between
`6.4e-17` and `1.4e-16`. The Redi transpose matrices nevertheless differ
substantially from those reconstructed from the ordinary native coefficients.
Independent solves with these observed matrices reproduce the erroneous tracer
history gradients. This locates an effective mixing-coefficient discrepancy in
the reverse execution; it does not attribute it to inaccurate tridiagonal solves.
The observer costs 151.1 guarded seconds at 2173 MiB. The later K33/sum observer
changes all gradient fields to the agreeing backend-opt0 reference bitwise, so it
fails the required replay gate and cannot identify the original K33 value.
The coefficient reconstruction finds 6409 substantial differences, all in flattened
lane one modulo four, and reconstructs the observed matrix from that effective
coefficient. The directional-sum barrier and disabling expensive LLVM passes both
retain the failing gradient. These diagnostics establish no unique compiler pass.

## Scoped native remedy and GPU checkpoint storage

The [selective compilation reconstruction](../../benchmarks/results/optimization-continuation/geometry-selective-composition-verification.json)
passes the original thirty-day inverse transpose and every native checkpoint
window with backend optimization disabled only for the reverse executable.
Ordinary and tangent compilation retain the original process flags. The guarded
composition takes 163.9 seconds and peaks at 3084 MiB. This supports an explicit
`reverse_compiler_options` API on `CheckpointedIntegrator`, exposed to finite-response
matrix studies as `--reverse-backend-optimization-level 0`. Defaults remain unchanged.
Direct `OceanMap` and other reverse callers require their own scoped validation.

A fresh full native regression uses independent dense Redi and vertical tracer
transposes from the actual ordinary endpoint. It retains all 124 floating carry
inputs, parameter gradients and both tracer seeds. The original salinity-history
gradient is `-50960.86613347721`, against independent `-51136.33736803076`, and
fails. The public workaround returns `-51136.33736803075` with the same oracle and
tolerances. Its temperature-history sample also agrees. The archived negative
control, producer versions and source-compatible API changes are bound by the
[acceptance record](../../benchmarks/results/optimization-continuation/device-checkpoint-api-acceptance.json).

The resource snapshot finds ChatGPT using 1375.8 MiB proportional host memory
across eighteen processes, plus 179.2 MiB proportional swap. Codex uses 225.7 MiB
host memory. Available host RAM has recovered to 10.5 GiB and the RTX 3060 has
about 10.7 GiB free VRAM. No application processes or settings are changed.

Numerical kernels already execute on the GPU. A
[controlled storage comparison](../../benchmarks/results/optimization-continuation/checkpoint-device-memory-verification.json)
instead places sixteen independent 137-field native checkpoint payloads there.
The final profile peaks at 879.6 MiB host RAM against 1911.6 MiB for host storage,
saving 1032 MiB. All 2192 restored fields agree bitwise, the largest buffers have
distinct allocations, and retained checkpoint host mirrors occupy zero bytes.
Initial validation methods materialize retained host mirrors and fail the unchanged
750 MiB useful-saving gate. Their reports remain preserved. The corrected method
hashes temporary independent GPU copies and releases those host views. Active
device allocation for checkpoints increases by 1031459584 bytes, consistent with
the 1027677056-byte logical payload. This is a storage comparison, not an ocean
workflow performance comparison.

The optional public `checkpoint_device` argument now selects state RAM placement.
It preserves schema, independent copies, slot/byte limits and disk behavior.
Forcing replay retains its own storage policy. The finite-response CLI exposes
`--checkpoint-storage device`, and GPU subprocesses retain the CPU backend needed
by solver callbacks. A first sandbox CPU test launch exits before producing a
numerical result. The established guarded host path completes 64 support, 24
checkpoint and five CLI/native tests, totaling 93. The guard costs 193.2 seconds
and peaks at 2457 MiB. Source compatibility verifies unchanged default checkpoint
arithmetic and an unchanged independent native oracle.

The [public device-checkpoint composition](../../benchmarks/results/optimization-continuation/geometry-public-device-checkpoint-verification.json)
then passes all three original ten-day windows and the complete thirty-day
zero-control inverse transpose. All 124 primal/tangent fields at four boundaries,
window carry/parameter gradients and final control gradients match the validated
host reference bitwise. Ten checkpoints are used within a sixteen-slot capacity.
The public run costs 181.4 guarded seconds at 3703 MiB peak host RAM. Its peak
active GPU buffers occupy 4823882496 bytes, or 4.49 GiB. The final allocator pool
was not recorded, so this is not a total VRAM peak. Different checkpoint counts
and compiled variants prevent a matched whole-workflow RAM or speed comparison.

GPU checkpoint placement and a scoped native reverse workaround are delivered.
Compiler mechanism, useful finite geometry updates, the complete geometry program
and the noisy annual prediction pilot remain open. Preserve all original matrix
classifications and finite-scale failures. The next scientific experiment needs
its own finite-scale derivative and physical-admissibility gates, with host
compilation RAM and allocator headroom budgeted separately from checkpoint storage.

The [October 27 audit](../../benchmarks/results/optimization-triage/assessment-device-checkpoints-oct27.json)
indexes this evidence and retains the original 18 passing, 12 failed-check, one
incomplete and four unverified inventory outcomes. Its accumulated guarded cost
is 79.41 worker-hours. All 42 evidence-accounting regressions pass after the index
update. The paper evidence index retains every existing linked report hash and
adds six passing supplementary reports without promoting a matrix classification.

## Noisy annual prediction: physical and numerical admission

The optional GPU checkpoint API, its native regression and complete thirty-day
composition are verified. The next commitment is the noisy global finite-response
prediction pilot, with annual numerical and physical gates.

The [annual saved-state screen](../../benchmarks/results/optimization-continuation/annual-physics-screen.json)
verifies all archived source bytes and the prepared/endpoint state hashes from
public annual TKE parity. Default TKE is negative over 44.0% of weighted volume
after preparation and 54.0% after the response year. Negative energy magnitudes
exceed positive energy by factors 7.35 and 19.64. The positive-diffusion policy
gives 42.8% and 53.3%, with factors 8.86 and 23.34. Neither supplies a nonnegative
turbulent-energy model for this pilot. The screen uses no new ocean steps and
takes 0.22 seconds. It does not infer total-energy closure or modify saved states.

The [versioned pilot specification](../../benchmarks/results/optimization-continuation/noisy-annual-prediction-specification.json)
selects the existing prescribed-positive-mixing global model as a separate
conditional physical experiment. It disables prognostic TKE/EKE/IDEMIX, retains
the named neutral policy and explicitly assumes externally sustained transport
coefficients. Preparation is a fresh 360-day zero-control trajectory, frozen
during inference. Controls are log isopycnal diffusivity, log background vertical
diffusivity and Southern Ocean wind amplitude. Their prior standard deviations
are 0.30, 0.30 and 0.35, within a unit control ball. T/S profiles at days 120,
240 and 360 have 0.05 K/0.02 g kg⁻¹ errors, exponential correlations over 400 m
and 120 days, and independent region/tracer blocks. Noisy fitting is conditional
on a complete three-column annual Jacobian, checkpoint VJP, independent ordinary
differences and useful prior-scale changes. Transports and days 390–480 are
withheld. This fresh model tests a changed physical/numerical hypothesis rather
than repeating the original failed observation-design target.

The [complete annual preflight reconstruction](../../benchmarks/results/optimization-continuation/noisy-annual-preflight-verification.json)
verifies a fresh three-column annual tangent and the selected checkpoint
pullback. All three 120-step device-checkpoint windows have zero observation
replay discrepancy, and ordinary/tangent observations are bitwise equal.
The three control gradients from the Jacobian are
`[0.100541518545, -0.036607624334, -0.183472610798]`, against checkpoint
`[0.100541518546, -0.036607624333, -0.183472610198]`, within the unchanged
transpose criterion. Peak active GPU buffers are 2.02 GiB and the recorded
allocator pool peaks at 4.00 GiB. The guard takes 665.8 seconds and peaks at
3137 MiB host RAM. The first isopycnal-control independent differences nevertheless
pass only 1, 0, 2 and 5 of twelve groups at scales `0.003`, `0.001`, `0.0003`
and `0.0001`. Fitting stops before another column or prior-scale calculation.
Removing prognostic turbulent energy alone does not resolve this annual gate.

The raw profile remainder is about 0.027 at both larger scales and drops sharply
at the two smaller ones. This motivates a separate, predeclared
[scale probe](../../benchmarks/results/optimization-continuation/noisy-annual-scale-probe-specification.json),
without changing physics, preparation, noise or priors. It reuses the archived
prepared state and complete Jacobian, requires bitwise ordinary replay, and
first evaluates all six prior-axis changes at amplitudes 0.30/0.30/0.35. Their
linear prediction errors are 0.0726/0.0572, 0.0915/0.2273 and 0.00911/0.00508
times the profile-noise RMS, respectively. All pass the predeclared 0.25 screen.
These useful finite changes must remain distinct from relative derivative tests.

The [independent scale reconstruction](../../benchmarks/results/optimization-continuation/noisy-annual-scale-verification.json)
then finds all twelve isopycnal profile groups agree at `3e-6` and `1e-6`, with
Taylor order 1.99. The vertical-mixing column also agrees at those scales, but
its remainder is `1.2863e-9` and `1.2569e-9`, with order 0.021 instead of the
required 1.7. Both exceed the fixed `1e-10` floor. This fails the combined gate;
the wind finer-scale check and noisy fit are not run. The forward-only guard
costs 169.1 seconds and peaks at 1268 MiB. No new tangent or adjoint is computed.

Defer this derivative-based noisy pilot at the declared numerical budget. The
remainder is tiny relative to the specified observation errors, so the failure
does not establish an incorrect vertical derivative or a scientifically material
error. It also does not justify changing this failed criterion. A new study
would need to resolve the ordinary-response floor or independently justify its
numerical error budget before fitting. The original profile failures, both new
failed admissions and all unchanged prior-scale successes remain preserved.
No noisy inference result, posterior or completed original matrix case follows.
The next independent workstream is the separately specified fixed-domain grid
study, with its own objective, reference and numerical admission.

The [refreshed audit](../../benchmarks/results/optimization-triage/assessment-annual-pilot-oct27.json)
retains the original matrix outcomes and records 79.64 accumulated guarded
worker-hours. The two new GPU workers contribute 834.9 seconds. All 42 targeted
evidence-accounting regressions pass after indexing their results. An
[index-source comparison](../../benchmarks/results/optimization-continuation/annual-pilot-index-source-compatibility.json)
confirms the seven supplementary evidence tuples are the only changed source
AST, with every numerical source byte unchanged from the annual runs. The paper
index adds the physical and two numerical reconstructions, preserving all
preexisting report hashes and case classifications.

## Fixed physical coordinates for the grid study

The new [fixed-grid module](../../benchmarks/ad_demos/fixed_grid.py) defines a
width-only family on the frozen global physical bathymetry. The full 5200 m
reference depth and fifteen levels remain fixed. Regional T/S means use four
physical intervals, with analytic spherical area intersections and conservative
quadratic vertical integration. Surface salinity restoring retains the physical
conductance of the original 50 m surface cell, independently of candidate width.
The prescribed-positive-mixing model has no prognostic TKE/EKE/IDEMIX. This adds
a separate experiment and changes no existing physical default or geometry API.

Three analytical and derivative tests pass in float64. The first test fixture
used JAX's default float32 against the intended double-precision criteria,
producing two failures. Its sources and measurements are retained in the
[initial attempt](../../benchmarks/results/optimization-continuation/fixed-grid-initial-test-attempt.json).
Selecting the intended precision passes the unchanged tests and tolerances.

The [native static reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-native-verification.json)
verifies six global coordinates from -0.25 through 0.25. Wet depths change by
at most `9.1e-13` m, and masks and bottom indices stay identical. Independent
history-inventory errors are below `6.6e-16`. A separate long-double cell-by-cell
quadrature and differently clipped spherical areas reproduce every saved profile
within `5e-14`. Constant-field errors are below `1.1e-13`; the uniform-state
restoring-flux relative discrepancy is below `1.7e-16`. The native observation
functional passes transpose and ordinary differences at all three scales.
This guard takes 136.9 seconds at 1412 MiB and advances no ocean timesteps.

The [independent one-day scientific gate](../../benchmarks/results/optimization-continuation/fixed-grid-reference-verification.json)
uses a frozen 180 × 80 × 30 reference constructed once from the original carry.
It exactly retains the physical domain and initial tracer histories. Its surface
law is independently reconstructed from monthly data and the preceding tracer
slot, using the same reference conductance as the coarse model. A wrong result
attribute is identified in the initial experimental driver, which is stopped
during fine-forward work after 44.1 guarded seconds at 1771 MiB. That source,
partial report and terminal guard remain preserved. The corrected driver uses
the existing `CheckpointedResult.value` API, with unchanged numerical policy.

The corrected one-day objective passes native full-carry checkpoint products.
JVP is `-0.0138493753483091` and VJP is `-0.0138493753483231`. Ordinary
differences at 0.003 and 0.001 agree. The 0.01 derivative is `-0.0156055181`
and fails, remaining in the report. The score changes from 0.0161561 at
coordinate 0.05 to 0.0139032 at 0.25, about a 14% decrease. No fitted optimum is
claimed. The guard takes 506.4 seconds at 3590 MiB. Independent profile and
physical forcing reconstruction passes without new ocean steps.

The [reference-only continuation](../../benchmarks/results/optimization-continuation/fixed-grid-reference-thirty-day-verification.json)
restores every fine carry field at day one and advances 58 new half-day steps.
There are no candidate evaluations or AD products. All per-step CFL screens
remain below the predeclared 0.5 limit; the largest is 0.158. Long-double profiles
at days 10, 20 and 30 agree within `8e-15`, and the snapshot clocks, iterations,
wet depths and CFL numbers verify independently. The guard takes 80.3 seconds
at 1616 MiB host RAM. Peak active GPU buffers are 1.41 GiB and the allocator
pool is 2.00 GiB. The physical reference is now frozen for the full thirty-day
coarse objective, native derivative and useful-design experiment. That scientific
program remains open, and none of these results promotes an original matrix cell.

The [updated cost audit](../../benchmarks/results/optimization-triage/assessment-fixed-grid-reference-oct27.json)
retains the original matrix outcomes and records 79.85 accumulated guarded
worker-hours. These four grid workers contribute 767.7 seconds, including the
interrupted driver. The paper evidence index adds the three independent grid
reconstructions while preserving every preexisting linked hash and all original
case classifications. Numerical and analysis source bytes remain unchanged
through this pipeline, apart from adding the dedicated fixed-grid module before
the experiments.

## Thirty-day grid admission and an excluded ice-mask hypothesis

The [coarse thirty-day reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-thirty-day-verification.json)
uses the frozen independent reference and unchanged physical profiles. Full native
JVP/VJP are `0.10234070899782209` and `0.1023407090009379`. All 121 native
endpoint fields replay bitwise, and all 108 floating carry gradients are finite.
The objective at coordinate 0.05 is 0.22164086121421422, versus
0.21650592926655957 at zero. Ordinary derivatives at 0.01, 0.003 and 0.001
are 0.08904944556989702, 0.09798112099212535 and 0.1301659291376711.
Every regional T/S group fails at every scale under the unchanged `rtol=2e-3`
and `atol=1e-8` criteria. Independent long-double profile reconstruction retains
each failure. No optimizer, fitted point or useful finite change is evaluated.
The GPU worker costs 298.9 guarded seconds at 3203 MiB host RAM. Its sixteen
device checkpoints have a logical peak payload of 860,098,304 bytes. The report
does not measure actual GPU peak allocation, which must not be inferred from
that payload or compiler estimates.

A separate [ice-mask activity probe](../../benchmarks/results/optimization-continuation/fixed-grid-ice-gate-verification.json)
tests one candidate mechanism before any conditional model change. At coordinate
0.05 and its 0.001 pair, the full-domain masks are identical at every step,
with 235 active cell-steps in each response. All sixteen endpoint profiles
reproduce the failed responses bitwise. Independent reconstruction verifies the
masks and applied heat and salt fluxes from monthly data. The conditional
frozen-mask branch is not executed. Switching of this mask is excluded for the
tested pair, with no unique remaining mechanism established. Three ordinary
responses cost 22.8 guarded seconds at 1288 MiB, with no AD products.

Defer unchanged fitting at the failed admission. Further finite-scale fishing
or optimization would not resolve the stated prerequisite. A new investigation
needs a discriminating hypothesis for the ordinary-response behavior or an
independently justified numerical error model. The original case outcomes,
one-day successes and all failed scales remain unchanged.

## GPU memory and the matched physical passage

The [host snapshot](../../benchmarks/results/optimization-continuation/gpu-memory-followup-oct27.json)
finds 10,952 MiB free on the 12,288 MiB RTX 3060 and 10,867 MiB available host
RAM. ChatGPT's eighteen processes account for 1402 MiB proportional physical
memory; summing RSS double-counts shared pages. Swap is full. These sequential
samples are point-in-time measurements. No app process or setting is changed.
The existing public GPU checkpoint acceptance remains in force. The next
passage worker uses GPU arrays and sixteen device checkpoints, a 4000 MiB host
cap, 1500 MiB system reserve and 65% allocator fraction. Compilation still uses
host RAM, so device placement does not remove that budget.

The new [passage response module](../../benchmarks/ad_demos/passage_response.py)
uses analytic physical cell averages and aligned refinements of the same
120 km × 120 km × 800 m domain, ridge and aperture. At 175 m, partial coarse
and whole refined realizations retain `7e10 m³` excavation and `7e6 m²` entrance
area, with identical analytic initial inventories. Depth changes define distinct
fixed-basin initial-value problems with explicitly added initial inventory.
They do not model excavation and redistribution from one common ocean.

The initial full-setup test attempt selects unsupported NumPy execution and
fails the existing serial-JAX guard in all three new tests. The failed sources
and log remain preserved. Selecting the supported serial JAX runtime passes all
three unchanged tests. The first GPU worker then stops after one tangent step:
the native startup pressure solve sets all history slots to its new pressure,
so an endpoint-history difference incorrectly reports zero surface storage.
That 27.6-second worker and failure remain preserved. A new first-step regression
uses the actual input pressure and passes, alongside all three existing tests.
The [source comparison](../../benchmarks/results/optimization-continuation/passage-response-startup-source-verification.json)
verifies that only the diagnostic function and the first-step monitor change;
139 other numerical/analysis source files are byte-identical. No dynamics,
physical default or numerical criterion changes.

The [corrected study](../../benchmarks/results/optimization-continuation/passage-response-verification.json)
passes native paired-exchange JVP/VJP at `0.00221084665569337 Sv/m`, all 93
bitwise native endpoint fields and all 83 finite floating carry gradients.
Default reverse compilation suffices for this linear-EOS configuration without
neutral/TKE physics. That does not establish the default global reverse's
correctness. All five diagnostics pass ordinary differences at 1, 0.3 and 0.1 m.
At depths 155 and 195 m, paired exchanges are 0.13293 and 0.22342 Sv versus
the baseline 0.18348 Sv. Prediction errors of 0.00633 and 0.00428 Sv pass the
predeclared 20%-of-actual-change plus `1e-6 Sv` gate. Uniform rest passes four
hours. Maximum CFL is 0.0326, tracer-inventory drift stays below `1.68e-14`,
and the largest section/storage residual is `2.30e-15 Sv`.

Timestep halving changes paired exchange by 2.83%, below 5%. Spatial refinement
gives 0.33579 and 0.59267 Sv, with 43.34% finer-pair and 69.04% coarse/fine
errors against 10% gates. Both failures remain failed. Defer optimization at
this resolution. Matching volumes, inventories and infinitesimal products does
not establish a resolved transport. A discriminating next check is a stratified,
zero-mixing rest/pressure-gradient test on the matched partial and whole-cell
representations, before another expensive grid or any optimization. The current
uniform-rest result alone does not identify the source of spatial dependence.

The corrected worker costs 345.1 seconds at 1748 MiB host RAM. Measured peak
active GPU buffers are 350 MiB and the allocator pool is 510 MiB; sixteen
checkpoints account for 43.25 MB of logical payload. It uses 864 ordinary steps,
48 tangent steps, and checkpoint counts of 48 original forward, 80 recomputed
and 48 reverse steps. Independent saved-array reconstruction verifies thirteen
runs, native replay, finite gradients, every difference and finite prediction,
and the failed refinements without new ocean steps.

The first reconstruction also retains its strict `hfacT >= 0.1` failure:
the exact admitted depth 155 m produces the stored value 0.09999999999999998.
Its versioned successor verifies the exact native depth bound and records that
floating-point representation failure separately. Neither model tolerances nor
scientific criteria are changed. All 42 evidence-accounting tests pass. These
results promote no original matrix case, supply no annual exchange or noisy
forecast, and leave excavation-event remapping unverified.

The [refreshed audit](../../benchmarks/results/optimization-triage/assessment-passage-grid-oct27.json)
indexes both new grid reconstructions and the passage/source reconstructions,
with unchanged original inventory counts. Accumulated guarded worker time is
80.05 hours. The thirty-day grid, ice probe and two passage attempts contribute
694.3 seconds, including the failed startup diagnostic. This cost ledger omits
unguarded test and analysis time and is not GPU compute-hours or elapsed project
time. The paper index preserves every preceding evidence hash and classification.

## Current-source baseline publication

The selected bounded commitments have results or evidence-backed deferrals under
the plan's stopping rules. Before publication, the host admission check finds
9716 MiB available RAM, 9879 MiB free GPU memory and no overlapping numerical
jobs. A sandbox test launch ends with code 143 and no complete suite result.
The first host support sweep completes with 62 passes and one stale expectation
that the vertical-grid API must still be absent. Its source, log and failed
guard report remain preserved. The fixture now explicitly tests both available
and missing API states while retaining scientific failures in each.

The [serial revalidation](../../benchmarks/results/optimization-continuation/plan-baseline-revalidation-v2/result.json)
passes 64 support tests, 24 checkpoint tests and all five native/CLI tests.
The full-state GPU reverse retains 124 floating carry inputs and reproduces
both accepted tracer-history samples bitwise. The independent dense-column
oracle and its tolerances are unchanged. Native sources are archived again;
the source comparison verifies that the only changed preexisting module adds
supplementary evidence-index entries. All other preexisting module bytes match.

The three successful suites cost 337.8 guarded seconds. Including the failed
host suite gives 364.6 seconds, with a maximum sampled process-tree RSS of
2823 MiB. These validation costs are separate from the historical campaign's
80.05 guarded worker-hours. No thirty-day or annual ocean campaign is repeated.
The [publication audit](../../benchmarks/results/optimization-continuation/plan-baseline-publication.json)
reconciles current source archives, linked evidence, case counts and document
snapshots. The noisy-fit, spatial-refinement and global-response gates remain
open as recorded. The next justified passage check is matched stratified rest
with zero mixing and a pressure-gradient comparison before further refinement
or optimization.


## Matched stratified rest and physical partial-cell pressure

The [rest reconstruction](../../benchmarks/results/optimization-continuation/passage-stratified-rest-verification.json)
checks all three matched grids with the version 2 physical cell averages, zero
reservoir contrast and no tracer diffusion. The coarse initial pressure force
is `1.02391875e-7 m/s²`; its four-hour speed reaches `0.00126421 m/s`. The
whole-cell 2× and 4× controls have exactly zero force, velocity and temperature
change. Independent long-double nominal-pressure integration reproduces every
saved force, while linear-EOS density is exactly the analytic physical cell
average. The partial-cell rest check remains failed. This identifies a pressure
quadrature/initialization inconsistency without explaining all driven-flow
spatial dependence. All 336 ordinary steps complete, with no AD calls. Two
initial measurement-driver failures stop before timesteps and remain archived.

A shared-face pressure integral is the next candidate. It requires a separate
linear-EOS, energy-disabled experiment because the existing energetic path
checks hydrostatic work against enthalpy at nominal centers. Changing pressure
alone cannot establish energy compatibility, and the original production path
and all original passage refinement failures must remain preserved. The
[goal ledger](optimization-goal-ledger.md) tracks this dependency alongside the
annual/grid ordinary-response gates and the still-open global capabilities.


## Shared-face pressure and an insufficient convection attribution

The [independent pressure verification](../../benchmarks/results/optimization-continuation/passage-pressure-verification.json)
checks fourteen runs under a process-local shared-face quadrature. It passes
stratified and uniform rest, all 93 bitwise native fields, 83 finite gradients,
JVP/VJP at `0.002261318063 Sv/m`, every original difference scale, useful depth
updates and timestep refinement. Fine-pair error remains 43.30%, so no passage
optimization is admitted. The 492.8-second guard peaks at 1780 MiB. Independent
long-double quadrature reproduces saved hydrostatic pressure. Original V2
results remain unchanged; this linear-EOS energy-disabled candidate establishes
no pressure/enthalpy energy compatibility. Separate horizontal and vertical
resolution, rather than another unchanged all-axis refinement, can discriminate
the remaining front/adjustment hypothesis.

The [fixed-grid convection reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-convection-ablation-verification.json)
verifies an exact one-predicate runtime override. All 121 baseline fields remain
bitwise identical and the profile tangent is preserved. Both original scalar
finite-difference gates nevertheless fail. At 0.003, all four profile groups
fail; at 0.001, two pass and two fail. Freezing the convective activity is not
a sufficient explanation or remedy. All 180 ordinary and thirty tangent steps
complete in 98.8 guarded seconds at 1893 MiB. No physical change or fit is adopted.
A separate annual tiny-vertical-pair activity replay follows, without transferring
this grid result to the annual Taylor floor.


## Annual activity exclusion and a finite energy-supply prerequisite

The [annual reconstruction](../../benchmarks/results/optimization-continuation/annual-convection-activity-verification.json)
checks packed full activity schedules and reconstructs all 1080 actual diffusivity
arrays. Baseline and vertical ±1e-6 observations reproduce the original reports
bitwise. No wet internal mask differs. This excludes convection switching for
that pair but leaves the original Taylor floor failed. The accepted worker takes
50.7 guarded seconds at 1251 MiB. The initial source admission fails before setup
at triage.py; seven added evidence-index tuples are verified by exact AST restoration
and all numerical source bytes remain unchanged. Independent sparse-LU pressure
arithmetic is the next separate hypothesis at the same scales and criteria.

The [finite-energy column verification](../../benchmarks/results/optimization-continuation/energy-limited-column-verification.json)
passes thirteen tests and independently reconstructs potential-energy work in
five positive/exhausted/source controls. Actual T/S fluxes draw on explicit finite
TKE and background-work banks. Limiting only the energy sink leaves 0.401818 J
unfunded in the exhausted unit-area control; coupled limiting prevents it. The
initial fixture's read-only array assignment failure is preserved, followed by
13 passing tests after requesting a writable copy. No equations or criteria change.
Native multilevel/source/transport coupling remains open. This is a prerequisite
experiment, not a replacement ocean closure or physical-adoption result.


## Annual pressure and ice alternatives retain the Taylor floor

The [LU reconstruction](../../benchmarks/results/optimization-continuation/annual-pressure-lu-verification.json)
checks five ordinary responses and one streamed vertical tangent under an
independent sparse factorization of the unchanged pressure operator. All twelve
profile difference groups pass at both old scales; Taylor remainders remain
`1.2795e-9` and `1.2555e-9`, with order 0.01725. The original floor gate remains
failed. Baseline whitened change is `7.86e-12`, and representative independently
reconstructed pressure residuals are below `1.5e-15`. Pressure iteration alone
is not a sufficient explanation. The worker uses 2160 ordinary carry steps,
360 tangent steps and 2887 pressure callbacks, without a fit or physical change.

The [annual ice reconstruction](../../benchmarks/results/optimization-continuation/annual-ice-activity-verification.json)
then verifies every saved predicate and applied heat/salt flux from independent
monthly interpolation. All three responses replay bitwise. Each has 5477 active
interior ice cell-steps and no changed mask. This excludes annual ice switching
for the same tiny vertical pair, independently of the earlier grid exclusion.
Continue with a new ordinary-compilation or neutral-conditioning discriminator;
retain all original scales, priors, errors and failed admission.


## Refinement axes and unchanged ordinary backend arithmetic

The [axis reconstruction](../../benchmarks/results/optimization-continuation/passage-resolution-axes-verification.json)
verifies all 93 initial fields for reused 4×4 passage evidence, then checks three
new four-hour responses at the same 75-second timestep. Horizontal refinement
changes paired exchange 43.21–43.24%, while vertical refinement changes it
1.69–1.74%. Equal physical domains, inventories and entrance areas are preserved.
The unresolved passage flow is dominated by horizontal resolution in these
pairs; this does not uniquely establish a pressure-front mechanism or justify
optimization.

The [ordinary forward-opt0 reconstruction](../../benchmarks/results/optimization-continuation/annual-forward-opt0-verification.json)
then verifies all 125 baseline fields bitwise and every original observation in
both vertical tiny pairs bitwise. The `1.3e-9` Taylor floor is unchanged. Ordinary
backend optimization does not explain this failure, and no derivative composition
is promoted by this forward-only diagnostic. The next selected annual hypothesis
reconstructs actual neutral-stencil predicates separately from convection and ice.


## Neutral reconstruction and the next local-defect experiment

The [combined reconstruction](../../benchmarks/results/optimization-continuation/annual-neutral-activity-verification.json)
verifies all three original annual tiny-pair responses bitwise and identical
reconstructed stability predicates at all 360 steps. Standalone/native coefficient
differences stay below `8.3e-18` but are not bitwise. This limits claims about
an original compiled intermediate. Independent NumPy double/extended arithmetic
at five archived baseline states preserves signs and gives coefficient differences
below `1e-15`; it does not establish an annual error bound.

The first worker stops at its 300-second guard after baseline and positive
responses complete. Its last report records 960 steps; the exact incomplete
negative-prefix length is not archived. A separately admitted 121.4-second
continuation reuses the completed schedules and 163 MB baseline tracer archive
and computes only the missing negative response. All failures remain preserved.
The complete reconstructed coverage comprises 1080 steps, distinct from the
additional work lost at the timeout. The offline precision probe uses no ocean
steps, takes 3.5 guarded seconds and peaks at 404 MiB.

The next [local-defect experiment](../../benchmarks/results/optimization-continuation/annual-local-defect-specification.json)
linearizes each unchanged public timestep at the baseline. It propagates the
original control tangent and applies the same local derivative to the actual
plus/minus state and parameter differences. Three independent ordinary carries
supply per-step local and accumulated residuals. Thresholded complete input
snapshots preserve all multistep fields for a shorter discriminating replay.
Original boundary observations and Jacobian products must still agree before
interpretation. No noise, priors, scales, tolerance or physics changes, and no
noisy fit, are admitted by these diagnostics.


## Time-resolved native defects and complete saved inputs

The [localization reconstruction](../../benchmarks/results/optimization-continuation/annual-local-defect-verification.json)
verifies all original baseline and tiny-pair boundary observations bitwise and
agreement with the original full Jacobian product. Per-day marginal covariance
remainders cross `1e-10` at day14 and `1e-9` at day 250. The largest marginal
remainder is `1.93e-9` at day340. These metrics are distinct from the original
three-time norm, which remains `1.2569e-9` and fails its floor gate.

The experiment records actual next-state differences, one-step products on
actual plus/minus input differences, and the propagated control tangent. It
archives complete model variables, retained diagnostic carries, failure/iteration
flags, runtime parameters and floating tangent inputs before steps1,14,250.
The selected day 250 has local temperature residual about `7.8e-9 K`, giving a
concrete input for a shorter curvature/roundoff/derivative discriminator. The
first driver stops at setup because it incorrectly assumes disabled diagnostic
output implies empty diagnostic carry. Its source/report remain unchanged. V2
archives diagnostic variables rather than removing them and completes in
214.4 guarded seconds at1862 MiB. No equations or acceptance criteria change.

The [frozen-step specification](../../benchmarks/results/optimization-continuation/annual-frozen-step-specification.json)
requires exact native prefix/input replay and original composed-product agreement
before measuring four declared amplitudes along the saved full-state tangent.
This straight local ray differs from the original nonlinear annual control
curve. No local success can by itself promote annual inference admission.


## Frozen day-250 curvature and complete annual range discriminator

The [frozen native-step reconstruction](../../benchmarks/results/optimization-continuation/annual-frozen-step-verification.json)
replays all 125 input and tangent-context primal fields bitwise. Independent
long-double volume-weighted profiles agree within `6.83e-13`. The straight full
state/parameter ray has Taylor order 2.00004; its one-step profile remainders at
`3e-7` and `1e-7` are `7.5767e-11` and `8.8545e-12`. This linear carry ray is
separate from the annual log-diffusivity response. The worker costs 82.2 guarded
seconds at 1997 MiB. A verifier's initial incorrect partial-cell-field expectation
is archived; replacing it by the actual nonpartial wet mask changes no model.

The separately admitted [annual range test](../../benchmarks/results/optimization-continuation/annual-curvature-range-verification.json)
reuses the original baseline/Jacobian/covariance after matching all 172 full
model/diagnostic/parameter inputs and flags. Four ordinary annual responses
(1440 new steps, no AD) still fail the unchanged Taylor criterion. Remainders
are `1.3158986e-9` and `7.7822267e-10`, order 0.478114, while all twelve profile
groups pass both scales. The 48.2-second guard peaks at 1352 MiB. This rejects
local curvature range as a sufficient explanation and closes additional smaller
scales under this hypothesis. The annual numerical gate remains open.

A [saved-input EOS derivative comparison](../../benchmarks/results/optimization-continuation/annual-eos-derivative-precision-verification.json)
finds 11–21-fold maximum-error reductions when differentiating the unchanged
stable density-anomaly expression at five preselected neutral inputs. Independent
70-digit two-scale differences check twenty extrema against the extended complex
reference within `1.90e-19`. Scalar coefficient folds match the producer's original
binary64 constants. The first verifier lacked mpmath, and the next recomputed
scalar folds at higher precision; both pre-integration failures and their source
versions are retained. The CPU worker takes 2.0 guarded seconds at 129 MiB and
makes no ocean/AD calls. This sampled result justifies a separate process-local
annual test, not a production change or an annual error bound.


## Native annual EOS arithmetic candidate

The [independent candidate reconstruction](../../benchmarks/results/optimization-continuation/annual-eos-anomaly-verification.json)
checks a separate process-local replacement of only `gsw_drhodT` and `gsw_drhodS`
by native derivatives of the unchanged stable density-anomaly kernel. It preserves
all 172 original model/diagnostic/parameter inputs and carry flags. Native sampled
derivative errors fall below half the original maxima; the tangent primal is
bitwise exact, and the product agrees with the original full annual Jacobian.
The whitened baseline changes by only `1.20e-11`.

All twelve profile difference groups pass at `3e-6` and `1e-6`, but remainders
`1.2853831e-9` and `1.2625151e-9` give order 0.01634, retaining the failed gate.
This sampled EOS improvement is insufficient as a stand-alone annual remedy.
No production change, noisy fit, finer scale or original matrix promotion is
admitted under this hypothesis. The worker executes 1800 ordinary steps and 360
tangent steps, counted as 2160 total primal-equivalent steps, in 154.3 guarded
seconds at the recorded memory peak. The first attempt's unsupported
`inspect.getsourcefile(VerosKernel)` lookup stops before setup/integration after
1.45 guarded seconds. Both producer/specification versions and terminal reports
remain unchanged. The next annual action is a saved-input survey of untested
neutral taper and diffusivity-floor active sets, not another integration.


## Passage physical-front resolution discriminator

The [independent smooth-front reconstruction](../../benchmarks/results/optimization-continuation/passage-smooth-front-verification.json)
verifies a separate fixed40 km C² temperature transition with exact physical cell
averages. All initial tracer inventories, domain/opening/vertical grid/timestep,
geometry and momentum match the retained sharp controls. The original dynamics
and process-local shared-face pressure candidate are unchanged. Initial hydrostatic
forces agree with independent quadrature to `1.35e-19 m/s²`; their continuum
spatial errors are 3.95% and0.95% on5 km and2.5 km horizontal grids. Endpoint tracer
inventories, finite fields, CFL and section-storage checks pass throughout 384 steps.

Paired four-hour transports are 0.12069788 and 0.15822581 Sv, retaining 23.71796%
horizontal discrepancy. Eastward exchange differs 6.49810%, westward 23.71796%.
The matched sharp-front error was 43.21%, so the initial front contributes but
resolving it at40 km is insufficient. The10% gate remains failed in both physical
specifications. The worker takes24.3 guarded seconds at 1096 MiB. Preserve this
completed negative mechanism test and use saved initial forces and time histories
before selecting a new adjustment/geometric hypothesis. No automatic smoother
width, finer grid, optimizer or original matrix promotion follows.


## Sampled neutral branches and a global horizontal-floor bound

The [independent packed-mask/source reconstruction](../../benchmarks/results/optimization-continuation/annual-neutral-sampled-branches-verification.json)
checks all nine source-only NumPy evaluations at archived inputs before days 1,
14 and 250. Neither actual vertical-control sign changes nor horizontal maximum-arm
changes occur there. Each input has 209002 wet maximum stencils on the floor arm.
A stronger first-principles bound applies throughout this exact vertical-only
response. EKE is disabled, native assignment fixes `K_iso=1000`, and monotonic
`tanh` gives `taper<=0.5*(1+tanh(0.25))=0.6224593312`. The tapered coefficient
is therefore at least 377.54 m²/s below the 1000 m²/s floor at every finite slope.
This excludes that maximum-arm switch globally in the stated scope; horizontal
sign evidence remains sampled, and no native-intermediate identity is claimed.
The 1.51-second worker uses 313 MiB with zero ocean/AD calls. Its initial attempt's
inactive partial-field inventory and the verifier's wrapper/kernel lookup failure
are preserved with their exact source versions.

## CPU response admission and independent forward continuation

The first CPU backend worker stops before any integration because newly generated
CPU metrics differ bitwise from the GPU metrics. The versioned next worker restores
the exact full original response input, including all 172 model/diagnostic/parameter
fields and flags, and rebuilds the native fixed matrix from restored geometry.
Its maximum relative coefficient discrepancy against archived GPU diagonals is
`3.5067e-16`. The complete ordinary CPU year agrees with original observations
under the unchanged criterion (maximum normalized difference `2.45e-10`).

The CPU producer propagates the combined JVP's primal, whereas the established
finite-response provider advances the ordinary carry separately. At its first
120-day boundary, 42 fields differ from ordinary execution. Temperature differs
by at most `4.1709e-12 K`; the strict bitwise check fails and stops the worker
before either finite pair. This execution difference is preserved, without
claiming an incorrect derivative or adopting CPU inference. Only field maxima
were archived in that failed attempt, so exact independent replay of its lost
tangent-primal arrays remains open. The valid ordinary baseline and all three
full 125-field boundary arrays are retained.

A separately specified forward-only continuation reuses that baseline and its
bitwise-matched pressure matrix. It measures four new ordinary responses at
existing amplitudes 3e-6/1e-6. Symmetric even curvature contains no AD target and
can test whether ordinary evaluation variability persists on CPU. The old GPU
product is diagnostic only. This necessary test cannot by itself admit CPU
products, noisy fitting or an original matrix case. Its 180-second/4000 MiB/1500 MiB
budget includes 1440 new ordinary steps and no preparation or AD.


## CPU symmetric-curvature decision

The [independent forward-only reconstruction](../../benchmarks/results/optimization-continuation/annual-cpu-curvature-verification.json)
confirms bitwise compatibility of the reused CPU operator and independently
reconstructs its three saved baseline profile sets within `6.83e-13`. Four ordinary
annual responses cost 70.8 guarded seconds at 1315 MiB. Symmetric even remainders
`9.9273920e-10` and `5.9664000e-10` have order 0.463452, failing the unchanged
necessary 1.7-or-1e-10 screen independently of AD. Extended-arithmetic metric
reconstruction changes these norms by less than `9.88e-14`. Old GPU product
comparisons are diagnostic only. The CPU derivative attempt's failed bitwise
replay is not promoted, and its missing raw tangent-primal archive remains open.

This rules out accelerator-only arithmetic as sufficient. The next numerical
candidate forms the actual implicit tracer solves in increment form, using wet
flux differences instead of absolute tracer right-hand sides. It preserves the
ideal conservative backward-Euler equation; floating assembled diagonals need
not sum to one exactly, so bitwise equivalence to the original rounded system is
not asserted. Independent constant, forced, wet-edge and extended conservative
linear-system controls must pass before any full annual experiment. Production
sources, original responses, and all failed gates remain unchanged.


## Native increment precision and complete annual vertical acceptance

The [actual native kernel preflight](../../benchmarks/results/optimization-continuation/tracer-increment-preflight-verification.json)
compares the original and candidate Redi/vertical kernels on archived day-250
geometry and coefficients with constant, near-constant, and forced-gradient
tracers. Candidate constants are bitwise exact; wet/dry/bottom-edge and surface
controls pass. Four near-constant RMS errors improve by factors 2.5–6.4. Independent
70-digit dense solves of 24 columns verify saved extended references within
`9.4e-17`; direct conservative face-flux residuals are at most `2.25e-16`.
Reconstructed rounded-matrix residuals are reported separately. The initial
source transformer mistakes a sliced allocation for a tracer RHS and stops
before candidate evaluation. Both immutable versions and their guards remain.

The separately admitted [full annual comparison](../../benchmarks/results/optimization-continuation/annual-tracer-increment-verification.json)
retains all 172 original inputs and the same ideal physical model. All twelve
profile groups pass at `3e-6` and `1e-6`; candidate tangent primals are exact and
the product agrees with the old Jacobian. Remainders `9.0638446e-10` and
`1.1538090e-10` yield order 1.876208, passing the original vertical gate. The odd
remainders fall to `8.05e-12` and `6.44e-12`. This supports the implicit-tracer
roundoff diagnosis without proving a unique source of every historical failure.
Original source bytes and every prior failed scale remain unchanged.

The next admitted worker reuses this candidate baseline/vertical product,
computes fresh isopycnal and wind products, and tests their declared adjacent
scales and all six unchanged prior responses. It stops before fitting on any
prerequisite failure. A successful forward campaign still requires native annual
reverse/checkpoint validation and affected production regression coverage before
adoption. No original case or noisy inference is promoted by the vertical result.


## Remaining annual columns and weak wind finite differences

The [independent remaining-column reconstruction](../../benchmarks/results/optimization-continuation/annual-tracer-increment-controls-verification.json)
confirms exact candidate primal observations for both fresh products. Isopycnal
remainders `3.4372e-9` and `3.8416e-10` have order 1.99466 and every profile group
passes. Wind's tiny scales3e-6/1e-6/3e-7 pass only10/9/9groups. Its weak first
North Atlantic T/S groups have norms3.09e-5/1.21e-5. Error-times-amplitude remains
roughly6e-13–1.6e-12 while the divided errors grow toward smaller amplitudes.
This is consistent with evaluation resolution, not proof of an incorrect wind
product or global information absence. The physical noise and priors stay fixed.

The stopped worker preserves all products/ordinary arrays and runs no prior
changes or fitting. A new240-second bounded continuation reuses those products,
baseline, helper and exact172-input lineage, and evaluates only the ORIGINAL
specification's0.003/0.001 wind pair. Its larger weak-group signal supplies a
discriminating roundoff-versus-product check without smaller priors or relaxed
thresholds. If it passes, recompute the six unchanged prior changes, then require
the native annual reverse before adoption or inference.


## Wind activity, affine projections and native energy progress

The [original larger wind pair](../../benchmarks/results/optimization-continuation/annual-tracer-increment-wind-verification.json)
fails, as does its [intermediate-scale activity continuation](../../benchmarks/results/optimization-continuation/annual-tracer-increment-wind-mid-verification.json).
Changed convection and ice masks accompany the larger responses. The
[conditioning study](../../benchmarks/results/optimization-continuation/annual-wind-conditioning-verification.json)
records full baseline Nsqr/products and a first-order convection crossing
estimate, without bounding ice. Fixed affine profile coordinates improve local
projection precision but the [corrected saved projections](../../benchmarks/results/optimization-continuation/annual-wind-centered-saved-reconstruction/result.json)
still fail weak groups at 3e-6 with neither mask changing. The 1e-5 pair changes
six ice cell-steps. A shadowed reference in the initial driver is corrected from
saved native fields without repeating ocean steps. Both failures remain.
Stand-alone centering and unchanged scale trials are closed; a salinity-only
advection arithmetic hypothesis has a separate source preflight and awaits native
annual validation. The original covariance, priors and acceptance criteria stay
fixed, and no fit is run.

The [native finite-bank primal reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-primal-v1-verification.json)
passes20 research steps, actual flux/root/energy checks, resolved shear and
conservative two-column transport. The original unfunded native failure remains.
The first derivative stage passes native products and finite comparisons before
a zero-diffusivity factor-projection 0/0 driver error. Independent saved-array
verification and only the missing finite corner are selected next. See the
[formulation decision](neutral-tke-formulation-decision.md#actual-native-multilevel-prerequisite)
for physical convention and remaining scope limits. No global or production
adoption follows.
