# Differentiable research acceptance demos

Forty-four executable experiments define acceptance criteria for scientific uses
of Veros AD. Unmet criteria are reported as failures.

The [optimization capability matrix](MATRIX.md) adds 35 scientific cases covering
all seven tasks across local, trajectory, equilibrium, seasonal, and statistical
responses. It records research-question coverage, numerical API contracts, and
criteria for unresolved studies. Export it with `--matrix`, run it
with `--demo matrix`, and select cells using `--task` and `--response`.

The seven focused scientific cases are bathymetry optimization, forcing
response, joint state/forcing estimation, mixing calibration, observation
design, closure learning, and equilibrium sensitivity. Gradient-horizon and
checkpoint-replay cases exercise shared infrastructure. The closure and
equilibrium experiments are explicitly column prototypes using Veros' TDMA
primitive. Their results do not establish global ocean closure learning or
equilibrium sensitivity.

## Running

Use a Python environment with Veros' JAX dependencies installed, from the
repository root:

```sh
python -m benchmarks.ad_demos --list
python -m benchmarks.ad_demos --mode smoke --output /tmp/ad-smoke
python -m benchmarks.ad_demos --mode acceptance --output /tmp/ad-acceptance
python -m benchmarks.ad_demos --demo forcing_response --setup global_4deg \
  --mode acceptance --output /tmp/ad-global-forcing
```

Each case runs in a fresh serial process with a timeout. The parent continues
after failures and exits with a nonzero code if any case fails, errors, or
times out. Each experiment produces a JSON report and a log. `summary.json`
collects all results. JSON retains measured values, tolerances, failed checks,
configuration, versions, elapsed time, and process peak RSS where available.
The guarded runners also accept `--device gpu`. Run GPU jobs with a CUDA-enabled
JAX environment and the native CUDA TDMA extension. Select the device using
workload measurements; small basin cycles can be faster on CPU.
Checks are saved incrementally so completed measurements survive a timeout or
process failure. Nonfinite measurements serialize as `null` and fail checks. A
previous report is removed before rerunning its case. Supply a separate output
directory for each configuration you want to retain.

Reports also retain dependency versions, CPU affinity, source fingerprints and
source snapshots, native-extension fingerprints, seeds, and local asset hashes.
Physical source and extension fingerprints follow the imported Veros package,
including runs that load a frozen package outside the checkout.
Executing matrix cases record their model settings and preparation time. Inverse
reports distinguish optimizer stopping from numerical rank and observation
strength. These diagnostics do not change the scientific checks.

Perturbation optimizers save completed stages, accepted iterates, and evaluated
constraint control/value/gradient pairs through callbacks without additional
numerical evaluations. The host descent and constrained solver accept an
explicit `value_and_grad_fn`; `forward_value_and_grad` assembles a scalar
gradient from sequential JVPs for measured small-control workloads. Their default
derivatives and the independent response audits retain reverse products.

Statuses distinguish `passed`/`failed` acceptance runs from
`smoke_passed`/`smoke_failed`, execution `error`, and `timeout`. **A smoke pass
is not scientific acceptance.** The focused ocean fixtures use six smoke steps
and default to 30 days for acceptance, with a minimum-window check. `--steps`
overrides the integration length without bypassing that check. Matrix cases use
the preparation and response windows in [MATRIX.md](MATRIX.md), including
annual and ten-year trajectory experiments. These acceptance windows still
require scientific validation. The column closure acceptance window is 96
steps, with a four-times-longer held-out rollout. Column equilibrium acceptance
uses 512, 2048, and 8192 daily steps to test convergence to the adjusted state
and its sensitivity.

Small ACC runs use an 8 × 8 × 15 grid and 600-second momentum/tracer steps. This
is a numerical fixture with a restricted geographic domain, not a realistic ACC
simulation. Global runs retain the stock 90 × 40 × 15 grid and its 86400-second
tracer/1800-second momentum timesteps. Global setup needs its external assets.
`--spinup-steps` advances the starting state before constructing controls and
records its initial time. This state is held fixed during differentiation.
Spinup parameter dependence is not included.

Initial-temperature controls update all three tracer slots and recompute density,
stratification, and enthalpy fields. Velocity and tendency histories remain fixed.
The control does not construct a dynamically balanced initial state.

`--physics default` preserves enabled setup physics. `--physics fixed` disables
TKE/EKE/IDEMIX and uses constant mixing as a separate controlled experiment.
Its background vertical diffusivity is set to `1e-5` m²/s so positive log-scaled
calibration controls have a nonzero baseline.
Neutral and skew mixing stay enabled. Results from this configuration do not
validate the default parameterizations. The forcing kernel handles inactive
TKE, allowing global fixed-mixing experiments to initialize. `--device gpu` selects GPU execution.
`--tke-policy positive_diffusion` enables an experimental turbulence
discretization through `enable_tke_positive_diffusion`. It combines implicit
positive-part diffusion and damping, a surface energy constraint, and continuous
global allocation of numerical work. The stored interior energy can remain
negative after forcing and advection. The setting is off by default. Reports record the selected policy explicitly.
PyOM transfer rejects the enabled policy because its Fortran model does not
implement these equations.


Finite-response matrix cases accept `--checkpoint-storage device` to keep RAM
state checkpoints on the compute device. Storage limits count the checkpoint
payload. Compilation, live fields, and allocator reservations also use memory.

Use `--reverse-backend-optimization-level 0` to disable backend optimization for
the checkpoint reverse executable. This option addresses a verified GPU
discrepancy in the adjoint of the tracer tendency history. The same compiler
option is available through `CheckpointedIntegrator(reverse_compiler_options=...)`.

These experiments initialize no MPI communicator, including in MPI-enabled
installations. `--timeout` sets a per-case limit in seconds (default 600).

## Prepared mixing-column events

`prepared_column_events.integrate` computes energy and mean mixing moments for
prescribed column coefficients. `differentiable_moments` exposes the five fields `(end,
mean, mean_mu, mean_kh, heat)` to reverse AD. Both require JAX float64. This
experimental component covers positive, stably stratified columns with free mixing
length, uncapped viscosity and no upward branch crossings. Check `status == 0` before
using a result. The interval guard uses roundoff-expanded bounds rather than validated
interval arithmetic. Reverse propagation supports at most 16 scaling stages and returns
nonfinite derivatives beyond that limit.

Inputs `N`, `M` and `Q` are stratification (s⁻²), squared shear (s⁻²) and a Metzler
transport matrix (s⁻¹). `bg` is background diffusivity (m²/s), `fraction` its funded
share and `ratio` the tracer/momentum clock ratio. `energy` is m²/s². `previous` and
`eke_rate` are lagged shear production and available donor power per mass (m²/s³). `h`
is layer thickness (m), `total` momentum time (s), `ck` and `ce` mixing constants,
`mxl_min` minimum length (m), and `mu_floor`/`mu_max` viscosity limits (m²/s).

The reference fixture contains a 14-level `global_4deg` column and independent 80-digit
values and variations. It verifies prepared-input derivatives, including native Prandtl
branches. Coupled-state derivatives, physical source ownership and global transfer
require separate validation.

```sh
JAX_PLATFORMS=cpu python -m pytest test/prepared_column_events_test.py --backend jax
```

## Native column preparation

`prepared_column_native.prepare` constructs event arguments from carried temperature,
salinity and velocity fields, mean viscosity and diffusivity. It uses native residual-
form CN diffusion and a fixed eight-point EOS5 density-differential integral.
`conditional` evaluates the resulting mean residual without solving for its zero.

`high` and `low` have shape `(4, n)` in T/S/U/V order, with at least two wet levels.
`mu` and `kh` are length-n mixing coefficients, with zero top diffusivity. `h` gives
tracer-layer thickness, `d` interface distance and `width` energy-cell quadrature width,
all in meters. `pressure` is in dbar. The remaining inputs supply the event quantities
above, the two clocks, gravity, reference density and the energy-transport factor
`alpha_tke`.

Reverse differentiation composes `prepare` with `differentiable_moments`. The reference
fixture checks preparation and conditional-moment derivatives against independent
80-digit variational equations. Conditional off-root points verify derivatives of the
mean equations. The solved physical-response example below checks the adjustment
of the mixing means to incoming turbulent energy.

```sh
JAX_PLATFORMS=cpu VEROS_USE_SPECIAL_TDMA=0 python -m pytest test/prepared_column_native_test.py --backend jax
```

Set `VEROS_USE_SPECIAL_TDMA=1` to check the compiled solver when its extension is built.

## Self-consistent column response

`prepared_column_response.linear_response(args, weights)` computes the local
implicit response to a uniform log change in incoming turbulent energy about an
accepted mean solution. `args` follows the positional order of `prepare`, and
`weights = rho0 * area * width * dt_tracer` gives mixing work in joules. The helper
returns the mean Jacobian, adjusted mean response, observation tangents and work
calculated by direct and adjoint linear solves.

Use that reference Jacobian for a bounded nearby physical solve:

```python
from benchmarks.ad_demos.prepared_column_response import linear_response, solve

local = linear_response(args, weights)
beta = 0.001
point = solve(args, weights, local["jacobian"], log_energy=beta,
              initial=beta * local["log_mean_response"])
```

The solve accepts only certified event results, mean residuals below `1e-13`,
and work consistency and consecutive-solve changes below `0.01` J. Its default
limit is sixteen evaluations. The fixture checks four signed physical changes,
independent moments and energy calculations, second-order Taylor behavior and the
finite mixing prediction. The tested scope is one short actual column response.
Full Veros timesteps, broader physical controls and global source policies remain
unverified. These host helpers provide explicit linear solves rather than an AD
rule for the converged root.

```sh
JAX_PLATFORMS=cpu python -m pytest test/prepared_column_response_test.py --backend jax
```

## Native column energy observations

`prepared_column_energy.observers` returns finite dynamic-enthalpy change, its
conservative flux form, nonlinear conversion and mixing work, all in joules.
It integrates native enthalpy derivatives along the carried tracer increments.
Inputs are CN increments, mean diffusivity, midpoint stratification, paired old
fields, interface distances, pressure, tracer time, tracer-cell masses,
`rho0 * area`, and the mixing-work weights defined above.

The independent fixture uses actual-pressure density integrals for both values
and variations. Tests include reverse propagation through native preparation and
the implicit mixing equations, four physical trials, and finite prediction checks.
The energy-variation precision budget equals the declared energy-recovery ceiling;
the mixing-work precision criterion remains `0.01` J. This verifies the energy
observations for the same short column response and physical assumptions.

```sh
JAX_PLATFORMS=cpu python -m pytest test/prepared_column_energy_test.py --backend jax
```

## Viscosity in friction-history normalization

`prepared_column_events.integrate_floored_history` is an explicit experimental
alternative to the native raw-viscosity convention. It divides stored friction
power by `max(mu_floor, raw_viscosity)` when forming the Richardson number. Thermal
diffusivity still uses the raw turbulent coefficient. The argument order, units
and positive-energy, free-length and inactive-cap requirements match `integrate`.
Use `differentiable_floored_history_moments` for its reverse derivative. The floored
calculation resolves certified transverse crossings in either direction. This
allows growing turbulent energy to carry viscosity or thermal diffusivity across
a mixing threshold.

Independent fixtures cover an active-mixing column at 170°E/54°S and a floor-bound
column at 98°E/2°S with carried friction history. Incoming-energy variations and an
analytic intermediate-Prandtl branch check the derivatives. A four-level profile
at 98°E/66°S checks moments and mixing-work derivatives through upward crossings.
The native convention uses `integrate` and `differentiable_moments`.
This alternative has not been adopted for full Veros timesteps or global runs.

## Mixing with supplied preceding shear

`prepared_column_events.integrate_preceding_shear` takes squared vertical shear
from the preceding momentum step in s⁻². It uses this shear directly to form
the Richardson number during one phase with a constant source rate.
`differentiable_preceding_shear_moments` provides the reverse derivative.
For consecutive phases, pass the ending turbulent energy into the next phase.
The caller supplies the phase durations, apportions available work and checks
the complete tracer and mechanical energy budget.

`integrate_preceding_shear_halves` records separate viscosity and tracer moments
on either side of a fixed midpoint. Both halves use the same phase coefficients
and source. The second starts with the first half's ending energy. Use
`differentiable_preceding_shear_half_moments` for the reverse derivative through
that energy handoff.

## Paired advance with shared friction work

`prepared_pair.solve` advances two adjacent, complete wet tracer columns using
their staggered momentum faces. It predicts viscosity from an early half-step,
then uses the mean of the initial and predicted viscosity in full-step momentum.
The implicit tracer step receives early friction work and the remaining credit
in two phases. Each owner receives half the work at a shared face.

Supply the initial tracer and turbulence fields, staggered face geometry, preceding
squared shear, and finite eddy reservoirs. Supply each wet face once and hold its
exterior viscosity fixed. Both columns require positive energy, stable
stratification, free mixing length and inactive viscosity caps. The call returns
the finished tracer states, remaining eddy energy, face velocities and work ledger.

`prepared_pair.solve_prospective` estimates the timing of friction work from
three quarter-step forecasts and a tracer solve with four work phases. It
integrates the forecast viscosity over eight windows, advances momentum across
those windows, and supplies each window's resolved work to the final tracer and
turbulence solve. Chain intervals with the returned `columns` and `faces`.
The result includes each forecast, the corrected tracer solves and the assigned
friction work. The same wet geometry, fixed exterior and mixing restrictions
apply.

`prepared_pair.solve_tracer_tangent` takes an accepted tracer solve and directions
for both compensated tracer parts, incoming turbulent energy, squared shear and
ordered work rates. It differentiates the implicit root with the wet geometry
and finite eddy supply held fixed.

`prepared_pair.solve_momentum_tangent` takes the opening face velocities and
column viscosities with their directions. It differentiates the resolved face
velocities, allotted friction work and outgoing squared shear. Exterior
viscosity is fixed.

`prepared_pair.solve_prospective_tangent` takes the accepted result of
`solve_prospective` and directions for the opening columns and face velocities.
It returns the changes in corrected tracer work and the state carried forward.
Use the returned column and velocity directions with the next forward result
to differentiate consecutive intervals.

## Empty-column startup

`prepared_column_startup.integrate_empty` advances moments from exactly zero
incoming turbulent energy and zero source history, using the event argument order
plus the work weights. The calculation requires stable stratification, viscosity
at its floor, a Prandtl number of ten, and turbulence-driven diffusivity below the
background profile. Captured mechanical and finite EKE power fund the mixing.

A comparison bound limits the effect of the native minimum mixing length during
startup. Status zero requires that bound and the numerical energy residual to fit
the original moment, `0.01` J work and `500 * eps` energy-bank criteria. Equilibrium
bounds check that viscosity, thermal and geometric branch limits remain inactive.
The equilibrium envelope includes rounding in supplied and consumed power.
These checks use roundoff-expanded arithmetic. Callers must check `status == 0`.

`prepared_column_startup.solve(args, weights)` solves nearby thermal mixing means
using the native preparation argument order. Viscosity must remain at its floor.
The host fixed-point iteration stops after sixteen evaluations. Acceptance requires
the mean residual, mixing-work consistency and physical energy balance, including
the bounded startup error, to meet their precision limits. Two eligible evaluations
must agree on work within `0.01` J. The returned observations contain the CN fields
and energy moments. An uncertified input or an exhausted solve raises an exception.

The fixture checks one actual zero-start column, its source withdrawal, native
CN/energy calculations, independent startup bounds and four signed initial-velocity
trials. Only forward moments and physical solves are supported here. Sensitivities
and later source-history updates require separate checks.

```sh
JAX_PLATFORMS=cpu python -m pytest test/prepared_column_startup_test.py --backend jax
```

## Scientific cases

| Case | Controls and observations | Required behavior |
| --- | --- | --- |
| `bathymetry_optimization` | A 20 m sill-depth mode in an 8 × 10 × 4 basin with partial bottom cells, constant mixing, stable stratification, and surface pressure. Synthetic sea surface height and surface velocity sensors. | AD, finite-difference, and Taylor checks pass. Training misfit falls by 90%. Maximum depth error is below 1 m. A double-length held-out trajectory improves by 50%. RAM/disk replay gradients agree. |
| `forcing_response` | Two latitude cosine patterns, each with zero wet-area mean and unit area-weighted RMS. 20 W/m² per unit control. Objective is regional heat-content change, in joules, normalized by an imposed heat-input scale. | AD checks pass. A projected update increases regional heat content. Control norm stays below one. Both prescribed and actually applied added flux remain globally balanced. |
| `state_forcing_twin` | A 1 K upper-ocean initial-temperature mode and two flux modes. Synthetic regional T/S profiles and section transport at three times. Fit the first two times and hold out the last. | Training misfit falls by 90%. Held-out misfit falls by 50%. Scaled controls recover within Euclidean distance 0.15. Failure of recovery can expose an unobservable control or insufficient optimization. |
| `mixing_calibration` | Positive log-scaled `c_k`/`c_eps` with TKE, or `kappaH_0`/`K_iso_0` with fixed mixing. Fit regional T/S profiles and transport against a known-parameter trajectory. | Training misfit falls by 90%. Double-length rollout error falls by 50%. Log-parameter recovery error is below 0.1. |
| `observation_design` | Whitened observation Jacobian of the twin experiment. A unit Gaussian prior on scaled controls. Greedy selection targets the first flux-mode variance. | Transpose identity and finite perturbation prediction hold. Observations reduce target variance by 20%. Smallest Jacobian singular value exceeds 0.1. A sampled local posterior reproduces its predicted variance. |
| `closure_learning` | Conservative implicit column diffusion with positive face diffusivity `1e-3 * exp(z0 + z1 * tanh(dT/dz / 0.02))`, in m²/s. | Training misfit falls by 90%. A different initial profile and four-times-longer rollout improve by 50%. Diffusivity stays positive. Column heat is conserved. Parameters recover within 0.15. |
| `equilibrium_sensitivity` | A diffusively coupled column with bottom heat input and 30-day surface restoring. Compare a stationary TDMA solution, a residual-equation adjoint, and finite adjustment trajectories. | Stationary residual is below tolerance. Adjoint and solver AD agree. Adjusted objective and its gradient converge to equilibrium within `1e-4`. |

The ocean observation operator uses interior wet-cell volume weights, excludes
halos, and computes upper-1000-m meridional transport in Sv at the middle
V-grid section, including partial-layer overlap. It is not a density-binned
overturning diagnostic. The focused inverse fixtures generate synthetic truth
with the same model. Matrix closure and grid-design cases instead require
independently refined Veros references. Passing demonstrates the
numerical workflow under those assumptions, not performance against real
observations or model discrepancy.

The twin/design uncertainty scales are 0.05 K for temperature, 0.02 g/kg for
salinity, and 0.5 Sv for transport. Mixing calibration instead normalizes each
observation by its truth/baseline difference, floored at `1e-4` in that
observation's units. These explicit numerical fixtures need reassessment before
using real data. Observation-design covariance is a local linear-Gaussian
calculation, not a validated nonlinear posterior.
Its small Jacobian is assembled from individual JVPs, so this experiment does
not require batching support in every numerical primitive.

Global added flux is applied after the stock forcing calculation and blocked
where the combined flux would cool water below the setup's -1.8 °C ice threshold.
Ice blocking can break the prescribed zero-integral flux budget. The applied
budget check intentionally exposes this. The heat budget check covers the added
flux, not the entire ocean heat budget or density-related energy conversions.

## Shared validation

`gradient_horizon` checks up to three increasing lengths up to the requested window.
Each length compares primal values, forward/reverse directional derivatives,
central differences at five perturbation scales, Taylor remainders, and an
actual finite descent step. It starts from the configured state. Repeat with
other spinup lengths and forcing/physics configurations before asserting a
supported horizon. It does not choose a model-wide horizon from one objective.

The Taylor check requires an observed order between 1.7 and 2.3 in at least one
resolved interval, or all remainders below `1e-9 * max(1, abs(loss))` for a
response whose curvature is unresolved at the tested scales. This also admits
affine objectives. Central differences must agree at two or more scales.
If the original five scales do not resolve agreement, the sweep adds four
smaller scales down to `1e-6` with the same tolerance. Reports retain every
measurement and the number of matches in the original sweep.
For a diagnosed narrower branch, programmatic response configurations can set
`gradient_finer_scales` to an explicit tuple of additional perturbation sizes.
Those pairs run only if the existing plateau or Taylor check fails, retaining
all earlier measurements and the same tolerances and two-scale requirement.
Branch-dependent objectives may fail these conditions. The report retains
the measurements and failed checks.

`checkpoint_replay` compares composed AD with RAM/disk replay using one or two
RAM slots. It checks loss, control-map VJP, runtime parameter gradient, and storage
budgets. It uses a terminal objective. Diagnostic-window replay is covered
separately in `test/checkpointing_test.py`.

The bathymetry case uses the partial-cell API described in
`doc/tutorial/differentiation.rst`. It runs its own basin fixture independently
of `--setup` and `--physics`, starts from rest, and rejects nonzero spinup.
Its acceptance window is 96 steps at 300 seconds, or eight hours. The held-out
trajectory is sixteen hours. These lengths test the inverse workflow rather
than a general ocean sensitivity horizon. Observation residuals use one
truth/baseline response scale per sensor type, floored at `1e-8` in that type's
units. Geometry changes retain initial concentrations and zero velocity
histories. The experiment checks local fixed-topology depth controls. It does
not validate moving coastlines or global bathymetry estimation.

The default neutral-slope policy is unchanged. `--neutral-policy nonstable`
selects zero slope at nonstable and surface quadrature stencils through
`enable_neutral_nonstable_zero_slope`. Stable stencils retain their original
formula. This opt-in discretization requires its own forward and derivative
validation.
Distinguish runner and import errors from numerical or scientific failures.

## Pytest acceptance lane

Ordinary tests check the harness without requiring the scientific cases to pass.
The expensive acceptance lane is opt-in:

```sh
python -m pytest test/ad_demo_test.py --backend jax
VEROS_RUN_AD_ACCEPTANCE=1 python -m pytest test/ad_acceptance_test.py
```

`VEROS_AD_SETUP`, `VEROS_AD_PHYSICS`, and `VEROS_AD_TIMEOUT` select the acceptance
configuration. Column cases retain their column scope regardless of the ocean
setup selection. Matrix cases require global geometry in acceptance mode and
include explicit failures for missing ocean closure, adjustment, statistical,
and geometry capabilities when unavailable. Existing column fixtures retain their smaller scope.
Ordinary coverage tests and response-contract tests are in `test/ad_matrix_test.py`.

## Profiling and finite responses

The opt-in profiler requires `psutil`. It measures terminal checkpoint adjoints,
streamed per-step tangents, and finite differences independently of the matrix
observation adapter. Horizons and preparation are timestep counts. A stock
global 4-degree tracer step is one day; global profiles require `--global`.

```sh
python -m benchmarks.ad_demos.baseline --lane profile --global \
  --horizons 1 7 30 --preparation 0 30 --objectives heat transport \
  --output /tmp/ad-global-profiles
python -m benchmarks.ad_demos.baseline --lane diagnose \
  --output /tmp/ad-inverse-diagnosis
python -m benchmarks.ad_demos.m1 --lane matrix --setup global_4deg \
  --mode acceptance --spinup-steps 360 --neutral-policy nonstable \
  --timeout 43200 --output /tmp/ad-finite
```

Guarded runners enforce process-tree memory limits, a system memory reserve,
and per-worker timeouts. Resource stops retain completed measurements and their
stopping reason. A `measured` profiling status does not imply passing numerical
checks. Use `--products tangent` or `--products finite_difference` to measure
stages in separate processes and `--fd-epsilons` to select perturbation scales.

Local and trajectory matrix cases use host checkpoint adjoints and streamed
JVPs. Observation cotangents pass backward through each observation boundary,
including initial-state and runtime-parameter controls. `--ram-checkpoints` and
`--disk-checkpoints` select storage slots. Observation carries and compiled
executables also consume memory outside those slots. Small-control Jacobians
share each timestep's primal linearization across columns.

Trajectory perturbation objectives use `Response.terminal_feature` for affine
functions of the final observation. The factory compares forward and replay
counts for complete and segmented checkpoint traversals. The count comparison
does not predict wall time or disk I/O cost.

Inverse cases use scaled Gauss-Newton with backtracking, a physical control-norm
constraint, and up to three starts. Noise-free synthetic recovery uses an
unregularized objective. The analysis solver also supports Gaussian priors.
Perturbation cases restore feasibility before minimizing control cost and
report stationarity, complementarity, and failed searches. A failed bounded
search does not certify infeasibility. Observation design accepts correlated
errors and measurement costs, then checks a nonlinear ensemble against future
transport.

## Adjusted responses and independent references

The `adjusted_basin` fixture has an 8 × 10 × 4 Cartesian grid, nonlinear
equation of state, neutral/skew mixing, tracer restoring, and momentum damping.
`study` mode runs scientific windows on this configuration. Global acceptance
retains its stock-grid requirement.

```sh
python -m benchmarks.ad_demos.m2 --setup adjusted_basin --physics fixed \
  --neutral-policy nonstable --output /tmp/ad-adjusted-basin
python -m benchmarks.ad_demos.m1 --lane statistics --output /tmp/ad-statistics
python -m benchmarks.ad_demos.m1 --lane reference --output /tmp/ad-reference
```

Adjusted responses solve a full prognostic residual and implicit sensitivities
using per-step products and checkpoint adjoints. Eligible CPU cycle segments
use shared eight-step pullbacks and outer checkpoints every thirty-two steps.
Eligibility requires a length divisible by eight and enough RAM slots for the
stored carries plus eight carry-sized reverse-tape slots. Other segments use
binomial replay. Statistics require explicit `invariant_periodic` selection and
independent forward comparison. They do not estimate chaotic ocean response.

The tracer closure augments implicit vertical diffusion with carried weights.
Independent refined runs provide matched-state process corrections and rollout
targets. Reference generation preserves physical boundary faces and records
coarse/fine coordinates and widths. Fitting rejects unresolved alignment.

The geometry provider compares finite endpoints, equilibrium fields, and matched
phases of a stable periodic orbit on independent native grids. Statistical
geometry requires a declared `invariant_periodic` method and independently
initialized forward climates. Comparison uses exact spherical areas while
native model budgets retain their original metrics. Grid-design products can
use the complete streamed control Jacobian and its explicit transpose.
Provider availability alone establishes no global or annual scientific result.

The statistics lane includes stable and expanding systems. Density-response
and shadowing benchmarks compare products with analytic formulas and independent
forward ensembles. These experiments do not select an ocean statistical
estimator. Generated JSON reports under `benchmarks/results/` are ignored by Git.
