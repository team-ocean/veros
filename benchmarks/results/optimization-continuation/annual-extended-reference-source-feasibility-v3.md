# Ordinary extended-arithmetic annual reference, source feasibility v3

This source review finds a finite implementation path. It does not establish
extended-arithmetic model parity, numerical accuracy or affordable annual cost.
No arrays, native model steps or AD products were evaluated in this review.
The companion specification records source hashes and the frozen evidence.
Version 2 mislabeled the saved actual perturbations as wind. The localization
producer uses control vector `[0,1,0]` with indices `[8,9,4]`, so these inputs
and their saved ordinary endpoints concern vertical mixing. Preserve that source
review error and use this corrected scope for the implementation.

The original problem uses the 90 by 40 by 15 global setup, GSW EOS, streamfunction
with island constraints, fixed mixing, the recorded nonstable neutral policy,
1800-second momentum steps and daily tracer steps. TKE, EKE and IDEMIX are off.
The original 360-day preparation is a fixed input to the controlled response.
Reuse that exact archived preparation and post-control input. Repeating the
preparation in wider arithmetic would define a different initial condition.

## Smallest reference implementation

Start a separate process with the native NumPy backend before importing core
modules. Native variable assignments and temporary allocations both obtain their
default dtype from `runtime_settings.float_type`. Changing state arrays alone
would immediately downcast later assignments and scratch arrays. A process-local
reference bootstrap can set that private runtime slot to `longdouble` using
`object.__setattr__` after selecting NumPy and before any core import. This
deliberately bypasses the public float32/float64 validator. Keep it isolated,
record the bypass, and verify every floating state, diagnostic and scratch result
at runtime. It creates no public runtime support. An alternative patch to only
the state setter is insufficient.

Construct a native `VerosState` using `get_default_state`, the global setup's
metadata and research-variable declarations. Instantiate a small ordinary
`GlobalFourDegreeSetup` subclass through the base constructor, call metadata
declarations only, restore all archived settings, set `nmonths=12` and derive
`isle` from the saved island-array shape before `initialize_variables`. Restore
every model field, diagnostic field, parameter, integer and failure flag from
the complete snapshot. Cast binary64 fields losslessly into long double and
check exact round trips. Preserve inactive time slots and the archived absolute
clock, rather than resetting the seasonal phase. Do not call setup, grid/EOS
initialization, island initialization, forcing-file readers, `ResearchOcean`,
`PreparedIntegrator` or a JAX response provider.

Copy the research forcing callback by a hash-checked AST transformation. Bind
`jnp` to NumPy and replace only the chained `.at` surface-weight zeroing with
native `update` operations. Preserve the global setup's existing
`set_forcing_kernel`, monthly interpolation, ice inequalities, eligible-surface
mean removal, seasonal cosine, masks and accumulated heat/salt inputs. The TKE
branch is inactive in these settings and must remain inactive. A clone of the
full research constructor would needlessly recreate JAX setup and preparation.

Use the unchanged native `VerosSetup.step` and `_step_dynamics` ordering with
diskless output, the recorded inactive diagnostic schedules and no plugins.
Restore diagnostic containers even though their accumulators are inactive.
The native step checks sanity, updates the GM streamfunction diagnostic and
rotates all three time indices. Inject the reference linear solver through the
existing `state._linear_solver` hook. Do not use tracing context, which imports
JAX in routine dispatch. Keep failure/status checks explicit in the host driver.

Three solver paths need attention:

1. `operators.solve_tridiagonal_numpy` calls binary64 LAPACK `dgtsv`. Replace its
   exported callable and the already imported `utilities.solve_tridiagonal`
   binding with a vectorized long-double Thomas elimination over the vertical
   index. Preserve `utilities.solve_implicit`'s bottom-edge substitutions, wet
   masks and zero dry output. Set each wet-column bottom subdiagonal and top
   superdiagonal to zero, and use identity dry rows. Record every pivot and
   independent componentwise residual. The active friction and tracer matrices
   are diffusion M-matrices, but verify positive pivots from actual coefficients;
   stop on failure rather than assuming no-pivot elimination is universally safe.
   An independent small pivoted long-double dense solve checks wet profiles,
   including single-wet-cell and constant-tracer/source controls.
2. Native SciPy barotropic assembly, RHS and solution are binary64. Preserve the
   *archived complete CPU native preconditioned operator* A64 and RHS scale exactly, including
   cyclic wraps, identity rows, island boundary mask and default boundary values
   from the predicted `dpsi`. Evaluate A64 and its residual in long double. A
   one-time binary64 sparse LU is only a correction preconditioner. Normalize
   each RHS, accumulate all corrections in long double, recompute the extended
   residual, and stop after six corrections if it fails the frozen residual
   criterion. Preserve the native physical residual gate as well. Matching the
   archived diagonal stencil must precede any replacement solve; rebuilding its
   coefficients in wider arithmetic would mix coefficient changes with the
   intended evaluation experiment. Record any rebuilt-coefficient discrepancy
   separately. No convergence claim follows solely from a small double residual. The complete
   CPU operator differs from the archived GPU diagonals by a measured relative
   3.5067e-16. GPU diagonal archives omit its RHS scale. Qualify this feasibility
   composition accordingly unless a separately admitted zero-model constructor
   replay recovers the original full GPU coefficients bitwise.
3. `solve_stream.barotropic_velocity_update` also calls `npx.linalg.solve` on
   `line_psin[1:,1:]`. A long-double dense LAPACK call is not an available native
   route. Source-transform this single solve call to an independently checked
   pivoted long-double elimination. Keep the archived island basis `psin`,
   `line_psin` and island-1 gauge fixed. Check the dense equation and the physical
   island line-integral residual. TDMA and barotropic refinement alone would miss
   this active solve.

Keep all other native kernels and their Python binary64 scalar constants.
Their array arithmetic then promotes to long double. Replacing decimal literals
with higher-precision decimal constants would introduce a second change. Leave
the original absolute tracer kernels in this independent reference; preserve
the failed float64 increment and advection experiments as separate evidence.

## First admission: five native ordinary calls in total

Freeze the driver and solver preflights before admission. Kernel-level checks
and metadata restoration share the wall/memory budget below. They use no AD.

1. Restore the original baseline complete input before relative day 250 in
   binary64. Run one ordinary NumPy native step, using the archived A64 equation
   with the already investigated binary64 sparse-LU solve, native binary64 TDMA
   and island solves. Compare all model/diagnostic/flag fields to the archived
   native baseline endpoint. The default SciPy absolute `atol=1e-8` must not
   replace the native compiled solver's RHS-relative accuracy. This exposes
   callback, schedule, dispatch and NumPy/JAX
   differences before attributing them to wider precision.
2. Restore the same baseline input losslessly in long double. Run one native
   step with the three reference solves and save every complete output field.
   Independently verify all active linear systems, branch predicates, forcing,
   inventory budgets and the original observation primal tolerance.
3. Restore the archived actual plus-vertical-mixing input before day 250 at `+1e-6` and run
   one long-double step. Compare its complete endpoint to its archived ordinary
   endpoint and record every ice/convection/neutral predicate difference.
4. Do the same for the archived vertical-mixing `-1e-6` input. The three inputs contain propagated
   annual vertical-mixing state differences. Their one-step comparison is a feasibility check,
   not a fresh annual derivative or a substitute for the twelve-group gate.
5. Advance the extended baseline endpoint once more. This checks ordinary carry
   reuse, time rotation and the next forcing phase without reinitialization.
   Archive both baseline carries and all solver work. No extra trajectory or AD
   run follows automatically.

Use at most five full native calls, 90 CPU seconds, 1500 MiB process memory,
1500 MiB system reserve, four cores and no concurrent numerical worker. Save
setup, source-transform, sparse factorization, forcing, dynamics, TDMA, island,
barotropic refinement, projection, validation and I/O times separately. Report
each native call, correction count, dtype and peak memory. A 90-second cap is an
initial ceiling, not a prediction of measured cost. Stop at the first source,
dtype, missing-input, pivot, residual, branch, primal, memory or time failure.
Preserve every failure and completed endpoint. No annual work is admitted here.

The original binary64 and extended endpoints need not be bitwise identical.
Retain per-field maximum/norm/location differences and exact integer/mask checks.
Use the existing observation replay criterion `rtol=1e-10, atol=1e-9`. Do not
silently reinterpret that as an already established tolerance for all 125 native
fields. A field discrepancy that changes the active physical map or violates an
existing equation/budget is a blocker even if projected observations are close.

## Annual admission after measured feasibility

Only a successful source/solver/primal preflight can support a separate cost
admission for baseline and original `±3e-6`, `±1e-6` wind responses: 1800 new
ordinary native steps over five independent 360-day responses, with no new AD.
Use the complete original day-1 response input, including its binary64 derived
EOS values, diagnostics and absolute prepared time. In this wind-only control
family the source control map leaves all initial physical fields unchanged;
only the affine prescribed wind field changes. Prove that statement by source
audit and archived baseline/plus/minus payloads. Construct the Southern Ocean
boolean wind support from frozen coordinates/masks using the original source
and preserve `0.02`, amplitudes and all original scalar values as their exact
binary64 constants promoted losslessly. Do not re-evaluate initial EOS or
preparation in extended arithmetic.

Derive the annual resource request from measured maximum steady-step and solver
costs, five restorations and observation/validation cost with a declared margin.
The short test cannot measure a full-year speed or guarantee later refinement
convergence. If the estimated cost is too large, admit a separately specified
bounded prefix before the remaining horizon, with full-carry reuse. Do not
declare the reference impossible merely because the first cost is high.

Project profiles and affine differences, then solve the archived whitening
triangle in long double with an independently checked substitution. SciPy's
ordinary triangular helper must not silently downcast those differences. Retain
the exact observation scales, covariance, noise, priors, twelve groups,
`1e-8 + 2e-3*norm` FD criterion and original Taylor criterion. Compare with the
archived native wind product after source/input lineage verification. Report
all annual branch schedules, precision floors and failures. A passing reference
would resolve that specific forward-reference question; it would not by itself
adopt extended precision or admit inference from an unsupported native path.
