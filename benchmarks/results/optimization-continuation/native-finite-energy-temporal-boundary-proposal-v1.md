# Native finite-energy temporal and active-boundary stage, version 1

Status: proposed. No native or AD evaluations are performed by this proposal.

## Evidence and question

The [native primal](native-finite-energy-primal-v1-verification.json),
[strict-branch derivative reconstruction](native-finite-energy-derivatives-v1-saved-verification.json)
and [remaining ordinary corner](native-finite-energy-corner-v1-verification.json)
establish their recorded discrete-map checks. Preserve the original negative
native TKE control and the exact-zero feature-projection failure. None supplies
temporal accuracy of the one-hour process ordering.

The [saved-coefficient diagnosis](native-finite-energy-timescales-v1.json) finds
damping times of 129–158 seconds, maximum `dt*gamma=27.93`, and nominal mixing
demands up to 7.98 times a bank over the original hour. The consuming-flux root
then spends energy on mixing before the implicit dissipation update. Even
perfect positivity and energy conservation can coexist with an inaccurate
partition between potential energy and heat at such a timestep.

The next question is whether that partition and the native state converge over
one fixed physical hour. A separate boundary study checks the discrete policy's
funded/limited transition using physically available resolved shear. Its
one-hour threshold must not be interpreted as a physical transition if the
temporal test rejects that timestep.

## Common-horizon temporal experiment

Use precisely the old `limited-1` native initial field, policy, linear EOS,
Prandtl number 1 and zero shear. Retain the 3600-second endpoint as the original
coarse result. Require the same native initial arrays at every new timestep,
apart from settings that define time integration, with no new preparation.

The timestep rule was frozen from saved coefficients before any temporal run:
require initial `dt*(gamma + nominal_kappaH*Nsqr/E + shear_source/E) <= 0.25`,
round the required step count upward to a power of two, and then halve twice.
It selects **256, 512 and 1024 steps** over exactly 3600 seconds, with timesteps
**14.0625, 7.03125 and 3.515625 seconds**. These are predetermined levels, not
a search for a passing timestep. The old-state rate estimate is not a bound on
later rates; record the maximum actual dimensionless rate and active schedule
throughout every trajectory.

Keep the actual native tracer/friction kernels, finite-bank policy and all
physical coefficients unchanged. Recompute diffusivities, root feasibility and
dissipation every substep. Record cumulative physical shear, actual mixing work,
TKE heat and BE heat, and initial/final TKE. Independently compare cumulative
mixing work with the endpoint linear-EOS PE difference using saved arrays.
This unsheared homogeneous state should keep pressure conversion, advection and
BE kinetic heat zero; verify those pathways rather than resetting them.

Normalize energy-allocation differences by the initial total physical TKE bank.
Predeclare a one-percentage-point budget for the fine-pair changes in each of
PE gain, TKE heat, BE heat and remaining TKE. Require their independent numerical
recovery bounds to be below 0.1% of that initial bank. Compare the two successive
refinement differences and report observed order; require at least 0.8 for this
first-order split method when differences exceed the independently estimated
recovery floor. Below that floor, report the order as unresolved rather than
manufacturing a rate. Retain all profiles, finite-bank checks and original
hourly results, including any failed temporal criterion.

Compare the original hourly allocation with the finest computed trajectory
separately. Agreement of two refined trajectories would establish only the
specified common-horizon numerical scope. A large hourly discrepancy would
reject interpreting the original hourly allocation as temporally resolved,
without invalidating its already verified discrete derivative or budget.

The new campaign has 1792 native evaluations and at most 358400 conservative
column T/S solve pairs. Cap it at 2048 native evaluations, 409600 column pairs,
240 CPU seconds, 2000 MiB process memory and a 1500 MiB system reserve, on four
cores with no concurrent numerical worker. Include compilation and validation
in that wall budget. After a short prefix, record measured remaining cost;
stop rather than silently exceeding the cap. No AD is needed for this stage.
No automatic extra grid of timesteps follows a failure.

## Resolved-shear crossing of the funded/limited boundary

First locate the transition offline from the already saved uniform-column
`limited-1` and `shear_powered-1` states, retaining their one-hour map. Keep the
initial positive TKE, temperature, salinity, Prandtl number and all geometry
fixed. Vary only the nonnegative resolved-shear amplitude `a`.

With fixed Prandtl number, the old-state nominal viscosity/diffusivity does not
depend on `a`. The native implicit friction solve is linear in the initial
velocity, while its physical new-gradient production is quadratic. Therefore

```
B_j(a) = E_old,j + dt*a^2*S_j(1)
a_critical^2 = max over consuming j of
               (W_j(lambda=1) - E_old,j) / (dt*S_j(1)).
```

Use the independent dense native-column reconstruction for `W(lambda=1)` and
the saved amplitude-2 source divided by four for `S(1)`. Exclude nonconsuming
interfaces. Check positive denominators and a unique largest threshold with
a gap resolved against arithmetic error before admitting strict-branch AD.
Archive the estimated threshold and its numerical uncertainty before new native
evaluations. This is a coefficient-based prediction, not outcome tuning.

Evaluate only the four feasible amplitudes
`a_critical*(1±0.01)` and `a_critical*(1±0.001)`. Require ordinary states on both
sides to remain finite, stably stratified and energy-balanced, with actual
`lambda<1` on the predicted limited side and `lambda=1` on the funded side.
Their physical velocity and TKE inputs remain feasible. If the predicted
crossing or unique active interface fails, preserve the result and stop before
AD rather than moving the threshold until a gate passes.

At the two outer points, check one scalar shear-direction JVP and complete VJP
and ordinary differences at the existing 0.001 and 0.0003 log-control scales.
Those perturbations must stay on their own side, with the saved active-interface
gap checked independently. Use the established product and six feature-group FD
tolerances. Compare the shrinking ordinary jumps in T/S, velocity, energy and
factor, and report the two one-sided responses. Do not evaluate or claim a unique
derivative at the transition itself. A kink can be a correct feature of the
constrained policy.

Cap this separate boundary campaign at 16 native evaluations, four AD calls,
4096 column T/S pairs, 120 CPU seconds, 2000 MiB process memory and the same
1500 MiB reserve. Archive input/output and product arrays for independent reuse.

At a sufficiently small timestep the old positive banks may fund every nominal
flux, leaving no funded/limited transition in this control family. That is an
outcome of the formulation and timestep, not a reason to alter physics to
force a kink. The present boundary test deliberately concerns the preserved
one-hour numerical map; physical interpretation depends on the temporal result.

## Claim limits and next decision

The near-exhausted `1e-12` control passes positivity, native equations and the
finite-bank identity. Its PE and resolved-KE changes are smaller than the
inherited bulk-state floating-point recovery bound. Preserve that information
limit rather than claiming relative energy accuracy for the tiny exchanges.

A successful temporal study and feasible two-sided crossing would extend this
small native formulation prerequisite. A failed temporal study calls for a
separately specified coupling/order revision based on the measured partition.
Neither result adopts a turbulence law, supplies nonlinear-EOS work accounting,
or admits global or decadal optimization.
