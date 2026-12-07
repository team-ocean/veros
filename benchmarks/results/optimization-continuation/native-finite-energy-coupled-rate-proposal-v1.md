# Coupled decay and mixing: saved-data feasibility proposal

Status: proposed; no model, derivative, or root solve is performed here. This is
an experimental formulation, not established Veros physics or a revision of the
original finite-energy policy's failed hourly temporal check.

The verified common-hour refinement shows that the original hourly sequence
spends too much of the finite bank on mixing before dissipation. Reversing that
sequence would favor dissipation instead. A competing-rate treatment may reduce
this ordering error, but the saved evidence does not yet show that it is accurate
or even uniquely defined for the coupled column.

For an unsheared, stable, linear-EOS test with initial bank `E_j > 0`, frozen
nominal diffusivity `k_j` and dissipation rate `gamma_j`, consider a mean-bank
fraction `f_j` and postmixing stratification `N_j(f)` from the actual implicit
tracer solve. A candidate satisfies

```
q_j = dt * (gamma_j + k_j * N_j(f) / E_j)
f_j = -expm1(-q_j) / q_j
E_new,j = E_j * exp(-q_j)
heat_j = dt * gamma_j * E_j * f_j
work_j = dt * k_j * N_j(f) * f_j
```

Use the continuous limit `f_j = 1` at `q_j = 0`. If the actual native discrete
work equals the expression above, then `E_new,j + heat_j + work_j = E_j`
algebraically. The equations alone do not establish that equality for the
native implementation, nor do they prove temporal accuracy. Because each
implicit tracer solution couples vertical interfaces, `N_j` depends on the
whole vector `f`; this is generally a coupled nonlinear system, not a scalar
root. Positivity, existence and uniqueness must be checked, not assumed.

The next admission would be a separately frozen saved-data reconstruction on
the existing `limited-1` unsheared fixture. Before any root solve, verify the
actual native work convention, frozen-coefficient assumptions, units, zero-rate
limit, and correspondence between the archived geometry and the independent
dense implicit column system. Then use a bounded, explicitly specified solver
and independent residual evaluation to test physical roots on the original
hour and the three saved refinement timesteps. Compare potential-energy gain,
heat, residual bank, and root sensitivity against the saved finest trajectory,
while preserving its finite temporal error. Multiple or unresolved roots,
nonpositive banks, a work-convention mismatch, or an improvement smaller than
numerical recovery bounds stop the candidate without selecting a favorable root.

A successful saved feasibility study would justify, but not automatically
launch, a separately budgeted native-kernel implementation and temporal/product
comparison. Resolved shear, bank transport, nonlinear EOS, active boundaries,
and global adoption are separate obligations. The original safety-factor jump
and temporally inaccurate hourly result remain unchanged.
