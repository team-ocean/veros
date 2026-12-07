# Native finite-energy column coupling, version 1

Status: proposed, with no model or AD calls performed for this proposal.

## Question and scope

Can the actual native four-level implicit tracer and momentum kernels transfer
resolved shear energy into nonnegative W-grid TKE, spend that finite energy on
the actual heat/salt fluxes, and close an independently reconstructed energy
balance? The [two-layer prerequisite](energy-limited-column-verification.json)
does not answer this native multilevel question. The
[formulation decision](../../../doc/design/neutral-tke-formulation-decision.md)
requires the consuming flux and its physical work source to be coupled.

Use a flat Cartesian native setup with `nx=ny=2`, `nz=4`, periodic x, closed y,
layer widths 40, 60, 80 and 120 m, and equal momentum/tracer timesteps. The
single-column case is horizontally identical on this tile. Initialize stable
temperature increasing upward, constant salinity, horizontally uniform sheared
u with zero depth-mean transport, v=w=0, and nonnegative native `tke` histories.
Use native `eq_of_state_type=1`, including its actual coefficients rather than
the preliminary toy's different thermal expansion coefficient.

Enable native energy diagnostics and implicit vertical friction. Disable
partial cells, neutral/skew mixing, EKE, IDEMIX, external fluxes, tracer sources,
horizontal tracer mixing, bottom/Rayleigh friction and TKE advection. Set
`kappaH_min=kappaM_min=0`, disable the prescribed diffusivity profile, use fixed
Prandtl number and freeze the native old-state mixing lengths and dissipation
rate within a step. No background tracer mixing is funded in version 1.
Nonzero background mixing will require its own explicit finite work bank.

Run the homogeneous column as actual native timesteps, with the two research
hooks below. Its pressure and advection terms should vanish by symmetry and
must be checked from actual fields. This is a research physics policy, with
no global, nonlinear-EOS, partial-cell or production-adoption claim.

## Discrete quantities and work identities

Use tracer volumes `V_T=area_t*dzt*maskT`, occupied native velocity volumes,
and `V_W=area_t*wgrid_thickness(state)`. This retains the native surface half
cell. Define physical W-bank energies `E_j=rho0*V_W,j*tke_j` and linear-EOS
potential energy `PE=g*sum(rho_anomaly*V_T*zt)`.

For no-flux boundaries, the accepted backward-Euler T/S solve must satisfy

```
W_j = rho0 * dt * V_W,j * kappaH_j * Nsqr_new,j    (interior W interfaces)
PE_new - PE_before_vmix = sum_j W_j.
```

The surface contribution is zero because imposed tracer fluxes are zero.
The same actual common diffusivity enters both T and S. Verify this identity
using independently assembled dense conservative diffusion matrices, direct
linear-EOS PE integration, and native `diag_P_diss_v`. Retain rounding residuals
and bounds from cancellation in large tracer inventories. No energy sink may
be reduced while leaving its consuming tracer flux unchanged.

Native implicit momentum diffusion supplies an important distinction. With
zero boundary stress and the frozen nonnegative viscosity,

```
KE_old - KE_after_friction = S_resolved + Q_BE
S_resolved = rho0*dt*sum_faces(A_face*kappaM*(delta_u_new)^2/dzw
                            + A_face*kappaM*(delta_v_new)^2/dzw)
Q_BE = rho0/2 * sum_velocity_cells(V_velocity*(velocity_new-velocity_old)^2).
```

Both terms are nonnegative. `Q_BE` is the backward-Euler time-discretization
loss and enters a separately recorded heat ledger. Credit `S_resolved` to
the finite TKE banks using the native conservative U/V-to-T interpolation.
Independently verify its W-volume integral before using it as a source.

The existing `K_diss_v` diagnostic uses old gradients times new stresses. Its
integrated work is `S_resolved + 2*Q_BE`, hence exceeds the actual KE loss by
`Q_BE`. Preserve that diagnostic and its original tests, record the discrepancy,
and explicitly use `S_resolved` in the research TKE update. Do not treat the
historical diagnostic as a finite-step energy supply.

## Native hooks and ordering

The existing `_step_dynamics` order is diffusivities, momentum, thermodynamics,
then TKE integration. Retain the native momentum solve and tracer solver.

1. Call `set_tke_diffusivities_kernel` on the nonnegative old W energies with
   the stated zero minima. This gives frozen nominal `kappaM` and `kappaH`.
2. Run native momentum, including `friction.implicit_vert_friction`. Reconstruct
   actual new-gradient shear production and `Q_BE` from its accepted velocities
   and stresses. Set each available bank to `B_j=E_old,j+S_j`.
3. At the `thermodynamics.vertmix_tempsalt` call, replace only the research
   policy's coefficient selection. For a trial scalar `lambda` per column,
   call the actual native kernel with `kappaH=lambda*kappaH_nominal` on a fresh
   copy of the same pre-vmix tracer state. Select the largest feasible lambda
   with `0<=lambda<=1` and every `W_j(lambda)<=B_j`. Apply only the accepted
   output and accepted `kappaH`. Keep the native EOS and dissipation diagnostic
   calls afterward, so they observe the actual accepted tracer fluxes.
4. At `tke.integrate_tke`, the separate research wrapper reads accepted
   `kappaH`, endpoint `Nsqr`, actual shear production and old TKE. It sets
   `E_new,j=(B_j-W_j)/(1+dt*gamma_j)`, where the nonnegative frozen native
   `gamma=c_eps*sqrttke_old/mxl_old`. Record `D_j=dt*gamma_j*E_new,j` as heat.
   Set the research surface correction to zero. Skip the historical surface
   clipping and signed-energy update in this explicit policy.

These hooks need no hidden Python cache. Recompute their shared algebra from
native fields, and return accepted `kappaH` through the existing kernel output.
Record the heat ledger outside the numerical timestep or in an explicit
research carry. Bind the transformed code and exact AST changes. Keep production
sources and established energetic tests unchanged.

The complete closed-column accounting target is

```
Delta(KE + PE + sum(E_W)) + Q_BE + sum(D_W) = 0.
```

## Multilevel root and derivative obligations

Do not assume individual face work is monotone merely because the two-layer
formula was monotone. Here the restricted common scaling supplies a proof.
For a stable initial density-difference vector `d>=0`, fixed positive geometry,
zero background diffusion and frozen nominal coefficients, native conservative
diffusion gives `d_new(lambda)=(I+lambda*M)^(-1)*d`, with `M` the interface
diffusion M-matrix. Then

```
d/dlambda [lambda*d_new(lambda)] = (I+lambda*M)^(-2)*d >= 0.
```

Since each `W_j` is a nonnegative fixed factor times
`lambda*d_new,j`, every consuming face work is monotone. Establish the actual
discrete M-matrix construction independently on the nonuniform four-level grid.
Zero conductances or neutral gradients can produce flat constraints; they must
not be treated as a unique active root.

Use a fixed bracket [0,1]. Return 1 when every nominal flux is funded, otherwise
use bracketed root finding and the feasible lower bracket. Never repair a
negative bank by clipping. Cap root iterations and record feasibility and the
active budget residual separately. The common factor deliberately defines a
restricted flux family; it does not claim the most efficient local allocation.

Within a unique strict active branch, differentiate the accepted constraint
implicitly, including native tracer-solve, viscosity and shear-source responses.
Require a positive resolved root derivative. Do not differentiate raw bisection
decisions or claim a unique derivative at tied constraints, zero-energy
corners or the transition to lambda=1. Test finite changes and feasible one-sided
limits across those boundaries without converting them into smoothness claims.

## Smallest two-column extension

After the homogeneous column passes, initialize the two periodic x columns
with identical T/S and u but different nonnegative TKE banks. Before coefficient
evaluation, transport TKE using backward Euler on the actual native W-grid
horizontal flux/divergence operator. Assemble its two-column conductance matrix
from those physical faces, including both periodic connections. The operator
must have nonnegative inverse, conserve the W-volume-weighted total, and supply
the changed banks used by the subsequent actual mixing solves.

The two periodic columns have the same face-averaged viscosity on their shared
U faces, so initially uniform u remains divergence-free in this first step.
Run one complete native research timestep and verify that initial horizontal
advection/pressure conversion is zero. Mixing can produce different endpoint
T/S between columns. Stop this extension after that step. A later multistep
two-column experiment must fund and verify the newly active pressure/advection
energy pathways; resetting those pathways would define a different experiment.

## Admission, checks and next decision

Before a run, freeze the producer, hooks, source hashes, native setup, seeds,
dimensional controls and numerical tolerances. A preparation-only calibration
may select positive stable profiles and energy/shear amplitudes that exercise
both funded and limited branches. It must use no outcome-based threshold change.
Suggested initial timestep is one hour, with a half-step comparison. Bound the
campaign to 120 CPU seconds, 1500 MiB process RSS, a 1500 MiB system reserve,
at most 64 native timestep evaluations, 4096 native trial T/S solve pairs, and
eight JVP/VJP checks. Stop on the first failed physical/numerical prerequisite
or exhausted call budget and preserve all partial results.

Require, independently:

- Native friction/tracer outputs agree with dense volume-weighted solves.
- Heat/salt inventories, exact PE work, actual KE loss, conservative production
  interpolation, W-bank positivity and the complete energy ledger close within
  predeclared weighted floating-point recovery bounds.
- Exhausted no-shear, funded, actively limited, shear-powered and dissipative
  controls all use their actual fluxes. The unconstrained native sink-only or
  clipping alternative remains an explicit failing negative control.
- Sixteen homogeneous native steps retain those gates without inserted energy,
  followed by the single admitted two-column exchange step.
- Fixed-branch JVP/VJP and ordinary differences agree at two resolved scales;
  finite changes cross exhaustion while preserving budgets. Archive active
  indices, root derivatives, all failed scales and complete native replay.

A pass establishes a native multilevel finite-reservoir formulation prerequisite.
It admits a separately specified extension to nonuniform flow and additional
work sources. It supplies no adopted turbulence law, global preparation,
nonlinear-EOS energy identity or completed ten-year optimization.
