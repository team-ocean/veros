# Neutral and TKE formulation decision

## Decision and physical scope

Retain the nonstable neutral-slope policy and positive-updated-TKE diffusion as
explicit research configurations. Neither becomes the default physical model.
Defer further ten-year constrained optimization under either stored-TKE policy
until its energy interpretation and source treatment are reformulated and
validated. The existing numerical and optimization results retain their recorded
configurations, including the feasible witness and failed stationarity check.

For a physical turbulence claim, interpret TKE as nonnegative specific kinetic
energy, one half of a velocity-fluctuation second moment. A signed energy-deficit
variable would be a separate modeled reservoir with an explicit balance and
coupling to physical TKE. The present calculations do not establish such a
reservoir. Taking the positive part for diffusivities does not by itself supply
that interpretation.

This closes the adoption investigation at the existing ten-year comparison
budget. It leaves a physically admissible replacement formulation open. It does
not assert that all shorter numerical derivatives or circulation comparisons
are invalid.

## Discriminating saved-state calculation

The [independent reconstruction](../../benchmarks/results/optimization-continuation/tke-admissibility-reconstruction.json)
tests whether the large negative-volume fraction could represent negligible
roundoff. It verifies all six state hashes and the complete historical source
archive, then integrates the positive and negative parts with the recorded
W-grid volumes, including the surface half cell. Current source differences are
listed rather than treating a report named `current` as a new execution.

| Response step | Default deficit / positive energy | Experimental deficit / positive energy |
| --- | ---: | ---: |
| 1200 | 72.10 | 84.37 |
| 2400 | 56.20 | 64.88 |
| 3600 | 120.76 | 139.58 |

The signed volume mean is negative at every sample under both policies. At step
3600 it is approximately `-2.5422e-4` and `-2.9026e-4 m²/s²`, respectively.
Instantaneously clipping the negative entries would add about `3.22e17` and
`3.67e17 J`, using the recorded reference density. These are accounting
differences, not simulated repairs or estimates of ocean heat uptake.

The [matched forward comparison](../../benchmarks/results/optimization-continuation/public-tke-ten-year-forward-comparison-current/result.json)
and [long budget audit](../../benchmarks/results/optimization-continuation/public-tke-long-budget-validation.json)
retain their closed discrete TKE/EKE budgets. Budget closure and nonnegative
kinetic energy are separate requirements. A conservative signed reservoir can
close its balance while failing the latter. The new calculation excludes
roundoff as an explanation for these saved negative reservoirs without locating
every source of their formation. It costs 0.35 wall seconds and 40 MiB peak RSS,
with no ocean steps. An initial current-source assertion failed because the
report is historical; its log is retained, and the completed reconstruction
verifies the archived sources and records the differences explicitly.

## Neutral orientation and the surface boundary

The interior neutral orientation divides a horizontal density gradient by a
stable vertical gradient. At nonstable stratification that construction does
not define a stable neutral surface. At the top quadrature stencil the existing
vertical gradient is identically zero. Replacing either denominator by `1e-20`
does not provide a resolved physical orientation. The
[unstable-column](tke-gradient-investigation.md) and
[surface-stencil](neutral-parity-investigation.md) counterexamples quantify the
resulting sensitivity at different locations.

The named nonstable policy supplies zero slope and zero slope derivative there,
retaining the stable-stencil formula. Its remaining horizontal taper and
steep-slope floor constitute a specified numerical mixing choice. The short
parity and derivative evidence supports its use in the recorded research
experiments. It does not determine the physically preferred horizontal mixing
in a convective column or validate a global surface boundary treatment.
Keep that policy distinct from the TKE option and from the native reverse
execution discrepancy, which also occurs with the named neutral policy active.

## Requirements for a replacement study

Start with the physical energy balance rather than a smoother optimizer target.
With stable buoyancy stratification, a prescribed minimum tracer diffusivity
can require positive mixing work even when resolved TKE is exhausted. A
nonnegative energy variable needs a specified source for that work or a coupled
limit on the consuming flux. Clipping the energy alone changes the energy
balance by the deficit calculated above. Limiting only the energy sink while
leaving the tracer flux unchanged would also require an explicit compensating
reservoir.

The next bounded physics experiment should use a stable column and a coupled
two-column exchange. Separate prescribed background mixing, resolved shear
production, buoyancy conversion, dissipation, transport, and any external work.
Specify whether each turbulent flux draws on prognostic energy or an external
source. Require nonnegative physical TKE, conservative transfer accounting,
resolved finite perturbations, and JVP/VJP agreement through active-set changes
before a new global preparation. Use the existing column tests as numerical
controls; their passing complementarity equations do not establish physical
adoption. A new energy supply or flux limit is a versioned physical experiment,
not an undocumented repair to the historical matrix cells.

The saved ten-year comparisons already reject positivity adoption of the two
tested formulations. Another unchanged ten-year optimization or endpoint
comparison cannot settle the missing energy-source decision and is not admitted.


## Finite-reservoir prerequisite

A separate [two-layer experiment](../../benchmarks/results/optimization-continuation/energy-limited-column-verification.json)
implements the consuming-flux convention with a finite physical-energy bank and
a separately declared background-work bank. It solves conservative backward-Euler
heat/salt mixing and limits the actual common diffusivity using exact linear-EOS
potential-energy work. Independent implicit solves and potential-energy integrals
verify the accounting. Thirteen checks pass, including exhausted-energy controls,
source/dissipation balance, conservative donor-limited two-column energy exchange,
sixteen repeated mixing steps and products on four smooth active branches. Finite
changes cross the exhaustion boundary without claiming a unique derivative there.

This resolves a small formulation prerequisite, not the native TKE replacement.
The sources are prescribed finite powers in this experiment. Their coupling to
resolved shear, eddy or wave energy, multilevel fluxes, native W volumes, boundary
forcing and energy transport still needs formulation and validation. No global
preparation, physical adoption or ten-year optimization follows from these tests.
The original signed-energy failures and adoption decision remain unchanged.


## Actual native multilevel prerequisite

A separate [native four-layer study](../../benchmarks/results/optimization-continuation/native-finite-energy-primal-v1-verification.json)
passes20 research steps using the actual native implicit tracer and momentum
kernels, including16 consecutive funded steps and conservative two-column W
transport. Independent dense columns and energy increments verify positive banks,
accepted flux work, tracer inventories and heat ledgers. The original unfunded
native control produces negative TKE and remains a failed physical check.

New-gradient viscous work funds the finite bank. Backward-Euler momentum damping
is recorded separately as heat. The historical old-gradient stress diagnostic
contains physical work plus twice that damping; crediting it unchanged would
supply excess energy. This distinction is established for the specified flat
linear-EOS tile. Heat is an accounting ledger, without temperature feedback or a
claim of global thermodynamic closure.

The first native derivative campaign passes three JVPs, a complete VJP and both
finite scales for all six output groups in a strictly limited, shear-driven,
transporting composition. Its zero-bank endpoint is saved, but its factor
projection divides zero by zero and stops before the final finite corner.
Independent physical/product reconstruction and a bounded missing-corner
continuation are required. Active-boundary and temporal checks, other work
sources, nonlinear EOS and nonuniform geometry remain open. No production TKE
adoption or global preparation follows from these narrow research controls.


The [saved product reconstruction](../../benchmarks/results/optimization-continuation/native-finite-energy-derivatives-v1-saved-verification.json)
and [missing-corner verification](../../benchmarks/results/optimization-continuation/native-finite-energy-corner-v1-verification.json)
now complete that narrow derivative/finite-corner stage while preserving the
projection failure. The near-zero bank is positive and satisfies the local
balance, but its energy exchanges are below the bulk-state recovery bound.
Relative PE/KE accuracy at that amplitude is unverified. The
[saved timescale diagnosis](../../benchmarks/results/optimization-continuation/native-finite-energy-timescales-v1.json)
finds129–158s damping, much shorter than the one-hour step. A rate-selected
refinement study must test the mixing-versus-dissipation partition. Its first
64coarse steps form a reusable timing pilot before larger admission; no temporal
adequacy follows from the earlier16hour positivity/control run.
