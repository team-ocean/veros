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


## Common-hour temporal decision

The [recovered native temporal study](../../benchmarks/results/optimization-continuation/native-finite-energy-temporal-recovery-v3.json)
verifies all1792pairs at14.0625/7.03125/3.515625s over one hour. PE gain and
TKE heat have first-order convergence and fine-pair changes0.5011% of the initial
bank, passing the predeclared one-percentage-point criterion. Independent recovery
bounds also pass. All resolved trajectories are funded; their limiter factors
remain1. The original3600sstep allocates62.16% more of the initial bank to mixing
than the finest result and is temporally inadequate in this test. Its discrete
budgets/derivatives remain valid, and its failed physical interpretation is not
replaced by a convergence claim at that step.

A schema-count assertion stops one driver before stepping. The successor completes
all states but fails final serialization of a NumPyboolean. Both are retained;
saved-only reconstruction verifies the entire completed campaign without a rerun.
The actual complete payload is98variables,45diagnostic arrays and2flags. No
active-boundary derivative, nonuniform-flow, nonlinear-EOS or global turbulence
adoption follows from this homogeneous stable-column result.


## Coupled-rate allocation

The separate coupled-rate policy solves the tracer-flux factor with the updated
buoyancy gradient and partitions the energy bank through exponential rates.
The [weak-energy common-hour test](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-verification-v1.json)
passes the original allocation/recovery gates, but its stratification change and
refinement differences are too small to resolve the feedback or convergence order.

An [amplified-energy case](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-hour-saved-v1.json)
changes stratification by 1.130%. Independent reconstruction verifies all 1792
fine transitions plus one hourly response. All original physical/allocation
gates pass, with PE/heat order 0.996 and a fine-pair change of 0.00130% of the
initial bank. Internal mixing lengths stay below 39.1% of caps. The coupled hourly
allocation differs by 0.0758% of initial bank from the finest response. The
original hourly formulation's 62.16% excess mixing remains a distinct failure.

This establishes numerical temporal allocation with appreciable buoyancy feedback
for a homogeneous, unsheared linear-EOS tile. [Complete one-hour sensitivities](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-ad-hour-saved-v1.json)
pass the original tangent/adjoint and finite-scale gates for two initial log
controls and 60 physical output features. Independent reconstruction verifies
all 2048 ordinary perturbed transitions.

The separate [shear-funded policy](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-saved-v1.json)
credits native new-gradient work before the frozen-rate mixing/dissipation step.
Its firststep supplies the predicted 10% of initial bank and passes independent
momentum, source, root and complete-energy checks. BE momentum damping remains
heat; crediting the old stress diagnostic would supply an extra 21.3 billion J.

Its [full-hour comparison](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-hour-saved-v1.json)
nonetheless fails the original temporal gates. Fine-pair PE/heat changes are
13.98%/28.77% of initial bank against the 1% limit; shear transfer changes by
43.02%. Internal length caps never engage. Conservative source accounting alone
therefore does not establish an accurate shear-driven response.

A [frozen continuous-production oracle](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-clock-v1.json)
resolves local timing and energy-normalization differences. Its mean factors can
exceed the incoming nominal value when energy grows; these cannot be silently
substituted into the original bounded sink-only multiplier criterion. A separate
[scalar primitive](../../benchmarks/results/optimization-continuation/continuous-production-scalar-v1.json)
now passes 14 independent value/derivative cases. Its separate joint mean-energy
viscosity/diffusivity [column screen](../../benchmarks/results/optimization-continuation/continuous-production-column-saved-v2.json)
reproduces the saved native control and verifies all 1793 candidate transitions.
Fine-pair PE/heat differences fall to 0.489%/1.503% of initial bank, but heat and
shear transfer (1.987%) still exceed 1%. Near-first-order errors remain without
internal cap switches. [Local attribution](../../benchmarks/results/optimization-continuation/continuous-production-local-defect-v1.json)
resolves contributions from incoming constitutive rates and BE gradient timing.
The separate [midpoint column hour](../../benchmarks/results/optimization-continuation/centered-production-hour-saved-v1.json)
passes the original-resolution temporal and source-transfer gates with PE/heat
differences of 0.000287%/0.001006% of initial bank and orders near two. Its
independent reconstruction verifies all 1793 pairs and inactive internal caps.
CN momentum/tracer diffusion uses midpoint buoyancy, rates and physical shear
gradients, with no BE numerical heat under its exact kinetic work identity.
The separate 3600-second comparison remains inaccurate. A [native midpoint
mechanism](../../benchmarks/results/optimization-continuation/native-midpoint-production-saved-v1.json)
now verifies zero/sheared 14.0625-second steps with full-carry captures, independent
equations/source/diagnostics/energy recovery and roundoff column parity. Native
pressure/advection stages introduce no extra work in this homogeneous fixture.
The [native refined hour](../../benchmarks/results/optimization-continuation/native-midpoint-production-hour-saved-v1.json)
now passes the original temporal/source gates with independent reconstruction
of all 1793 pairs and full-carry captures. PE/heat fine-pair changes are
0.000287%/0.001006% of initial bank, with orders near two and 20.59% stratification
change. Every physical column trajectory matches; internal caps remain inactive.
The [local native products](../../benchmarks/results/optimization-continuation/native-midpoint-ad-preflight-saved-v1.json)
now pass for initial energy, stratification and shear, with three JVPs, a complete
VJP and original-scale FD groups for 92 features. All 13 physical endpoints and
derived mixing/source/heat responses independently verify. The
[complete 256-step native midpoint sensitivities](../../benchmarks/results/optimization-continuation/native-midpoint-ad-hour-saved-v1.json)
now pass for the same three controls/92 features, original FD groups and full-carry
checkpoint contractions, with 3072 independently reconstructed perturbed pairs.
Marginal extra shear production funds 22.12% mixing, 77.43% heat and 0.45% remaining
TKE over the hour. A separate [finite shear trial](../../benchmarks/results/optimization-continuation/native-midpoint-finite-shear-saved-v2.json)
predicts the mixing increase within 3.91% for +0.01 log initial shear, passing its
explicitly scoped 10% budget and original temporal/source gates. A separate
[all-zero-bank candidate](../../benchmarks/results/optimization-continuation/native-midpoint-zero-bank-saved-v1.json)
solves for absolute mean viscosity, removing incoming-nominal normalization.
The 14.0625-second all-zero state is exactly absorbing, the original positive
endpoint is preserved within 5.6e-17, and strict-side ratios verify against
independent scalar moments. Its [physical right products](../../benchmarks/results/optimization-continuation/native-midpoint-boundary-products-saved-v1.json)
pass for one energy amplitude/140 features under the original numeric budgets.
This does not establish full-carry smoothness, arbitrary mixed-zero states or V3
full-hour support. The coarse infinitesimal feedback equation has no admissible
positive-side limit at two interfaces; the original finite-bank coarse failure
also remains. A separate [native-stencil coupled-bank column](../../benchmarks/results/optimization-continuation/native-wbank-transport-column-saved-v1.json)
now verifies imported-energy funding of concurrent mixing, with local order 2.97
versus 2.05 for delayed transport. Its [native binding](../../benchmarks/results/optimization-continuation/native-wbank-transport-saved-v1.json)
passes three full-carry cases under original physical/source/budget criteria:
221.06 billion J enters an empty interface, which performs 2.90 billion J of
mixing work. All four mean W coefficients are selected because the surface
coefficient enters transport; the no-transport physical and exact-zero controls
pass. The [original-resolution native transported-bank hour](../../benchmarks/results/optimization-continuation/native-wbank-hour-saved-v2.json)
now passes unchanged temporal/source gates: fine mixing/heat differences are
0.00161%/0.00557% of initial bank, with orders near two and 14.97% stratification
change. All 1792 transitions have independent full-carry coverage, including 17
verified reused prefix pairs; internal caps stay inactive. The
[local transported-bank products](../../benchmarks/results/optimization-continuation/native-wbank-ad-preflight-saved-v1.json)
now pass for three initial log controls and 156 physical features with fixed
positive-reference scales at the empty interface. All original numeric groups,
complete seeded transpose and independently reconstructed physical/allocation/import
checks pass. The [exact 256-step native products](../../benchmarks/results/optimization-continuation/native-wbank-ad-hour-saved-v1.json)
now verify the same three controls/156 terminal features, full-carry checkpoint
contractions, original final FD checks and cumulative global allocations, with
3072 independently reconstructed perturbed transitions. Auxiliary 1e-3 import
groups remain failed during steps 101-108; finer-scale and saved-vector curvature
evidence retain that transient limitation alongside the exact-hour pass.
A separate [finite-hour trial](../../benchmarks/results/optimization-continuation/native-wbank-finite-decision-v1.json)
admits +0.005 log shear with 5.86% mixing-prediction error against its declared
10% budget and 0.0222% numerical contamination against 1%. Original physical and
temporal/source gates pass on its own refinement. The +0.01 point fails at 11.25%,
and the original joint trial remains failed. Taylor order is 1.941; all 3584 new
ordinary pairs independently verify. This is one admitted point in the fixed
fixture. A valid range, signed deficits, broader mixed-zero states, horizontal
transport and advection, nonlinear EOS and physical adoption remain open.
The [saved global source discriminator](../../benchmarks/results/optimization-continuation/global-work-funding-decision-v1.json)
now locates an additional boundary-work requirement. All incoming TKE is zero and
all tracer diffusivity is prescribed. Funding consuming interior work removes
about 99.5% of the negative inventory but leaves 2412 negative cells in 1173
columns in each geometry. Remaining interior sources are nonnegative, and all
residual columns have negative surface RHS. Independently funding consuming surface
work also removes every negative value before clipping in the frozen equations.
Surface clipping alone acts after vertical diffusion has transmitted the drain.

These results require explicit surface-energy accounting alongside interior
background work; they choose no external reservoir. Nonlinear diagnostic-work
recovery does not establish exact finite PE recovery or a coupled remedy. The
[native linear-EOS column test](../../benchmarks/results/optimization-continuation/native-surface-boundary-decision-v1.json)
now separates these terms in six isolated compositions. The surface diagnostic
equals independently recovered prescribed boundary PE input. A separate candidate
charges only interior work to TKE and records signed boundary input explicitly.
With no interior mixing, candidate TKE and clipping are exactly zero for heating,
cooling and zero forcing. All six finite PE budgets recover within 27.4 J against
the original 464.9 J bound; background deficits remain. This establishes a scoped
accounting convention, without settling nonlinear or convective thermodynamics.

A separate [native V5 pilot](../../benchmarks/results/optimization-continuation/native-background-bank-decision-v1.json)
now carries a finite W background-work bank and limits actual centered tracer
flux. Six signed-forcing cases keep physical TKE exactly zero and both reservoirs
nonnegative without clipping. Empty, ample and limiting banks select zero, full
and about 14.47% background diffusivity; the limiting case funds 65.536 million J
and exhausts one interface within roundoff. Independent native equations,
finite PE/boundary recovery and bank debits pass original physical criteria.
The exact V4 mixed-empty sheared control and its independent physical audit pass.

This verifies a short zero-TKE funding mechanism, without identifying a physical
background source or recharge. A common column factor can leave unused bank at
other interfaces. A separate [concurrent native-bank test](../../benchmarks/results/optimization-continuation/native-background-concurrent-decision-v1.json)
now verifies four short mixed-empty sheared steps with signed forcing. Physical
TKE and background banks pay separate centered mixing contributions; independently
reconstructed midpoint shear, transported physical moments, heat, both per-interface
balances, boundary input and full energy/inventories pass original criteria.
There are no negative reservoirs or clipping. Maximum PE-work discrepancy is
83.6 J against 464.9 J; total residual 86.4 J lies within the original 500eps bound.

The [limiter product discriminator](../../benchmarks/results/optimization-continuation/background-limiter-products-decision-v1.json)
now confirms that V5 suppresses active budget sensitivity: the selected-factor
log-budget derivative is zero rather than 0.144875. Its active product failures
remain recorded. A separate V6 scalar implicit rule passes the same 144 original-
scale FD groups, 72 independent analytic groups and independent reverse contractions
on strict active/ample branches. Four complete native replays retain every
150-field endpoint bitwise and pass unchanged independent physical audits.

This repairs the tested suboperator derivative while preserving the recorded
primal model. The [full-native V6 one-step products](../../benchmarks/results/optimization-continuation/native-background-ad-preflight-decision-v1.json)
now verify the exact limited-heating coupled map for four initial log controls.
All 120 original-scale physical/background feature groups, 64 derived allocation
checks, full 150-field checkpoint contraction and independently reconstructed
physics for all 17 ordinary pairs pass. The background-budget response survives
coupling to the physical moment root, shear source and transported TKE.

The [native V6 one-hour accuracy test](../../benchmarks/results/optimization-continuation/native-background-hour-decision-v1.json)
now passes original physical allocation/source gates after a verified matched
depletion prefix. All 1792 transitions have independent 150-field coverage, with
28 verified prefix pairs reused. Background flux stops after the first step at
each resolution while physical turbulence continues; both banks stay nonnegative
without clipping. Fine physical mixing/heat/source differences are below 0.0072%
of initial physical bank and resolve near order two. Background allocation
separately resolves to 0.0176% of its own initial funds with order 0.973, passing
its explicitly scoped screen. A common factor leaves funds unused elsewhere.

The [exact-hour V6 product decision](../../benchmarks/results/optimization-continuation/native-background-ad-hour-decision-v1.json)
retains a failed four-control gate: the weak background-to-physical-TKE response
misses original FD budgets at both scales, with 0.688%/3.092% relative errors.
The other 118 terminal groups, both full-carry checkpoint contractions and all
56 cumulative allocation comparisons pass; all 4096 physical pairs independently
verify. A separate 0.01 background diagnostic reduces disagreement to 0.0980%,
supporting precision-limited ordinary differences without clearing the original
gate. Its 512 physical pairs independently verify.
The [independent precision reference](../../benchmarks/results/optimization-continuation/native-background-precision-decision-v1.json)
now verifies the intended coupled-hour sensitivity at both original scales with
50-digit trajectories and a 70-digit smaller-pair repeat. All 15 groups pass;
TKE errors are 0.0000166%/0.00000145%. All 1792 reduced transitions independently
recover the equations, spectral moments and full energy budgets. Final-moment
arithmetic was excluded; the discrepancy is propagated through coupled inputs.
Native binary64 failures remain, and the reduced calculation is not full native
replay. The [V6 finite/boundary decision](../../benchmarks/results/optimization-continuation/native-background-finite-boundary-decision-v1.json)
now admits the separate +0.005 log-shear point with fixed funds: prediction error
5.86% against 10%, numerical-effect contamination 0.0222% against 1%, Taylor orders
1.997/1.984 and unchanged physical/time/source/background screens pass. All 1792
new transitions independently verify and 512 verified Taylor pairs are reused.

At the exact-all-zero background corner, incomplete funding directions each
permit no flux while their sum permits positive flux. The physical right response
is nonadditive, so no single Frechet gradient or adjoint exists. Native JVPs
predict spurious flux and negative remaining-bank increments there. Independent
CN and one-sided differences verify the limitation. Park ordinary boundary
products until a positive smooth family or explicit physical direction is chosen.
Strict-branch/hour/finite evidence remains scoped.

The [mixed-zero funding decision](../../benchmarks/results/optimization-continuation/background-mixed-zero-decision-v1.json) distinguishes a single depleted internal
W-interface bank from the all-zero corner. Native V6 suboperator JVPs and VJPs
match independent physical right derivatives for each of three single-empty
patterns and a positive control. The coupled test exposes a numerical funding
limit: its fixed 48-step bracket leaves relative unused funds up to 4.55e-11,
above the unchanged 500-epsilon criterion (1.11e-13). Refinement alone then
exposes a tiny negative bank from later-stage rounding; both failures remain.

A separate research V9 candidate uses a verified bank-scaled refinement bracket
and an eight-epsilon conservative reserve only for unresolved columns. All
physical equations and implicit derivative rules remain unchanged. The complete
14.0625 s native map now passes all 26 independent physical pairs, 300 original
feature-group and 160 energy-allocation checks, and four complete 150-field
checkpoint contractions. The positive control retains all state values and its
common-fund derivative. Maximum transpose error is 1.27e-16. Source restoration
checks isolate the numerical selection change, and every original criterion is
retained. A 1e-22 specific-energy probe verifies root arithmetic only, extending
no PE/heat signal-recoverability claim.

The cycle costs 183.63 guarded seconds at 2398.34 MiB peak, including failed
candidates and reporting checks. It uses 120 full one-step/product requests,
42 associated AD requests, 40 suboperator requests with 14 AD calls, and seven
small root probes. This admits only tested one-step feasible-cone sensitivities
with one depleted bank. The all-zero mathematical exclusion, other tied limits,
original hour/finite failures, source interpretation and nonlinear/global limits
remain.

The [depletion propagation decision](../../benchmarks/results/optimization-continuation/background-depletion-decision-v1.json) verifies two local 28.125 s sensitivity maps, including the actual zero transition at step 21, and an ordinary physical trajectory through step 22 (309.375 s). The later [depletion-history decision](../../benchmarks/results/optimization-continuation/background-depletion-history-decision-v1.json) verifies sensitivity from the original three interface funds through all 22 steps. Stepwise differentiation propagates the separately evaluated ordinary state exactly. Its products match both admitted local references within 2.71e-20. A retained attempt that propagated the fused AD primal directly fails exact replay by one bit in TKE and its dissipation diagnostic.

All 264 new finite-difference physical pairs pass, with 22 verified baseline pairs reused. The original 90 final-feature comparisons and 48 whole-window allocation comparisons pass, covering PE, physical shear, heat, final physical energy, integrated interface-1 transport, physical work, background work and final background energy. Complete checkpoint reverse uses 22 forward, 50 replay and 22 reverse steps with four RAM slots. Every floating carry cotangent is finite; maximum transpose discrepancy is 1.80e-17. Cumulative allocations are forward-verified; their reverse objectives are untested.

Useful physical mixing change remains unadmitted. At the existing +0.001 limiting-fund point, the coarse derivative predicts 743.10 J additional physical mixing work and the coarse run gives 742.52 J (0.079% prediction error). Halving the timestep gives 767.75 J, a 3.40% effect change against the unchanged 1% contamination screen. All 88 finer physical pairs pass. This first-refinement discriminator does not replace a finest-reference or complete finite-point/Taylor/range gate. The target remains physical mixing work, distinct from direct background work.

The cycle costs 168.23 guarded seconds at 2449.82 MiB peak, including the failed exact-replay attempt. It records 532 native step/checkpoint-product requests with 80 associated AD requests; control and observer AD calls are counted separately in the decision. No core/default change follows. The [funding-timing decision](../../benchmarks/results/optimization-continuation/background-funding-timing-decision-v1.json) localizes this discrepancy with a matched-time intervention. Using the finer two-step first interval, then 21 coarse steps, gives a 768.49 J effect, only 0.74 J from the full half-step result of 767.75 J. All 42 new physical pairs pass. Initial-interval refinement contributes +25.97 J and later refinement contributes -0.74 J along this path. The physical source/heat/final-TKE identity accounts for the original gap with a 0.29 J differential residual. The first-interval timing explanation is supported at the tested 7.43 J tolerance; the half-step reference and selective-prefix schedule are not yet converged or admitted. This diagnostic costs 12.70 guarded seconds at 1064.46 MiB peak and adds no AD calls. The [initial-interval convergence decision](../../benchmarks/results/optimization-continuation/background-funding-prefix-convergence-decision-v1.json) selects a research candidate with 16 initial 0.87890625 s steps and the same 21-step coarse remainder. Physical mixing effects for 4, 8, 16 and 32 initial subdivisions are 781.06, 773.67, 778.06 and 775.69 J. The first fully funded steps number zero, one, two and four, respectively; all branches and all 288 new physical pairs pass independent checks. The direction reversals invalidate the earlier monotone first-order extrapolation. The direct 16-to-32 effect difference is 2.37 J, or 0.3195% of the original predicted effect, below the unchanged 1% screen. This selects derivative validation only. The 32-subdivision result retains the coarse remainder and is not a full uniform-time or certified continuum reference. Candidate full-response/Taylor/checkpoint and remaining time/range gates are open. The cycle costs 75.61 guarded seconds at 1264.26 MiB peak with no AD or core/default change. The [candidate precision decision](../../benchmarks/results/optimization-continuation/background-prefix-precision-decision-v1.json) verifies the selected candidate's 481 physical step reconstructions, 90 grouped final-response and 48 cumulative-allocation comparisons. Its positive physical mixing-work Taylor order is 0.352, below the unchanged 1.8 requirement. The reverse test is stopped. An independent product-rule derivative matches the work observer within 1.4e-9 J per funding unit. The symmetric residual stays near 0.66 J at both original radii. Same-branch diagnostic contrasts at 0.05 and 0.1 improve central-slope agreement with AD by at least 51-fold; these additional scales diagnose conditioning and do not clear the failed original gate.

Salinity, which should remain constant here, drifts by up to 5.68e-14 and accounts for 88–99% of the signed buoyancy slope error in the saved comparison. A separate research V10 arithmetic repair solves salinity relative to a column reference. Source restoration isolates that wrapper and its two salt callsites. The same CN equation, independent nonconstant-profile solution, inventory and constant-shift derivative pass. Constant salinity and its zero funding tangent are exact, and first-limiting-step buoyancy errors fall about ninefold.

The full V10 candidate again passes all 481 physical pairs and the original grouped-response/allocation comparisons. Taylor residuals shrink, but the positive order remains 0.283, so the candidate is still unadmitted and no reverse is run. This is an arithmetic invariant repair, not a default physics change or a completed Taylor/time/range gate. The cycle costs 197.97 guarded seconds at 1779.71 MiB peak, including a retained operator-harness failure repaired without repeating native trajectories. The [higher-precision response decision](../../benchmarks/results/optimization-continuation/background-prefix-decimal-reference-decision-v1.json) resolves the mathematical-versus-execution question on the selected physical column. A 70-digit coupled reference is independently replayed with 90-digit augmented moments. Baseline native profiles agree throughout all 37 steps, and the saved native physical mixing derivative agrees with the central reference derivative within 7.90e-15 relative discrepancy. Ideal original-radius Taylor orders are two; using actual stored initial funding values gives orders 1.958–2.018. The maximum per-step work discrepancy between the two reference calculations is 3.48e-50 J.

Native response error reaches 0.1764 J while the largest resolved reference Taylor remainder is 4.55e-9 J, a ratio of 3.88e7. Exact reaggregation of stored native fields still fails the Taylor gate. The dominant full-window error partition lies in carried-state and stored-coefficient differences, with a smaller within-step tracer/EOS contribution. This is evidence of numerical resolution in the tested composition, not a new derivative or physical-law defect. The reference uses ideal active constraints and does not replace native finite reserves, all 150 carry fields or the failed native gate.

The cycle costs 20.56 guarded seconds at 54.40 MiB peak, with no native timesteps or AD calls. Further ordinary small-radius reruns are parked. The [compensated local response](../../benchmarks/results/optimization-continuation/background-compensated-local-decision-v1.json) now verifies CN and finite-moment primitives plus eight coupled increment roots against independent 90-digit calculations. At the original radii, local Taylor orders are 1.983–2.038, maximum coupled work error is 4.84e-16 J, and every error is below 0.03% of its resolved curvature. The native positive limiting reserve is retained. This local mechanism costs 1.66 guarded seconds at 63.93 MiB peak with no native steps or new AD calls; a failed audit assertion is preserved and corrected with explicit coefficient-defect accounting. The [compensated full-horizon response](../../benchmarks/results/optimization-continuation/background-compensated-history-decision-v1.json) now passes through all 37 steps, including tiny native fractions, depletion and the empty branch. Original-radius Taylor orders are 1.958–2.018, independently recovered by 90-digit absolute-root replay. Maximum work-response error is 4.35e-13 J, and every error is below 0.081% of the resolved curvature. Finite physical fields agree within 1.36e-15 relative discrepancy; conservation, constant salt and native retained bank reserves pass. This cycle costs 9.14 guarded seconds at 80.13 MiB peak, with no new native steps or AD calls. The result verifies the residual-preserving physical-column representation. The original ordinary-native Taylor gate remains failed. The [full observers and cumulative adjoint](../../benchmarks/results/optimization-continuation/background-compensated-observers-reverse-decision-v1.json) now verifies all 208 observations and eight cumulative allocations for all three funds at unchanged grouped tolerances, with independent 90-digit observer discrepancies below 1.32e-14 relative. The native cumulative physical-work checkpoint adjoint passes all 37 steps with exact 150-field replay; its funding gradient differs from direct forward products by at most 6.78e-17 in the objective scaled by 1e6 J. The initial cross-template cotangent failure is preserved; an exact schema-checked transfer resumes only the fine segment from the saved coarse adjoint. This cycle costs 164.43 guarded seconds at 2588.20 MiB peak, including that failure. The [full matched-time screen](../../benchmarks/results/optimization-continuation/background-matched-time-decision-v1.json) now compares that 37-step response with 74 steps at half both timesteps. The same +0.001 funding change gives 777.747915 J and 779.001585 J, a 1.253670 J shift or 0.1612% of the frozen prediction, below the original 1% limit. All 74 native physical pairs and 74 independent 90-digit roots pass; finer response error is below 6.72e-13 J. The paired screen costs 51.31 guarded seconds at 1684.69 MiB peak. It is not a continuum error bound. The homogeneous candidate now passes its scoped numerical/useful-point time prerequisites. The [nonuniform spatial energy study](../../benchmarks/results/optimization-continuation/background-spatial-energy-decision-v1.json) now verifies that contrast at one fine step. Face stress and the mapped TKE source agree within 1.71e-16 relative; global energy residual is -4.63 J against the original 6948.99 J recovery bound, with positive banks and inactive caps. Independent column-energy and total-energy-preserving transfer controls pass 13 physical pairs, 90 original observer-group differences, 48 allocation checks and complete-carry transpose. Physical-work Taylor orders are 1.9996–1.9998; worst positive prediction error is 0.0251%, below 10%. The cycle costs 72.20 guarded seconds at 2375.11 MiB peak. Additional pressure/advection work is negligible in this one-step fixture. The [pressure-stage source repair](../../benchmarks/results/optimization-continuation/background-stage-source-decision-v1.json) identifies a V10source mismatch after pressure updates interior velocities but before cyclic halo exchange: mechanical credit differs by 847.23 J against the original 0.634 J bound, and physical-bank/moment gates fail. V11credits stored CNfriction work. At the exact saved input, the error falls to 0.001 J, all original stage gates pass and only TKE/dissipation change; the other 148 fields are bitwise identical. The global residual after resolved work is -2.39 J within its original 6946.78 J bound. The cycle costs 21.83 guarded seconds at 1083.47 MiB peak. V10failure and all prior versioned results are retained. Tracer advection was zero in that pressure-source case. The [resolved-tracer stage and circulation response](../../benchmarks/results/optimization-continuation/background-tracer-transport-decision-v1.json) now exposes a V11incoming-tracer trial mismatch under a continuity-consistent circulation. The old trial converges, while actual root residual8.23e-7exceeds1e-10and reduced energy residual-817897Jexceeds6954Jrecovery. Separate V12predicts native ABadvection and uses actual pre/post-mixing stratification consistently in root, rates and work. At the identical150field input, all original gates pass: root1.84e-16and energy residual6.02J. A normalized circulation-strength control then passes five independently reconstructed physical pairs,30observer-group/16allocation checks and complete reverse, with exact150field checkpoint replay. Physical-work Taylor orders1.9997–2.0010exceed1.8; the+.001effect is8943.14Jversus8938.40Jpredicted,0.0531%error against10%. The energy-import observer is corrected to the same mixing stage, reusing the native forward and four ordinary rays and recomputing only the affected reverse. The full line costs 129.55 guarded seconds at 2393.20MiBpeak, including two retained setup failures. This verifies one fine step and one circulation control under V12. The [successive transport and boundary-bank repair](../../benchmarks/results/optimization-continuation/background-transport-continuation-decision-v1.json) verifies two successive physical stages through 2.63671875 s, including tracer and pressure history and the first limiting background debit. Native free-surface motion and its energy contribution are reconstructed explicitly. Two inherited audit assumptions, a fixed surface and equality of an unused outer velocity copy, are retained as failed checks. The second stage passes physical budgets but fails strict positivity because four periodic background-bank copies reach -5.99e-16. A separate V13 variant refreshes those copies. At identical input, every physical cell and the other 149 endpoint fields remain bitwise unchanged, strict positivity passes, and the energy residual including surface change is 15.54 J against a 6950.04 J recovery bound. No clipping, physical supply, or acceptance threshold changes. This cycle costs 29.22 guarded seconds at 1110.45 MiB peak, with three native steps and no derivative calls. The [coherent circulation response and paired time screen](../../benchmarks/results/optimization-continuation/background-three-step-circulation-decision-v1.json) now verifies a complete three-step V13 trajectory through the first limiting background debit. All historical physical interiors remain bitwise unchanged. Fifteen independent ordinary pairs pass the original physical and native free-surface checks. All 208 observations, 90 grouped differences, 48 step allocations, 16 cumulative allocations, and the complete reverse contraction pass; the final 150-field checkpoint state replays exactly. Cumulative mixing-work Taylor orders are 1.9997–2.0001. A +0.001 circulation change produces 82,407.63 J against 82,365.16 J predicted, a 0.0516% error against the original 10% limit. Twelve additional half-step physical pairs pass. At the same 2.63671875 s horizon, the finer effect is 82,938.53 J, a 530.90 J shift or 0.6446% of the original prediction, below the 1% numerical limit. This is a paired screen, not a continuum bound. The cycle costs 94.13 guarded seconds at 2821.99 MiB peak. Longer horizons, other controls, physical source/heat feedback, nonlinear physics, and global adoption remain unverified. The [joint transport through limiting energy and the paired time screen](../../benchmarks/results/optimization-continuation/background-joint-transport-horizon-decision-v1.json) extends the verified native conservative turbulence-transport interval through 2.63671875 s and its first limiting finite-background debit. Independent donor-face operators, funded CN/source calculations, joint exponential/ODE moments and scalar feasible-limit roots retain all original physical checks. On the third interval, background mixing falls to 31.55–31.73% of the requested rate while every energy store remains nonnegative. Fifteen actual physical pairs verify the three-interval circulation sensitivity, including three reused baseline pairs. All 208 observations, 90 grouped differences, 48 step allocations, 16 cumulative allocations and the complete reverse contraction pass; the final 150-field checkpoint replays exactly. The original +0.001 circulation change produces 80225.57 J against 80183.10 J predicted, a 0.053% error against 10%. Taylor orders 2.0000–2.0006 exceed 1.8. Twelve half-step pairs also pass all physical checks. At the same horizon, the finer effect is 80756.57 J, a 531.01 J shift or 0.6622% of the frozen prediction, below the original 1% limit. This is a paired screen, not a continuum bound. Exact joint energy moments remain a distinct research time formulation from native explicit advection. The three cycles cost 126.79 guarded seconds at 2869.75 MiB peak, with 30 new native requests and four derivative calls. The [fixed-domain spatial decision](../../benchmarks/results/optimization-continuation/background-joint-transport-spatial-decision-v1.json) now parks spatial interpretation of this two-cell fixture. A nonnegative smooth energy field reproduces the actual 1:5 coarse averages, total initial TKE and exactly empty vertical energy level; a fixed smooth circulation reproduces the original face velocities. Independent roots first reproduce both saved coarse states, operators and work. Under two-to-four-cell refinement, the original useful response falls from 8696.93 J to 3984.27 J, a 54.22% shift of the frozen original prediction against the declared 1% spatial budget. Separate quadrature, direct face fluxes and ODE roots confirm the result while all original physical gates pass. Omitting only turbulent-energy advection leaves 99.9845% of the spatial discrepancy, so that added generator is not its main cause. The two-cell grid represents twice the circulation-mode kinetic energy of the finer grids; the control is not renormalized. Four and eight cells agree on that energy, yet their useful responses differ by 7.82% of the frozen four-cell effect, also above a separately declared 1% reference screen. The eight-cell response is 3672.61 J. All eight new local roots retain the original physical criteria and independent moment checks. The three cycles cost 2.07 guarded seconds at 87.88 MiB peak, with no native model steps or automatic differentiation. Discrete derivative and paired-time successes remain valid in their recorded scopes. This one smooth continuation neither identifies a unique continuum problem nor establishes spatial convergence. The [continuum cap and capped-moment reference](../../benchmarks/results/optimization-continuation/background-capped-transport-decision-v1.json) now rules out further refinement of that fixed continuation under the uncapped law. Its exact initial free-length/cap maximum is 1.0061155, exceeding the original strict limit of 1 at the lowest interface. Independent quadrature and conditional CN reconstruct the saved two- and eight-cell initial-or-mean cap measures. The field, control and criterion are retained. Exact isolated capped energy/work/heat moments agree with independent integration through cap release; the old viscosity-from-mean-energy formula is invalid in that regime. A separate coupled reference integrates energy, viscosity and heat moments with the actual capped/floored constitutive law and saved dissipation flag. It reproduces the earlier eight-cell uncapped root and work, then converges at both original circulation inputs on 32 cells, where the cap is active. All trajectories remain nonnegative, including the initially empty energy cells. The original root, bank, source, mixing-work, inventory and global recovery criteria pass; independent DOP853 and RK45 moment differences are below 5.4e-15. This is a new capped-regime research time formulation, not a passing replacement for the original inactive-cap gate or native TKE time stepping. The first-interval finite effect is 3596.06 J, with no derivative prediction claimed. The three decisions cost 2.89 guarded seconds at 88.52 MiB peak, with two local roots and no native steps or automatic differentiation. The [capped spatial and reference-sensitivity decision](../../benchmarks/results/optimization-continuation/background-capped-spatial-sensitivity-decision-v1.json) now passes the separately declared 32-to-64-cell capped-reference screen. The original useful circulation effect changes from 3596.06 J to 3587.96 J, a 0.2252% shift of the frozen coarse effect against 1%. Independent point-work discrepancies stay below 0.00012 J against a 0.01 J budget, with the original physical criteria retained. This remains a paired screen. An implicit reference sensitivity through the capped moments and coupled mean coefficients then passes the original signed radii, coefficient/work finite-difference tolerances, Taylor threshold and useful-prediction criterion. The +0.001 effect is 3587.96 J against 3585.76 J predicted, a 0.0615% error against 10%; Taylor orders 1.9992–2.0008 exceed 1.8. Advected-tracer changes enter both the CN predictor and its incoming stratification. The failed incomplete reference control chain is retained; the correction reuses the unaffected coefficient Jacobian and saved ordinary states. Scalar root-adjoint agreement is reference evidence, not a native full-state adjoint claim. The three decisions cost 10.34 guarded seconds at 411.02 MiB peak, including failure and repair, with five new local roots and no native model steps or automatic differentiation. The [symmetric spatial and first-limit result](../../benchmarks/results/optimization-continuation/native-symmetric-spatial-first-limit-decision-v1.json), earlier zero-V/meridional linear-EOS records, [zero-forcing quadratic result](../../benchmarks/results/optimization-continuation/quadratic-native-decision-v1.json), [nonlinear refinement](../../benchmarks/results/optimization-continuation/quadratic-refinement-decision-v1.json) and [signed boundary correction](../../benchmarks/results/optimization-continuation/quadratic-surface-decision-v1.json) retain their scopes and original failures. The [heated nonlinear decision](../../benchmarks/results/optimization-continuation/quadratic-heated-decision-v1.json) now verifies the corrected positive-heated quadratic-EOS2 composition through one H. All 163 physical-field differences, independent centered-boundary/conversion/source/CN/funding derivatives and four new physical audits pass at the original signed scales. Predicted/actual useful changes are 2,037.37411/2,038.41777 J, a 0.05123% error below 10%; both Taylor orders exceed 2.0002 against 1.8. A fresh heated-case reverse has 164 finite input cotangents, exact 176-field replay and a 4.71e-11 J contraction discrepancy. Its own finer native response is 2,032.18707 J, a -6.23070 J shift with a separate 0.04 J point allowance, below the frozen 20.37374 J budget. It agrees with the independent reference within 0.00015 J. Uniform time halving at the identical duration gives 2,038.65965 J, a +0.24189 J shift with a separate 0.06 J allowance. Original startup/subsequent momentum phases, complete histories, strict stores, signed-boundary finite enthalpy recovery, pressure, continuity and free surface pass all six finer physical audits. These are paired screens, not continuum bounds. The five decisions cost 220.79 guarded seconds; combined active effort across the continuation gap is not reliably measured. This completes the promised bounded heated investigation. Stop further short-fixture controls and doublings. The [wind-stage energy decision](../../benchmarks/results/optimization-continuation/quadratic-wind-stage-decision-v1.json) now passes that isolated mechanical boundary test. A designed stress of ±123.779 Pa is an amplified component discriminator, not representative ocean forcing. Native resolved wind work agrees with its independent quadratic calculation. Total mechanical residuals stay within 2.28 J against original component bounds above 6269 J. Stored friction credit passes; post-wind recomputation would misassign about 1.583 billion J. Nine component kernels cost 5.18 guarded seconds, with no new root or complete interval. The [coupled wind decision](../../benchmarks/results/optimization-continuation/quadratic-wind-coupled-decision-v1.json) now verifies two original intervals with constant positive designed stress. The first retains accepted friction/source/thermodynamics; wind changes resolved velocity and the second friction transfer. Extra source of 3.17325 billion J funds 3.75532 million J extra mixing and 13.1447 million J dissipation; 3.15635 billion J remains physical TKE. All 128 background columns limit in the second interval with strict nonnegative stores. Independent full physical audits and separate wind/other-momentum/pressure work pass. Three missing intervals cost 38.22 guarded seconds with no AD. This completes the short wind/source composition, without a wind sensitivity or numerical-accuracy claim for that effect. Stop synthetic-fixture extensions. The [saved global demand decision](../../benchmarks/results/optimization-continuation/global-saved-tke-demand-decision-v1.json) identifies a relevant global demand: 99.9385% of retained endpoint negative-energy deficit lies in incoming-stable/nonpositive-TKE cells, where vertical mixing supplies 99.9892% of positive debits. Exact archived source branches, phase, W volumes and original TKE/EKE budgets pass independent reconstruction. Captured credits include surface correction and nonlinear conversion; neither is adopted as a replacement physical supply. The diagnostic costs 0.41 guarded seconds with no ocean steps. It does not establish accumulated cause or a valid initialization. The [actual-column EOS5 energy decision](../../benchmarks/results/optimization-continuation/eos5-column-increment-decision-v1.json) verifies that prescribed floors set both coefficients on all 13,364 qualifying wet nodes. In one actual 14-level EOS5 column, ordinary enthalpy subtraction, rounded endpoints and a quadratic-style centered conversion miss the original 464.88 J bound by 16.87 million, 11,450 and 6,242 J respectively. A separate preserved-increment/high-low-carry and path-integrated conversion mechanism reduces finite-energy error to 0.0056 J; independent buoyancy-work error is 0.000043 J against 0.01 J. All original recovery, inventory and point-work criteria pass for that isolated demand calculation. Three decisions cost 6.00 guarded seconds including a retained missing-dependency failure. No funded rollout, portable native implementation or derivative claim follows. The [actual-column funding decision](../../benchmarks/results/optimization-continuation/eos5-column-funding-decision-v1.json) now verifies that operator-level funding with exact resolved-KE withdrawal and finite EKE debit. The selected common heat-profile fraction is 0.11834% at the 86400 s consumer clock and 5.68023% at 1800 s, with the same 1800 s source. Their factor of 48 follows the fixed-operator coefficient-times-clock identity. Strict stores and all original energy/precision gates pass. Finite source credit is only 0.46757% of full-profile work; granting all captured positive legacy credits, including unadopted correction/conversion, raises the accounting bound to only 4.82349%. Internal redistribution alone cannot supply that full demand under fixed powers. These two decisions cost 4.76 guarded seconds, with no native integration or AD. The [prognostic-column decision](../../benchmarks/results/optimization-continuation/eos5-column-prognostic-decision-v1.json) now verifies one prognostic actual-column EOS5 root with concurrent energy transport/dissipation and explicit clocks. Root residual is 1.23e-15; finite-energy error 0.000019 J and independent point-work error 0.000001 J meet original bounds. Viscosity remains at its floor; a checked frozen-system comparison bounds raw viscosity below 1.8% of activation, so that result does not establish changing friction production. An unchanged positive-energy 170E/54S profile supplies active viscosity, but its bounded solve exhausts 64 conditionals before the original 1e-13 root-iteration criterion. All completed stages remain nonnegative; no active-feedback physical pass follows. Three decisions cost 12.63 guarded seconds. The [active-friction reference decision](../../benchmarks/results/optimization-continuation/eos5-active-feedback-decision-v1.json) now resolves that obstacle. Independent integration exposed mean-viscosity mapping error at floor crossings. Event-resolved propagation of the same law, with certified branches and independent 80-digit checks, reduces relative mapping error to 4.01e-17. The active-profile root converges within 64 completed maps at residual 1.94e-16. Reusing its saved state completes all original physical, moment, bank, finite-energy and point-work checks. Viscosity-excess friction credit is 124.23 million J; global energy residual is -0.000383 J against 464.88 J and work-reference error is 0.000059 J against 0.01 J. Observer and recovery failures are retained; no energy, forcing, criterion or evaluation-cap change was made. Six decisions in this activation cost 36.65 guarded seconds. This is one coupled actual-column reference, not native/global or time-accuracy support. The [native-history decision](../../benchmarks/results/optimization-continuation/eos5-prandtl-history-decision-v1.json) identifies one intermediate native Prandtl branch after carrying generated friction history. The exact added branches match 161 archived-native coefficient cases, with maximum heat-coefficient discrepancy below 2e-19. History-aware events agree with independent 80-digit propagation to 4.08e-17 relative mapping error and retain the zero-history result. The source-limited heat coefficient changes 5.51% at one endpoint depth; this is a constitutive diagnostic, not a new trajectory or temporal error. Three decisions cost 2.49 guarded seconds with no new root, ODE or AD. The [actual-column temporal decision](../../benchmarks/results/optimization-continuation/eos5-column-temporal-decision-v1.json) passes that paired screen with the native histories carried forward. Two 900 s/43200 s halves differ in mixing by 1.95583 billion J, or 0.07319% of initial physical TKE, below the frozen 26.72195 billion J limit. Heat, friction, conversion, finite enthalpy and final TKE also pass. All original physical, bank, root, moment, finite-energy and point-work checks pass independently at both halves. Adapter/cache-selection failures are retained; the converged first root was reused with immutable state/residual checks. The temporal experiment costs 15.74 guarded seconds including failures, within its original 120 s cap. This is a reference paired screen, not a convergence-order, continuum or native capability claim. The [native conditional decision](../../benchmarks/results/optimization-continuation/eos5-native-conditional-decision-v1.json) reproduces the accepted actual-column mixing means with a fully native conditional calculation and original root, independent moment, event, energy-source, conservation and work-precision criteria. A direction through all mean coefficients includes native diffusion, EOS5 stratification, shear, transport and background funding. Its forward and reverse variations pass original finite-difference and Taylor requirements and independent 80-digit variational equations. The reverse mixing-work discrepancy is 0.000195 J against 0.01 J. The [native preparation decision](../../benchmarks/results/optimization-continuation/eos5-native-preparation-decision-v1.json) retains the direct-density-subtraction failure and successful density-path repair. The [finite physical-response decision](../../benchmarks/results/optimization-continuation/eos5-native-finite-response-decision-v1.json) now verifies that local implicit response against four self-consistent physical roots at the original signed trial sizes. Independent physical and precision checks pass, the predicted mixing change has 0.0500% error, and a matched-duration half-step comparison with updated energy stores and generated source history passes its separately frozen response and inherited allocation criteria. This reaches the declared short-column milestone. It provides neither a continuum error bound nor a longer-term or representative global response. The [published response example](../../benchmarks/results/optimization-continuation/eos5-response-package-decision-v1.json) saves that experimental mean solve and explicit incoming-energy response in draft PR910 at fff4a917. Independent-reference and rejection checks pass on both supported JAX runtimes with fallback/compiled column solvers. The [native energy-response decision](../../benchmarks/results/optimization-continuation/eos5-native-energy-response-decision-v1.json) now verifies finite dynamic-enthalpy and nonlinear-conversion observations through that physical mean adjustment. Native forward and complete implicit adjoint responses agree with independent actual-pressure variations; original signed physical prediction and separately specified matched-time energy-response screens pass. All 16 remote checks passed for the energy calculation at c63b288c in draft PR910. The [native zero-start decision](../../benchmarks/results/optimization-continuation/eos5-zero-start-decision-v1.json) now verifies a separate actual fresh column from exactly zero incoming turbulent energy and source history, using unchanged finite sources. An independent bound accounts for the minimum mixing length within the original moment, work and energy-bank criteria; native physical reconstruction and the original mean residual pass. The [fresh-history time and normalization decision](../../benchmarks/results/optimization-continuation/eos5-fresh-history-decision-v1.json) now advances generated history through both physical half-steps, but the declared time screen fails with a 1.79% mixing change against 1%. A diagnostic history-only counterfactual attributes more than 99.99% of that discrepancy to the history update. Independent shear reconstruction identifies normalization by raw viscosity below its physical floor. The separately defined [native physical-floor-history candidate](../../benchmarks/results/optimization-continuation/eos5-physical-floor-history-decision-v1.json) now passes a direct native conditional with actual generated history, independent propagation and interval barriers, original root/source/bank/energy/work checks, and the same paired time-allocation screens. Exact CN/carry lineage preserves pressure references; changed intermediate diagnostics are independently propagated and included in the energy checks. This completes the scoped physical startup/history milestone for the candidate. The [fresh-column circulation prediction](../../benchmarks/results/optimization-continuation/eos5-fresh-circulation-prediction-decision-v1.json) now passes the complete carried forward/reverse calculation, all original signed physical trials, and the 1% matched-time physical mixing-response screen. Finite predictions err by about 0.1% at the larger perturbation and have resolved second-order Taylor remainders. A near-root trial exposed a combined startup/energy acceptance failure; requiring the original energy bound before acceptance repairs it within the existing iteration cap. The scoped prediction milestone is complete for this candidate. The [guarded empty-column solve](../../benchmarks/results/optimization-continuation/eos5-startup-physical-solve-decision-v1.json) is saved at 856a3f6a in draft PR910 and reproduces independently audited signed physical trials on the supported JAX versions. It rejects the saved energy-invalid near-root before acceptance; startup moments are unchanged. Full remote CI is pending. The [active-column candidate response](../../benchmarks/results/optimization-continuation/eos5-active-candidate-decision-v1.json) now verifies the changed law on the previously tested active column. A new physical root, independent full-law trajectories and coupled variational calculations, complete native adjoint, original signed finite predictions, and unchanged frozen matched-time screens pass. The larger prediction errs by about 0.05%. The [explicit friction-history experiment](../../benchmarks/results/optimization-continuation/eos5-floored-history-public-decision-v1.json) is saved at e4bc54fb in draft PR910. Independent actual-column moments, energy variations and an analytic below-floor intermediate-Prandtl branch pass on the supported JAX variants; existing native base/negative outputs remain bitwise unchanged. Full CI passed at e4bc54fb after a forcing-download retry. The [friction-history interpretation](../../benchmarks/results/optimization-continuation/eos5-historical-shear-decision-v1.json) now verifies the preceding shear and its friction source. The current-viscosity estimate is a lagged surrogate, but Prandtl number ten applies throughout the tested interval and makes thermal mixing identical to using the recorded shear. This case therefore cannot distinguish the physical interpretations. The [unclipped physical-column admission](../../benchmarks/results/optimization-continuation/eos5-unclamped-admission-decision-v1.json) identifies an unchanged 98°E/66°S four-level profile and aligns its water state with stored friction. Its first physical step passes the original independent checks and creates causal column history. At the next start, using current viscosity or the reconstructed preceding shear gives different Prandtl numbers, so a physical comparison is now informative. The [physical friction-history comparison](../../benchmarks/results/optimization-continuation/eos5-unclamped-history-comparison-decision-v1.json) now verifies both energy-balanced solutions from that same incoming state: retaining preceding shear reduces mixing work by 13.13%. A research event repair handles the independently confirmed upward crossing of the background-diffusivity threshold. The [matched-time friction-history decision](../../benchmarks/results/optimization-continuation/eos5-unclamped-time-and-prediction-decision-v1.json) finds a 7.26% matched-time miss when the stored power is divided by current viscosity. A controlled replay identifies the midpoint power refresh as the main cause. Carrying preceding shear passes with normally updated history, a 0.11% baseline shift and a 0.30% shift in the signed response to incoming turbulent energy. Full-step finite predictions pass. The conclusion applies to the tested column and clocks. All16current-head PR910 checks passed after one forcing-download retry; the original failure is retained. The original native time failure remains negative. A conservative source-rounding bound repair is saved at a5fa19e5 in draft PR910, with all physical outputs preserved; new-head CI is pending. Full Veros-step and broader-control derivatives remain unverified. Representative source/initialization and global preparation remain open. The [numerical continuity repair](../../benchmarks/results/optimization-continuation/continuity-prefix-ci-repair-decision-v1.json) remains in open PR #887 at cc35f539. Its [terminal CI record](../../benchmarks/results/optimization-continuation/continuity-production-ci-v7.json) confirms all 16 checks succeeded, including both JAX runtimes; nothing was merged. Research physics is not deployed. All protected sources, original cases and failures remain preserved. No broader-control, inference, boundary-continuity or adoption claim follows. No prior funding/time, nonlinear or global claim transfers automatically. Ordinary-native Taylor failure and physical adoption remain open. No Taylor threshold, scheme or useful-point admission changes. All-zero/multiple-empty exclusions, original hour failures, tiny-signal precision floors and nonlinear/global limits remain.

Background source interpretation, nonlinear/global support and global preparation
remain open. Preserve V4/V5/V6, core sources and all earlier failures.
