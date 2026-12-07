# Separate grid-accuracy and physical-passage studies

The grid study changes numerical coordinates on a fixed physical domain. The
passage study changes the domain and asks about finite exchange. They have
different controls, initial-value problems and reference requirements. Neither
new specification completes an unresolved original matrix case.

## Fixed-domain grid accuracy

The selected next grid study retains the global 4° horizontal domain, its
physical bathymetry, forcing, fifteen vertical levels and total reference depth.
Only positive vertical-width coordinates vary. Preserve wet depths and tracer
and momentum histories through conservative remapping. Bathymetric depth and
channel-opening controls are fixed. The selected version uses prescribed positive
mixing, no prognostic TKE/EKE/IDEMIX and the named nonstable neutral policy. It is
a separate conditional physical model, with no turbulence-policy adoption claim.

The [fixed-grid implementation](../../benchmarks/ad_demos/fixed_grid.py) uses one
width coordinate `a`, multiplying reference widths by
`exp(0.15*a*linspace(-1,1,15))` and retaining their 5200 m sum. Bathymetry and
channel geometry stay fixed through all coordinate changes.
The physical bathymetry selected once at mid-bottom-cell depths stays frozen.
The stock surface salinity-restoring conductance depends on top-cell thickness;
this study retains the conductance associated with the reference 50 m surface
cell while moving levels. Monthly forcing data remain fixed.

Use an independent refined integration with aligned horizontal boundaries,
physical wet depths and additive physical comparison measures. Freeze its
forcing, preparation and observations before fitting. Evaluate temperature and
salinity on fixed physical depth intervals and regional areas, using the same
observation operator for every candidate. Include shallow seasonal and deep
intervals rather than following moving cell centers. A constant-field control
must remain invariant under grid movement. Independently evaluate the final
candidate and useful finite width changes. Native model budgets retain their
own measures.

The fixed intervals are 0–200, 200–1000, 1000–3000 and 3000–5200 m below the
surface. Regions are 80°W–20°E, 15–65°N and all longitudes, 65–30°S. Analytic
spherical cell/region intersections give additive areas even when boundaries
cut cells. Conservative quadratic column integration supplies the T/S means.
The same regions, depth intervals and 0.05 K/0.02 g kg⁻¹ comparison units apply
to every candidate and the independent reference.

The [native static preflight](../../benchmarks/results/optimization-continuation/fixed-grid-native-verification.json)
passes at six coordinates from -0.25 to 0.25. Physical depths change by at most
`9.1e-13` m and topology is identical. Independent reconstruction verifies all
nine tracer/momentum histories, with maximum relative inventory residual
`6.6e-16`, and reproduces the profiles within `5e-14`. Constant observations and
uniform-state restoring flux pass. A native observation functional agrees in
JVP/VJP and ordinary differences at 0.01, 0.003 and 0.001. Three portable
float64 tests pass. The initial test attempt used float32 against these
double-precision criteria and is preserved separately. No tolerance changed.
The global guard takes 136.9 seconds at 1412 MiB host RAM, with no ocean steps
or fine-grid allocation.

The [local global-grid result](../../benchmarks/results/optimization-continuation/geometry-local-completion-verified.json)
retains its original all-checks-passing scope. The proposed finite-horizon study
requires the native full-state reverse gate and a complete objective/reference
audit. The static physical observation map is verified; the finite-horizon
scientific criterion remains open. The next
[one-day reference gate](../../benchmarks/results/optimization-continuation/fixed-grid-reference-gate-v2-specification.json)
freezes a distinct 180 × 80 × 30 native model on the original physical domain.
Its initial data are reconstructed once from the reference carry, never from a
candidate. Only after domain, inventory, actual scientific-objective and native
checkpoint products pass may a separately budgeted thirty-day comparison proceed.

That [one-day gate passes](../../benchmarks/results/optimization-continuation/fixed-grid-reference-verification.json)
with the actual independent reference. JVP and checkpoint VJP are
`-0.0138493753483091` and `-0.0138493753483231`. Ordinary differences agree at
0.003 and 0.001; the 0.01 scale fails and remains failed. The score is
0.0161561 at coordinate 0.05 and 0.0139032 at coordinate 0.25, a useful finite
change of about 14%. An independent reconstruction verifies both profiles and
the coarse/refined physical restoring laws. The guard costs 506.4 seconds at
3590 MiB host RAM. The initial driver attempt is interrupted after identifying
an invalid result attribute, before scientific products, and is preserved.

The [refined reference continuation](../../benchmarks/results/optimization-continuation/fixed-grid-reference-thirty-day-verification.json)
then reaches thirty days, reusing its two verified prefix steps and advancing
58 new fine steps. It has no candidate or AD dependence. Every per-step CFL
screen is below the predeclared 0.5 limit, with maximum 0.158. Independent profiles
at days 10, 20 and 30 agree within `8e-15`. This forward-only worker takes 80.3
guarded seconds at 1616 MiB host RAM, 1.41 GiB active GPU buffers and a 2.00 GiB
allocator pool.

The [thirty-day coarse study](../../benchmarks/results/optimization-continuation/fixed-grid-thirty-day-verification.json)
then passes native transpose, full endpoint replay and finite full-carry gradient
checks. Its objective and all four regional profile groups fail ordinary
differences at all three declared scales, 0.01, 0.003 and 0.001. The program
stops before useful finite changes and fitting. A separately specified
[ice-mask probe](../../benchmarks/results/optimization-continuation/fixed-grid-ice-gate-verification.json)
reproduces the smallest failed pair and finds identical masks at every step.
No frozen-mask model was executed. The finite-response mechanism remains
unresolved, so unchanged grid fitting is deferred. Neither numerical transpose
agreement nor the reference construction establishes a completed accuracy study.

## Two-reservoir passage, version 1

The implemented [geometry preflight](../../benchmarks/ad_demos/passage.py) uses
a 120 km × 120 km × 800 m Cartesian domain with 12 × 12 × 16 cells. Each layer
is 50 m thick. A one-column transverse ridge separates two closed reservoirs;
four dry columns across a 40 km aperture can open to at most 300 m. The linear
equation of state and prescribed mixing isolate this idealized geometry study
from global neutral/TKE adoption. The configuration has no wind or tracer
boundary forcing.

The [preflight report](../../benchmarks/results/optimization-continuation/passage-native-preflight-v1/result.json)
passes 32 native geometry, initialization and diagnostic checks. Native wet-face
connectivity changes from two components when closed to one when open. At
depths 100, 175, 225 and 300 m, entrance areas are 4, 7, 9 and 12 million m².
Native volumes agree with the independently calculated excavation volumes.
Continuous bottom fractions below 0.1 are excluded. The admissible family is
piecewise smooth and includes topology changes; it is not a globally smooth
coordinate through zero opening.

Nearest-layer realization chooses the shallower depth at a tie. Openings at
175 and 225 m become 150 and 200 m and each loses `1e10 m³` of excavation.
These are explicitly inequivalent designs. Exact-layer depths can be compared
at equal volume, but that alone establishes neither equivalent resistance nor
equivalent flow. A later continuous/discrete comparison must preserve the
declared physical quantities and evaluate both forward.

For east-positive section velocity, record eastward and westward flux
magnitudes separately. Their difference is net transport; their minimum is
paired exchange. A manufactured counterflow gives 0.6 Sv in each direction
and zero net transport. The min/max convention is nonsmooth at zeros and ties
and needs its own derivative checks before optimization. During a transient,
net transport need not vanish: it balances the receiving reservoir's surface
storage. Do not impose the equilibrium zero-net identity on this finite response.

## Ordinary finite-response evidence

The [whole-cell pilot](../../benchmarks/results/optimization-continuation/passage-whole-forward-v1/result.json)
uses native NumPy timesteps and SciPy pressure solves. Independent prescribed
geometries at 100, 200 and 300 m start from rest with a one-Kelvin temperature
contrast between the reservoirs and stable vertical stratification. Initial
concentrations are fixed across geometries; their different volumes mean they
are distinct initial-value problems. This does not simulate excavation and
inventory redistribution of one common initial ocean.

| Sill depth | Paired exchange at four hours | Net transport at four hours |
| --- | ---: | ---: |
| 100 m | 0.0557642 Sv | -0.00557583 Sv |
| 200 m | 0.232239 Sv | 0.00716580 Sv |
| 300 m | 0.528621 Sv | 0.000149497 Sv |

Tracer inventories stay within the original `1e-12` relative criterion. The
largest sampled CFL is below 0.008. An
[independent reconstruction](../../benchmarks/results/optimization-continuation/passage-native-verification.json)
reproduces all three endpoint fluxes, inventories and section/storage balances
from saved arrays. Endpoint volume-balance residuals are below `7e-10 m³/s`.
This resolves useful finite depth changes within a four-hour initial-value
problem. It establishes neither annual sustained exchange nor an optimum.

The original pilot remains **failed** at its stratified resting-control gate.
At sixteen steps, velocity reaches `1.58e-7 m/s`, above `1e-12 m/s`. The
[controlled diagnosis](../../benchmarks/results/optimization-continuation/passage-rest-diagnosis-v1/result.json)
shows that the first mixing step changes temperature by `1.20e-6 K` at zero
velocity; motion appears at the next step. An independent implicit column solve
reproduces that temperature change. A linear vertical profile with insulated
boundaries is not stationary under the prescribed diffusion, and differing
column depths generate different density adjustments. Both zero diffusivity
with the stratified profile and the original diffusivity with uniform
temperature stay at rest through 48 steps under unchanged tolerances. The
uniform-tracer state is the appropriate exact-rest prerequisite; retain the
stratified mixing response as a separate physical control.

The three guarded workers use 272 ordinary steps in total, 4.59 guarded seconds,
and at most 237 MiB process memory, with a 1500 MiB available-memory reserve.
Eighteen geometry and exact-rest regressions pass. No AD products, moving-domain
remaps, energy-adequacy certificate or optimization are supplied by these runs.

## Matched physical passage response, version 2

The [new native module](../../benchmarks/ad_demos/passage_response.py) retains the
120 km square domain, 800 m reservoirs, 10 km ridge thickness and 40 km aperture.
It initializes analytic volume averages of one physical linear temperature
profile, rather than values at nominal partial-cell centers. The fixed 175 m
opening has a partial bottom cell on 50 m layers and exactly whole cells on
25 m and 12.5 m layers. All realizations have `7e10 m³` excavation volume,
`7e6 m²` entrance area and the same physical initial inventories. This is a
new version; it does not replace the version 1 measurements or simulate
inventory redistribution during excavation.

The [specified four-hour study](../../benchmarks/results/optimization-continuation/passage-response-study-v2-specification.json)
uses depth within fixed coarse topology, checks five transport/storage
diagnostics at 1, 0.3 and 0.1 m, then evaluates useful depths 155 and 195 m.
The native [reconstruction](../../benchmarks/results/optimization-continuation/passage-response-verification.json)
verifies all products and saved endpoint budgets. Paired-exchange JVP and VJP
are `0.00221084665569337 Sv/m`, with default reverse compilation, 93 bitwise
endpoint fields and 83 finite floating carry gradients. Every declared
difference scale passes. The ±20 m paired-exchange prediction errors are
0.00633 and 0.00428 Sv, passing the predeclared 20%-of-change plus `1e-6 Sv`
gate. Uniform rest passes all 48 steps. Maximum CFL is 0.0326 and the largest
relative tracer-inventory drift is `1.68e-14`.

Time refinement passes: 300 s versus 150 s on the coarse grid changes paired
exchange by 2.83%, below 5%. Matched spatial refinements give 0.18348, 0.33579
and 0.59267 Sv. The 2×/4× difference is 43.34%, and coarse/4× differs by
69.04%, both exceeding 10%. Equal physical volume and derivative correctness
therefore do not establish an adequately resolved transport response.

The GPU worker uses 864 ordinary steps, 48 tangent steps, and checkpoint
statistics of 48 original forward, 80 recomputed and 48 reverse steps. It costs
345.1 guarded seconds at 1748 MiB host RAM, with 350 MiB peak active GPU buffers
and a 510 MiB allocator pool. Sixteen device checkpoints peak at 43.25 MB of
logical state payload. CPU compilation still requires host RAM.

The first worker stops after one tangent step because the startup pressure
solver initializes all history slots, making an endpoint-history storage
difference zero. Its failure and 27.6-second cost remain preserved. A native
regression verifies storage using the actual input pressure. Four passage
tests pass, and source comparison verifies unchanged dynamics and criteria.
The initial reconstruction's strict stored-fraction check also remains failed:
at the exact 155 m native bound, the stored fraction is 0.09999999999999998.
The corrected reconstruction verifies the exact physical depth bound and
retains that floating-point representation failure separately.

## Next decision

Defer design optimization at the failed spatial-refinement gates. Investigate
the physical/numerical source of resolution dependence before proposing another
costlier grid. No unique mechanism or converged physical transport follows from
these measurements. The local coarse derivative and useful finite predictions
retain their verified four-hour scope.

For excavation from one common ocean, explicitly select an inventory/momentum
redistribution policy, rebuild geometry and pressure operators, and retain all
histories. The [explicit component-pooling option](../../benchmarks/results/optimization-continuation/wet-component-policy-decision-v1.json) has local numerical
verification: it preserves each target basin's inventories and untouched
separate basins, whereas the documented domain default pools over the whole
domain. Use `with_wet_geometry(..., redistribution="components")` to select it.
Every new component must contain prior water; newly isolated pools are rejected.
The domain default and fixed-concentration bathymetry are preserved. Geometry
products, rest and a two-step native/checkpoint composition verify. The separate
[native closed-water decision](../../benchmarks/results/optimization-continuation/wet-closed-water-decision-v1.json) adds `"water"` to the inventory tuple under component
pooling and native free-surface pressure. Ten measured events and independent
all-history storage sums verify the closed-water option and preserved defaults.
Five focused checks and the two-step closed-water variant pass under unchanged
local criteria. The option retains native reference-volume tracers; energy and
external excavation work remain to be declared and verified before a physical
excavation trajectory. The [saved energy decision](../../benchmarks/results/optimization-continuation/wet-event-energy-decision-v1.json) rejects a zero-work, unforced
interpretation using all pressure histories and independent energy equations.
The native energy diagnostic and reference-density gravitational contribution
change under distinct conventions; neither yields total physical excavation
work. Park physical event adoption until an independently specified storage/work/
dissipation model is available. Next use retained G3 momentum data to address the
original spatial transport failure. Neither
passage version supplies noisy annual inference or additional global support.


## Shared-face pressure and independent refinement axes

The [matched physical stratified-rest test](../../benchmarks/results/optimization-continuation/passage-stratified-rest-verification.json)
identifies a nominal-pressure/physical-partial-center inconsistency in version 2.
A [separate shared-face quadrature](../../benchmarks/results/optimization-continuation/passage-pressure-verification.json)
passes linear stratified rest, native products/replay, all original difference
scales, useful finite depth changes and timestep refinement. Fine-pair transport
error remains 43.30%, retaining the failed spatial gate. This process-local
linear-EOS candidate disables energy conservation and leaves the established
pressure/enthalpy identity untouched. It is not a production physics adoption.

The independently verified axis comparison holds the timestep at 75 seconds and separates
horizontal and vertical refinement. It reuses the existing 4×4 response only
after all 93 initial fields match bitwise, then evaluates 2×2, 2×4 and 4×2
combinations on the same physical domain, opening and initial tracer field.
The [independent reconstruction](../../benchmarks/results/optimization-continuation/passage-resolution-axes-verification.json)
verifies matching inventories and the following exchanges, all at a 75 s timestep.

| Horizontal cell width | Vertical layer width | Paired exchange at four hours |
| --- | --- | --- |
| 5 km | 25 m | 0.330666 Sv |
| 5 km | 12.5 m | 0.336353 Sv |
| 2.5 km | 25 m | 0.582296 Sv |
| 2.5 km | 12.5 m | 0.592606 Sv |

Horizontal refinement changes paired exchange by 43.2%, versus 1.69–1.74% for
vertical refinement. This attributes the measured dependence to the tested axes
without resolving the continuum flow, uniquely identifying its physical mechanism,
or establishing an optimum. Retain both original all-axis failures. A new passage
campaign should target horizontal adjustment and account for its measured cost.


## Resolved initial-front intervention

The [smooth-front experiment](../../benchmarks/results/optimization-continuation/passage-smooth-front-verification.json)
changes the initial horizontal temperature anomaly to a fixed 40 km C² transition,
using exact occupied-cell averages. It retains the linear EOS, separate pressure
candidate, opening, total heat/salt inventories, vertical25 m spacing and75 s step.
Independent pressure-force reconstruction agrees within `1.35e-19 m/s²`; the
initial force's relative spatial error decreases from 3.95% to 0.95% on the5 km
and2.5 km grids. Endpoint inventories and storage balances pass.

At four hours, paired exchange is 0.120698 and 0.158226 Sv. The relative discrepancy
falls to 23.72%, compared with43.21% for the original sharp field on the same axes,
but still fails the 10% screen. Eastward exchange differs by6.50%, while westward
exchange also differs by23.72%. Thus initial front resolution contributes to the
tested error, and smoothing alone is insufficient. This is a separately declared
physical initialization, not a replacement for the original failure. No optimizer,
continuum certification or width-tuning campaign is admitted. The 384 ordinary steps
cost24.3 guarded seconds at 1096 MiB host memory. Use the saved force and complete
transport histories to discriminate remaining adjustment/geometric effects before
another ocean run.

## Prescribed-density momentum projection

The [saved prescribed-density projection](../../benchmarks/results/optimization-continuation/passage-prescribed-shear-decision-v1.json) reconstructs all 192 retained velocity
steps on each grid. At four hours, removing each y-column depth mean leaves
33.75% shear-transport disagreement, versus 32.00% for full paired exchange and
the unchanged 10% screen. Vertical shear accounts for 97.81% of face-area-weighted
squared velocity discrepancy after conservative y restriction. The absolute-net
term contributes −33.03% of the paired discrepancy, opposing its sign. Net
storage alone is therefore excluded; no unique force mechanism is established.
The saved calculation costs 0.828 guarded seconds with no new model calls.
The [momentum-advection intervention](../../benchmarks/results/optimization-continuation/passage-noadv-decision-v2.json) now connects this projection to a
controlled trajectory test. Independent fixed-density force reconstruction
attributes 101.4% of terminal shear-acceleration disagreement to advection,
with −1.22% from hydrostatic forcing and −0.19% from vertical mixing. Complete
native increments reconstruct within 7.60e-20 m/s². Zeroing only both momentum-
advection contributions reduces the separate E/W/paired spatial errors from
35.30%/32.00%/32.00% to 4.37%/7.20%/7.20%, all below the unchanged 10% screen.

Both original prescribed-density trajectories replay all velocity states and
full endpoints bit for bit on the updated host kernel. Full initialization and
15-field native first-step parity pass. Independent source/array reconstruction
passes 4214 checks, including all replay controls, 384 intervention transports,
pressure, inventories, storage and signed external work. The zero-step platform
preflight failure remains retained. The cycle costs 129.13 guarded seconds,
1174.35 MiB host peak and 187.97 MiB active GPU peak, including 770
ordinary steps (384 platform controls, 384 intervention and two startup controls).

Momentum advection is necessary for the large mismatch in this fixed-density
diagnostic. This does not identify a bug or justify advection-free ocean
physics; all original coupled/refinement failures remain.

The [full-window advection partition](../../benchmarks/results/optimization-continuation/passage-directional-advection-decision-v1.json) reconstructs all 192 saved shear-momentum
increments per grid using occupied continuity, directional finite-volume fluxes
and independent dense column friction solves. Maximum per-step acceleration
residual is 2.32e-19 m/s² and cumulative velocity residual is 3.11e-16 m/s.
Zonal and vertical advection project 56.7% and 47.1% onto the accumulated shear
discrepancy; hydrostatic forcing and mixing oppose weakly, and meridional
advection is negligible.

Conservative staggered-face mapping matches geometry exactly and commutes with
continuity within 5.09e-21 m/s. A same-field/state decomposition attributes
97.14% of the advection-discrepancy projection to different grid processing of
the same mapped fine velocity, versus 2.86% to the mapped state difference.
Matching normal dual-volume footprints with exact 1/4–1/2–1/4 overlap accounts
for 80.21% of that same-field projection, leaving 19.79% on the common footprint.
These signed projections can cancel and depend on the reference direction;
they are not variance shares or proof of a bug. The calculation costs 12.23 guarded
seconds at 302.66 MiB, including a retained boolean-mask conversion failure;
no new ocean, AD or GPU calls.

The [flux-identity and spatial-order decision](../../benchmarks/results/optimization-continuation/passage-flux-identity-order-decision-v1.json) independently derives squared/bilinear
flux identities for this remainder. Zonal variance/curvature and vertical
covariance/interpolation terms reproduce all 192 AB inputs, with acceleration
residual below 5.80e-24 m/s². No unexplained algebraic defect remains on the
inspected common wet slab; general consistency and continuum accuracy do not
follow.

On the same saved velocity field, a separately specified 2.5/5/10 km stencil
test reproduces the existing 5 km geometry exactly and all 192 operators within
4.14e-25 m/s². Both conservative maps commute with continuity. The 10-to-5 km
versus 5-to-2.5 km norm ratio is 0.46988, corresponding to order −1.08965, despite
pattern cosine 0.99821. It fails the separate leading-quadratic forecast screen,
so a quarter-error prediction for another finer ocean run is unsupported.
This does not prove continuum nonconvergence. A new independently supported
error or physical-resolution hypothesis is required before another passage
integration. The original 10% response gates remain unchanged. The cycle uses
6.87 guarded seconds, 194.17 MiB peak and no ocean/AD/GPU calls, including
a retained boolean-comparison reporting failure. Conditional mixed-zero energy-
funding sensitivities are the next actionable ledger question.
