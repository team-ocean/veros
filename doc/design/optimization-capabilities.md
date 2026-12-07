# Capabilities for differentiable ocean experiments

The [35-cell matrix](../../benchmarks/ad_demos/MATRIX.md) defines scientific
programs across seven tasks and five responses. This document specifies the
numerical capabilities they use. The
[implementation and research plan](optimization-implementation-plan.md) sets
execution priorities, completion criteria, and bounded research decisions.
[Support status and decision gates](optimization-completion-gates.md) are the
authoritative current summary. The [M0 report](optimization-baseline.md) records
the historical missing-interface and smoke baseline.

Interfaces and numerical foundations now exist across the seven systems below.
Their availability does not establish support for every configuration or
composition. A capability claim needs a specified physical model, response,
controls, observations, horizon, sources, runtime, and independent validation.
The original global acceptance lane keeps its criteria. Basin studies and
completed scientific failures establish their own recorded scope.

## 1. Numerically reliable derivatives through the intended physics

Primal, tangent, adjoint, independent finite-difference, and useful finite-update
calculations must agree for the scientific response being claimed, including
its preparation, seasons, physical options, and checkpoint replay. A local
check cannot establish a general supported horizon.

The [unstable-column](tke-gradient-investigation.md) and
[surface-stencil](neutral-parity-investigation.md) neutral investigations have
different physical scopes. Explicit neutral-slope and positive-updated-TKE
policies require their own forward and derivative validation. Intended energy
interpretation, physical admissibility, and budget requirements must be stated
before a modified formulation supports a scientific conclusion. The
[formulation decision](neutral-tke-formulation-decision.md) retains these choices
as research configurations and defers further ten-year constrained optimization
until the nonnegative energy and mixing-work requirements are met.
A separate [native finite-bank prerequisite](../../benchmarks/results/optimization-continuation/native-finite-energy-primal-v1-verification.json)
now verifies actual tracer/friction kernels, resolved shear, conservative
W transport and positive banks for a flat four-layer linear-EOS tile. Separate
heat ledgers retain backward-Euler damping and TKE dissipation. Selected native products and
[homogeneous temporal allocation](../../benchmarks/results/optimization-continuation/native-finite-energy-temporal-recovery-v3.json)
now verify. The original hourly step misallocates mixing despite closed budgets.
A separate [coupled-rate common-hour case](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-hour-saved-v1.json)
changes stratification by 1.130% and passes unchanged physical/allocation gates.
PE/heat allocation converges at resolved order 0.996, with a fine-pair change of
0.00130% of initial bank. Its [complete one-hour products](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-feedback-ad-hour-saved-v1.json)
now pass for the original two log controls and 60 physical output features,
including both original finite scales and independent physical reconstruction.
A separate [shear-funded case](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-shear-hour-saved-v1.json)
passes source/energy accounting but fails original time accuracy, with 13.98% and
28.77% fine-pair mixing/heat changes against a 1% bank limit. A separate
[joint mean-energy column screen](../../benchmarks/results/optimization-continuation/continuous-production-column-saved-v2.json)
reduces those differences to 0.489%/1.503%, but heat and shear transfer still fail
1%. A separate [midpoint column hour](../../benchmarks/results/optimization-continuation/centered-production-hour-saved-v1.json)
passes the same original-resolution temporal/source gates with PE/heat differences
0.000287%/0.001006% of initial bank and resolved order near two. A [native
midpoint mechanism](../../benchmarks/results/optimization-continuation/native-midpoint-production-saved-v1.json)
verifies two 14.0625-second steps with independent equations/source/budgets and
column parity. The [native refined hour](../../benchmarks/results/optimization-continuation/native-midpoint-production-hour-saved-v1.json)
now independently passes original temporal/source gates, with the same second-order
allocation and 20.59% stratification change. [Local native midpoint products](../../benchmarks/results/optimization-continuation/native-midpoint-ad-preflight-saved-v1.json)
now pass for energy/stratification/shear, original FD scales and 92 physical
features. The [complete 256-step native midpoint products](../../benchmarks/results/optimization-continuation/native-midpoint-ad-hour-saved-v1.json)
now pass for the same controls/features, original FD groups and complete-carry
checkpoint contractions, with 3072 independently reconstructed perturbed pairs.
A separate [finite shear trial](../../benchmarks/results/optimization-continuation/native-midpoint-finite-shear-saved-v2.json)
predicts mixing within 3.91% at +0.01 log initial shear, passing its explicitly
scoped 10% finite-effect budget and original temporal/source gates. This establishes
one useful finite trial in the stated homogeneous positive-bank fixture. A
separate [absolute-coefficient candidate](../../benchmarks/results/optimization-continuation/native-midpoint-zero-bank-saved-v1.json)
now preserves the local positive-bank step and an exact absorbing all-zero state.
Its [physical right products](../../benchmarks/results/optimization-continuation/native-midpoint-boundary-products-saved-v1.json)
verify one energy amplitude/140 features against independent flux/energy limits
and original numeric budgets. This is no full-carry boundary smoothness or V3
full-hour claim. A separate [native vertical-bank transport mechanism](../../benchmarks/results/optimization-continuation/native-wbank-transport-saved-v1.json)
now imports TKE into an empty interface and funds its actual mixing under the
original source/root/budget checks, with no-transport and exact-zero controls.
Its column local error order is 2.97 versus 2.05 for delayed transport. The
[native transported-bank common hour](../../benchmarks/results/optimization-continuation/native-wbank-hour-saved-v2.json)
now independently passes original temporal/source gates, with fine mixing/heat
differences 0.00161%/0.00557% of initial bank and orders near two. Stratification
changes 14.97%, with all 1792 transitions covered and caps inactive. Its
[local physical products](../../benchmarks/results/optimization-continuation/native-wbank-ad-preflight-saved-v1.json)
now pass three initial log controls/156 features, original scales and numeric
budgets, complete seeded transpose and independent source/transport/energy checks.
Fixed positive-reference observers remain defined at the empty interface.
The [exact 256-step transported-bank products](../../benchmarks/results/optimization-continuation/native-wbank-ad-hour-saved-v1.json)
now pass complete-carry checkpoint contractions, original final FD scales/budgets
and cumulative global allocation checks, with 3072 independent physical FD pairs.
Auxiliary 1e-3 imported-energy groups remain failed at steps 101-108; finer-scale
and saved curvature evidence retain that transient limitation. The final hour
pass does not establish accurate linear predictions at every intermediate time.
A separately specified [finite-hour trial](../../benchmarks/results/optimization-continuation/native-wbank-finite-decision-v1.json)
admits +0.005 log shear with 5.86% mixing-prediction error against 10%, and 0.0222%
numerical contamination against 1%; its own refinement passes original physical
and temporal/source gates. The +0.01 point fails at 11.25%, and the original joint
trial remains failed. This establishes one useful finite point. A useful range,
broader mixed-zero states, signed deficits, horizontal transport/advection and
nonlinear-EOS work remain required. These research compositions establish no
default/global turbulence support. A [saved global source discriminator](../../benchmarks/results/optimization-continuation/global-work-funding-decision-v1.json)
shows that funding interior prescribed mixing work alone leaves 2412 negative
cells per matched geometry. Surface work drives the residual in the frozen
equations, requiring an explicit boundary-energy interpretation before a native
background-bank study. A [native linear-EOS boundary-input test](../../benchmarks/results/optimization-continuation/native-surface-boundary-decision-v1.json)
now verifies that prescribed surface input accounts for the surface PE diagnostic
in six isolated compositions. The separate interior-work-only TKE candidate stays
exactly zero under pure boundary forcing and recovers explicit boundary PE budgets
within the original absolute bound. A separate [native V5 finite-bank pilot](../../benchmarks/results/optimization-continuation/native-background-bank-decision-v1.json)
now verifies six zero-physical-TKE short steps with signed forcing and zero/ample/
limiting background funds, plus the exact V4 control. Actual centered tracer work
debits a carried finite bank; both reservoirs remain nonnegative without clipping.
The limiting flux selects about 14.47%, and all native equations, finite PE/boundary
and bank checks pass original physical criteria. A separate [concurrent native-bank test](../../benchmarks/results/optimization-continuation/native-background-concurrent-decision-v1.json)
now verifies four short mixed-empty sheared steps with signed forcing. Physical
and background work, midpoint shear, transported physical-bank moments, heat,
both per-interface balances, boundary input and full energy/inventories pass
original criteria, without negative reservoirs or clipping. A [limiter product repair](../../benchmarks/results/optimization-continuation/background-limiter-products-decision-v1.json)
now retains the V5 active budget-sensitivity failure and verifies a separate V6
scalar implicit derivative on saved active/ample branches. Original-scale FD,
independent analytic and reverse checks pass; four full native primal replays
preserve all 150 endpoint fields bitwise. The suboperator holds physical
diffusivity as an input. A separate [full-native V6 one-step preflight](../../benchmarks/results/optimization-continuation/native-background-ad-preflight-decision-v1.json)
now verifies four initial log controls, 208 features, full 150-field checkpoint
contraction, all 120 original-scale groups and 64 derived allocation checks.
Independent physical reconstruction covers all 17 ordinary pairs. This clears
the local coupled derivative gate for the declared fixed family. A separate
[native V6 one-hour accuracy test](../../benchmarks/results/optimization-continuation/native-background-hour-decision-v1.json)
now passes original physical allocation/source gates, with independent coverage
of all 1792 transitions and verified prefix reuse. Background flux stops after
the first step while funded physical turbulence continues, with no negative
bank or clipping. Physical refinement is near second order; the separately
scoped background screen passes at 0.0176% of its own initial funds and order 0.973.
The [exact-hour V6 product decision](../../benchmarks/results/optimization-continuation/native-background-ad-hour-decision-v1.json)
retains a failed four-control gate: weak background-to-physical-TKE errors are
0.688%/3.092% at the original scales. The other 118 terminal groups, both
full-carry checkpoint contractions and 56 cumulative allocation checks pass;
4096 ordinary physical pairs independently verify. A separate 0.01 background
diagnostic gives 0.0980% disagreement with 512 verified pairs, supporting precision
limits without clearing the original gate. An [independent precision reference](../../benchmarks/results/optimization-continuation/native-background-precision-decision-v1.json)
now verifies the intended homogeneous coupled-hour sensitivity: all 15 groups
pass at both original scales with 50 digits and a 70-digit smaller-pair repeat.
TKE errors fall to 0.0000166%/0.00000145%; all 1792 reduced transitions independently
recover equations, spectral moments and full energy budgets. Native binary64
failures remain; full native replay is not claimed. The [V6 finite/boundary decision](../../benchmarks/results/optimization-continuation/native-background-finite-boundary-decision-v1.json)
now admits the separate +0.005 log-shear point with fixed funds: 5.86% prediction
error, 0.0222% numerical-effect contamination, Taylor orders 1.997/1.984 and unchanged
physical/time/source/background screens pass. Independent reconstruction covers
1792 new transitions, with 512 verified Taylor pairs reused. An exact-all-zero
background corner has a nonadditive physical funding-cone derivative; native JVPs
give spurious flux and negative remaining-bank increments. Ordinary gradients
are unsupported there. Explicit one-sided directions or positive smooth families
remain possible reopening conditions. The [mixed-zero funding decision](../../benchmarks/results/optimization-continuation/background-mixed-zero-decision-v1.json) now verifies
a separate V9 numerical precision repair and native one-step inward sensitivities
with exactly one depleted internal bank. All physical, original-scale difference
and complete checkpoint gates pass across three empty-bank patterns and a positive
control. This changes neither the all-zero exclusion nor core/default physics.
The [depletion-history decision](../../benchmarks/results/optimization-continuation/background-depletion-history-decision-v1.json) now verifies initial-funding sensitivity through all 22 native steps (309.375 s), including forward cumulative energy allocations and a complete final-observer checkpoint contraction. Useful physical mixing change remains unadmitted: the existing +0.001 funding effect changes by 3.40% when the timestep is halved, above the original 1% contamination screen, despite 0.079% coarse prediction error. A [funding-timing decision](../../benchmarks/results/optimization-continuation/background-funding-timing-decision-v1.json) using finer first-interval carry and a coarse remainder reproduces the full half-step effect within 0.74 J, identifying initial-expenditure timing at the tested tolerance. The [initial-interval convergence decision](../../benchmarks/results/optimization-continuation/background-funding-prefix-convergence-decision-v1.json) now selects 16 initial substeps for derivative validation: its physical effect differs from 32 initial substeps by 0.3195% of the predicted response, below the unchanged 1% screen. All 288 new physical pairs pass. The [candidate precision decision](../../benchmarks/results/optimization-continuation/background-prefix-precision-decision-v1.json) now verifies full candidate forward products and physical budgets, while the original positive Taylor order fails (0.352 against 1.8). A salt-only arithmetic repair preserves constant salinity and its zero funding tangent, passes nonconstant-profile/inventory tests and improves local buoyancy differences about ninefold. Full repaired-candidate forward gates pass, but Taylor order remains 0.283. No segmented reverse, full time/range/Taylor, useful-point or scheme admission follows. The [higher-precision response decision](../../benchmarks/results/optimization-continuation/background-prefix-decimal-reference-decision-v1.json) now verifies mathematical mixing-work response through all 37 steps with independent 70/90-digit calculations. The native derivative agrees within 7.90e-15 relative discrepancy and reference original-radius Taylor orders pass, while native numerical response error is 3.88e7 times the resolved curvature. The native gate remains failed. Ordinary small-radius reruns remain parked. The [compensated local response](../../benchmarks/results/optimization-continuation/background-compensated-local-decision-v1.json) verifies local compensated primitives and coupled roots with original-radius Taylor orders 1.983–2.038 and work errors below 0.03% of curvature. The [compensated full-horizon response](../../benchmarks/results/optimization-continuation/background-compensated-history-decision-v1.json) now verifies physical response through all37steps: original-radius orders1.958–2.018, independent90digit work errors<0.081%ofcurvature, conserved physical/bank response. The [full observers and cumulative adjoint](../../benchmarks/results/optimization-continuation/background-compensated-observers-reverse-decision-v1.json) verifies original208observations/eight allocations for all3funds and the selected37step native cumulative physical-work adjoint. All150fields replay exactly; scaled transpose discrepancy6.78e-17. The [full matched-time screen](../../benchmarks/results/optimization-continuation/background-matched-time-decision-v1.json) passes uniform halving of both phases at the original1%effect limit: shift0.1612%, with74native physical pairs/90digit roots verified. This is a paired screen, not a continuum bound. The [nonuniform spatial energy study](../../benchmarks/results/optimization-continuation/background-spatial-energy-decision-v1.json) passes one-step nonuniform global stress/energy accounting and original-scale native column-energy products, including an energy-preserving transfer,90observer-group/48allocation checks and full-carry transpose. Taylororders1.9996–1.9998. The [pressure-stage source repair](../../benchmarks/results/optimization-continuation/background-stage-source-decision-v1.json) then finds and repairs a V10mixed-stage/halo shear-credit error:847Jto0.001Jat unchanged0.634Jbound. V11uses stored friction work; same input and only TKE/dissipation change. Original bank/moment/global ledger gates pass. The [resolved-tracer stage and circulation response](../../benchmarks/results/optimization-continuation/background-tracer-transport-decision-v1.json) now verifies a separate V12advective-predictor repair and one-step circulation response. V11actual root8.23e-7/energy-817897Jfail; same-input V12root1.84e-16/energy6.02Jpass original1e-10/6954Jbounds. Five physical pairs,30observer-group/16allocation checks and complete reverse pass; Taylororders1.9997–2.0010and useful predictionerror0.0531%pass original1.8/10%gates. Mixing-stage energy-import observations are corrected without repeating saved forward/ordinary steps. The [successive transport and boundary-bank repair](../../benchmarks/results/optimization-continuation/background-transport-continuation-decision-v1.json) verifies two successive physical stages with native free-surface history. At the first limiting background debit, four nonphysical periodic bank copies become negative, while physical cells retain all budgets. V13 refreshes those copies at identical input. Every physical cell and the other 149 fields remain bitwise unchanged, and all original gates pass. The energy residual is 15.54 J against a 6950.04 J bound. The [coherent circulation response and paired time screen](../../benchmarks/results/optimization-continuation/background-three-step-circulation-decision-v1.json) verifies that complete three-step V13 response: all 15 ordinary physical pairs, 90 observation-group differences, step/cumulative allocations, and complete reverse pass. Cumulative mixing-work Taylor orders are 1.9997–2.0001 and useful prediction error is 0.0516%. Uniform timestep halving passes 12 additional physical pairs and the original 1% numerical limit with a 0.6446% response shift. This remains a short-interval paired screen. Other controls, longer time, source interpretation, and broader adoption remain separately scoped. The [joint transport through limiting energy and the paired time screen](../../benchmarks/results/optimization-continuation/background-joint-transport-horizon-decision-v1.json) extends the verified native conservative turbulence-transport interval through 2.63671875 s and its first limiting finite-background debit. Independent donor-face operators, funded CN/source calculations, joint exponential/ODE moments and scalar feasible-limit roots retain all original physical checks. On the third interval, background mixing falls to 31.55–31.73% of the requested rate while every energy store remains nonnegative. Fifteen actual physical pairs verify the three-interval circulation sensitivity, including three reused baseline pairs. All 208 observations, 90 grouped differences, 48 step allocations, 16 cumulative allocations and the complete reverse contraction pass; the final 150-field checkpoint replays exactly. The original +0.001 circulation change produces 80225.57 J against 80183.10 J predicted, a 0.053% error against 10%. Taylor orders 2.0000–2.0006 exceed 1.8. Twelve half-step pairs also pass all physical checks. At the same horizon, the finer effect is 80756.57 J, a 531.01 J shift or 0.6622% of the frozen prediction, below the original 1% limit. This is a paired screen, not a continuum bound. Exact joint energy moments remain a distinct research time formulation from native explicit advection. The three cycles cost 126.79 guarded seconds at 2869.75 MiB peak, with 30 new native requests and four derivative calls. The [fixed-domain spatial decision](../../benchmarks/results/optimization-continuation/background-joint-transport-spatial-decision-v1.json) now parks spatial interpretation of this two-cell fixture. A nonnegative smooth energy field reproduces the actual 1:5 coarse averages, total initial TKE and exactly empty vertical energy level; a fixed smooth circulation reproduces the original face velocities. Independent roots first reproduce both saved coarse states, operators and work. Under two-to-four-cell refinement, the original useful response falls from 8696.93 J to 3984.27 J, a 54.22% shift of the frozen original prediction against the declared 1% spatial budget. Separate quadrature, direct face fluxes and ODE roots confirm the result while all original physical gates pass. Omitting only turbulent-energy advection leaves 99.9845% of the spatial discrepancy, so that added generator is not its main cause. The two-cell grid represents twice the circulation-mode kinetic energy of the finer grids; the control is not renormalized. Four and eight cells agree on that energy, yet their useful responses differ by 7.82% of the frozen four-cell effect, also above a separately declared 1% reference screen. The eight-cell response is 3672.61 J. All eight new local roots retain the original physical criteria and independent moment checks. The three cycles cost 2.07 guarded seconds at 87.88 MiB peak, with no native model steps or automatic differentiation. Discrete derivative and paired-time successes remain valid in their recorded scopes. This one smooth continuation neither identifies a unique continuum problem nor establishes spatial convergence. The [continuum cap and capped-moment reference](../../benchmarks/results/optimization-continuation/background-capped-transport-decision-v1.json) now rules out further refinement of that fixed continuation under the uncapped law. Its exact initial free-length/cap maximum is 1.0061155, exceeding the original strict limit of 1 at the lowest interface. Independent quadrature and conditional CN reconstruct the saved two- and eight-cell initial-or-mean cap measures. The field, control and criterion are retained. Exact isolated capped energy/work/heat moments agree with independent integration through cap release; the old viscosity-from-mean-energy formula is invalid in that regime. A separate coupled reference integrates energy, viscosity and heat moments with the actual capped/floored constitutive law and saved dissipation flag. It reproduces the earlier eight-cell uncapped root and work, then converges at both original circulation inputs on 32 cells, where the cap is active. All trajectories remain nonnegative, including the initially empty energy cells. The original root, bank, source, mixing-work, inventory and global recovery criteria pass; independent DOP853 and RK45 moment differences are below 5.4e-15. This is a new capped-regime research time formulation, not a passing replacement for the original inactive-cap gate or native TKE time stepping. The first-interval finite effect is 3596.06 J, with no derivative prediction claimed. The three decisions cost 2.89 guarded seconds at 88.52 MiB peak, with two local roots and no native steps or automatic differentiation. The [capped spatial and reference-sensitivity decision](../../benchmarks/results/optimization-continuation/background-capped-spatial-sensitivity-decision-v1.json) now passes the separately declared 32-to-64-cell capped-reference screen. The original useful circulation effect changes from 3596.06 J to 3587.96 J, a 0.2252% shift of the frozen coarse effect against 1%. Independent point-work discrepancies stay below 0.00012 J against a 0.01 J budget, with the original physical criteria retained. This remains a paired screen. An implicit reference sensitivity through the capped moments and coupled mean coefficients then passes the original signed radii, coefficient/work finite-difference tolerances, Taylor threshold and useful-prediction criterion. The +0.001 effect is 3587.96 J against 3585.76 J predicted, a 0.0615% error against 10%; Taylor orders 1.9992–2.0008 exceed 1.8. Advected-tracer changes enter both the CN predictor and its incoming stratification. The failed incomplete reference control chain is retained; the correction reuses the unaffected coefficient Jacobian and saved ordinary states. Scalar root-adjoint agreement is reference evidence, not a native full-state adjoint claim. The three decisions cost 10.34 guarded seconds at 411.02 MiB peak, including failure and repair, with five new local roots and no native model steps or automatic differentiation. The [symmetric spatial and first-limit result](../../benchmarks/results/optimization-continuation/native-symmetric-spatial-first-limit-decision-v1.json), earlier zero-V/meridional linear-EOS records, [zero-forcing quadratic result](../../benchmarks/results/optimization-continuation/quadratic-native-decision-v1.json), [nonlinear refinement](../../benchmarks/results/optimization-continuation/quadratic-refinement-decision-v1.json) and [signed boundary correction](../../benchmarks/results/optimization-continuation/quadratic-surface-decision-v1.json) retain their scopes and original failures. The [heated nonlinear decision](../../benchmarks/results/optimization-continuation/quadratic-heated-decision-v1.json) now verifies the corrected positive-heated quadratic-EOS2 composition through one H. All 163 physical-field differences, independent centered-boundary/conversion/source/CN/funding derivatives and four new physical audits pass at the original signed scales. Predicted/actual useful changes are 2,037.37411/2,038.41777 J, a 0.05123% error below 10%; both Taylor orders exceed 2.0002 against 1.8. A fresh heated-case reverse has 164 finite input cotangents, exact 176-field replay and a 4.71e-11 J contraction discrepancy. Its own finer native response is 2,032.18707 J, a -6.23070 J shift with a separate 0.04 J point allowance, below the frozen 20.37374 J budget. It agrees with the independent reference within 0.00015 J. Uniform time halving at the identical duration gives 2,038.65965 J, a +0.24189 J shift with a separate 0.06 J allowance. Original startup/subsequent momentum phases, complete histories, strict stores, signed-boundary finite enthalpy recovery, pressure, continuity and free surface pass all six finer physical audits. These are paired screens, not continuum bounds. The five decisions cost 220.79 guarded seconds; combined active effort across the continuation gap is not reliably measured. This completes the promised bounded heated investigation. Stop further short-fixture controls and doublings. The [wind-stage energy decision](../../benchmarks/results/optimization-continuation/quadratic-wind-stage-decision-v1.json) now passes that isolated mechanical boundary test. A designed stress of ±123.779 Pa is an amplified component discriminator, not representative ocean forcing. Native resolved wind work agrees with its independent quadratic calculation. Total mechanical residuals stay within 2.28 J against original component bounds above 6269 J. Stored friction credit passes; post-wind recomputation would misassign about 1.583 billion J. Nine component kernels cost 5.18 guarded seconds, with no new root or complete interval. The [coupled wind decision](../../benchmarks/results/optimization-continuation/quadratic-wind-coupled-decision-v1.json) now verifies two original intervals with constant positive designed stress. The first retains accepted friction/source/thermodynamics; wind changes resolved velocity and the second friction transfer. Extra source of 3.17325 billion J funds 3.75532 million J extra mixing and 13.1447 million J dissipation; 3.15635 billion J remains physical TKE. All 128 background columns limit in the second interval with strict nonnegative stores. Independent full physical audits and separate wind/other-momentum/pressure work pass. Three missing intervals cost 38.22 guarded seconds with no AD. This completes the short wind/source composition, without a wind sensitivity or numerical-accuracy claim for that effect. Stop synthetic-fixture extensions. The [saved global demand decision](../../benchmarks/results/optimization-continuation/global-saved-tke-demand-decision-v1.json) identifies a relevant global demand: 99.9385% of retained endpoint negative-energy deficit lies in incoming-stable/nonpositive-TKE cells, where vertical mixing supplies 99.9892% of positive debits. Exact archived source branches, phase, W volumes and original TKE/EKE budgets pass independent reconstruction. Captured credits include surface correction and nonlinear conversion; neither is adopted as a replacement physical supply. The diagnostic costs 0.41 guarded seconds with no ocean steps. It does not establish accumulated cause or a valid initialization. The [actual-column EOS5 energy decision](../../benchmarks/results/optimization-continuation/eos5-column-increment-decision-v1.json) verifies that prescribed floors set both coefficients on all 13,364 qualifying wet nodes. In one actual 14-level EOS5 column, ordinary enthalpy subtraction, rounded endpoints and a quadratic-style centered conversion miss the original 464.88 J bound by 16.87 million, 11,450 and 6,242 J respectively. A separate preserved-increment/high-low-carry and path-integrated conversion mechanism reduces finite-energy error to 0.0056 J; independent buoyancy-work error is 0.000043 J against 0.01 J. All original recovery, inventory and point-work criteria pass for that isolated demand calculation. Three decisions cost 6.00 guarded seconds including a retained missing-dependency failure. No funded rollout, portable native implementation or derivative claim follows. The [actual-column funding decision](../../benchmarks/results/optimization-continuation/eos5-column-funding-decision-v1.json) now verifies that operator-level funding with exact resolved-KE withdrawal and finite EKE debit. The selected common heat-profile fraction is 0.11834% at the 86400 s consumer clock and 5.68023% at 1800 s, with the same 1800 s source. Their factor of 48 follows the fixed-operator coefficient-times-clock identity. Strict stores and all original energy/precision gates pass. Finite source credit is only 0.46757% of full-profile work; granting all captured positive legacy credits, including unadopted correction/conversion, raises the accounting bound to only 4.82349%. Internal redistribution alone cannot supply that full demand under fixed powers. These two decisions cost 4.76 guarded seconds, with no native integration or AD. The [prognostic-column decision](../../benchmarks/results/optimization-continuation/eos5-column-prognostic-decision-v1.json) now verifies one prognostic actual-column EOS5 root with concurrent energy transport/dissipation and explicit clocks. Root residual is 1.23e-15; finite-energy error 0.000019 J and independent point-work error 0.000001 J meet original bounds. Viscosity remains at its floor; a checked frozen-system comparison bounds raw viscosity below 1.8% of activation, so that result does not establish changing friction production. An unchanged positive-energy 170E/54S profile supplies active viscosity, but its bounded solve exhausts 64 conditionals before the original 1e-13 root-iteration criterion. All completed stages remain nonnegative; no active-feedback physical pass follows. Three decisions cost 12.63 guarded seconds. The [active-friction reference decision](../../benchmarks/results/optimization-continuation/eos5-active-feedback-decision-v1.json) now resolves that obstacle. Independent integration exposed mean-viscosity mapping error at floor crossings. Event-resolved propagation of the same law, with certified branches and independent 80-digit checks, reduces relative mapping error to 4.01e-17. The active-profile root converges within 64 completed maps at residual 1.94e-16. Reusing its saved state completes all original physical, moment, bank, finite-energy and point-work checks. Viscosity-excess friction credit is 124.23 million J; global energy residual is -0.000383 J against 464.88 J and work-reference error is 0.000059 J against 0.01 J. Observer and recovery failures are retained; no energy, forcing, criterion or evaluation-cap change was made. Six decisions in this activation cost 36.65 guarded seconds. This is one coupled actual-column reference, not native/global or time-accuracy support. The [native-history decision](../../benchmarks/results/optimization-continuation/eos5-prandtl-history-decision-v1.json) identifies one intermediate native Prandtl branch after carrying generated friction history. The exact added branches match 161 archived-native coefficient cases, with maximum heat-coefficient discrepancy below 2e-19. History-aware events agree with independent 80-digit propagation to 4.08e-17 relative mapping error and retain the zero-history result. The source-limited heat coefficient changes 5.51% at one endpoint depth; this is a constitutive diagnostic, not a new trajectory or temporal error. Three decisions cost 2.49 guarded seconds with no new root, ODE or AD. The [actual-column temporal decision](../../benchmarks/results/optimization-continuation/eos5-column-temporal-decision-v1.json) passes that paired screen with the native histories carried forward. Two 900 s/43200 s halves differ in mixing by 1.95583 billion J, or 0.07319% of initial physical TKE, below the frozen 26.72195 billion J limit. Heat, friction, conversion, finite enthalpy and final TKE also pass. All original physical, bank, root, moment, finite-energy and point-work checks pass independently at both halves. Adapter/cache-selection failures are retained; the converged first root was reused with immutable state/residual checks. The temporal experiment costs 15.74 guarded seconds including failures, within its original 120 s cap. This is a reference paired screen, not a convergence-order, continuum or native capability claim. The [native conditional decision](../../benchmarks/results/optimization-continuation/eos5-native-conditional-decision-v1.json) reproduces the accepted actual-column mixing means with a fully native conditional calculation and original root, independent moment, event, energy-source, conservation and work-precision criteria. A direction through all mean coefficients includes native diffusion, EOS5 stratification, shear, transport and background funding. Its forward and reverse variations pass original finite-difference and Taylor requirements and independent 80-digit variational equations. The reverse mixing-work discrepancy is 0.000195 J against 0.01 J. The [native preparation decision](../../benchmarks/results/optimization-continuation/eos5-native-preparation-decision-v1.json) retains the direct-density-subtraction failure and successful density-path repair. The [finite physical-response decision](../../benchmarks/results/optimization-continuation/eos5-native-finite-response-decision-v1.json) now verifies that local implicit response against four self-consistent physical roots at the original signed trial sizes. Independent physical and precision checks pass, the predicted mixing change has 0.0500% error, and a matched-duration half-step comparison with updated energy stores and generated source history passes its separately frozen response and inherited allocation criteria. This reaches the declared short-column milestone. It provides neither a continuum error bound nor a longer-term or representative global response. The [published response example](../../benchmarks/results/optimization-continuation/eos5-response-package-decision-v1.json) saves that experimental mean solve and explicit incoming-energy response in draft PR910 at fff4a917. Independent-reference and rejection checks pass on both supported JAX runtimes with fallback/compiled column solvers. The [native energy-response decision](../../benchmarks/results/optimization-continuation/eos5-native-energy-response-decision-v1.json) now verifies finite dynamic-enthalpy and nonlinear-conversion observations through that physical mean adjustment. Native forward and complete implicit adjoint responses agree with independent actual-pressure variations; original signed physical prediction and separately specified matched-time energy-response screens pass. All 16 remote checks passed for the energy calculation at c63b288c in draft PR910. The [native zero-start decision](../../benchmarks/results/optimization-continuation/eos5-zero-start-decision-v1.json) now verifies a separate actual fresh column from exactly zero incoming turbulent energy and source history, using unchanged finite sources. An independent bound accounts for the minimum mixing length within the original moment, work and energy-bank criteria; native physical reconstruction and the original mean residual pass. The [fresh-history time and normalization decision](../../benchmarks/results/optimization-continuation/eos5-fresh-history-decision-v1.json) now advances generated history through both physical half-steps, but the declared time screen fails with a 1.79% mixing change against 1%. A diagnostic history-only counterfactual attributes more than 99.99% of that discrepancy to the history update. Independent shear reconstruction identifies normalization by raw viscosity below its physical floor. The separately defined [native physical-floor-history candidate](../../benchmarks/results/optimization-continuation/eos5-physical-floor-history-decision-v1.json) now passes a direct native conditional with actual generated history, independent propagation and interval barriers, original root/source/bank/energy/work checks, and the same paired time-allocation screens. Exact CN/carry lineage preserves pressure references; changed intermediate diagnostics are independently propagated and included in the energy checks. This completes the scoped physical startup/history milestone for the candidate. The [fresh-column circulation prediction](../../benchmarks/results/optimization-continuation/eos5-fresh-circulation-prediction-decision-v1.json) now passes the complete carried forward/reverse calculation, all original signed physical trials, and the 1% matched-time physical mixing-response screen. Finite predictions err by about 0.1% at the larger perturbation and have resolved second-order Taylor remainders. A near-root trial exposed a combined startup/energy acceptance failure; requiring the original energy bound before acceptance repairs it within the existing iteration cap. The scoped prediction milestone is complete for this candidate. The [guarded empty-column solve](../../benchmarks/results/optimization-continuation/eos5-startup-physical-solve-decision-v1.json) is saved at 856a3f6a in draft PR910 and reproduces independently audited signed physical trials on the supported JAX versions. It rejects the saved energy-invalid near-root before acceptance; startup moments are unchanged. Full remote CI is pending. The [active-column candidate response](../../benchmarks/results/optimization-continuation/eos5-active-candidate-decision-v1.json) now verifies the changed law on the previously tested active column. A new physical root, independent full-law trajectories and coupled variational calculations, complete native adjoint, original signed finite predictions, and unchanged frozen matched-time screens pass. The larger prediction errs by about 0.05%. The [explicit friction-history experiment](../../benchmarks/results/optimization-continuation/eos5-floored-history-public-decision-v1.json) is saved at e4bc54fb in draft PR910. Independent actual-column moments, energy variations and an analytic below-floor intermediate-Prandtl branch pass on the supported JAX variants; existing native base/negative outputs remain bitwise unchanged. Full CI passed at e4bc54fb after a forcing-download retry. The [friction-history interpretation](../../benchmarks/results/optimization-continuation/eos5-historical-shear-decision-v1.json) now verifies the preceding shear and its friction source. The current-viscosity estimate is a lagged surrogate, but Prandtl number ten applies throughout the tested interval and makes thermal mixing identical to using the recorded shear. This case therefore cannot distinguish the physical interpretations. The [unclipped physical-column admission](../../benchmarks/results/optimization-continuation/eos5-unclamped-admission-decision-v1.json) identifies an unchanged 98°E/66°S four-level profile and aligns its water state with stored friction. Its first physical step passes the original independent checks and creates causal column history. At the next start, using current viscosity or the reconstructed preceding shear gives different Prandtl numbers, so a physical comparison is now informative. The [physical friction-history comparison](../../benchmarks/results/optimization-continuation/eos5-unclamped-history-comparison-decision-v1.json) now verifies both energy-balanced solutions from that same incoming state: retaining preceding shear reduces mixing work by 13.13%. A research event repair handles the independently confirmed upward crossing of the background-diffusivity threshold. The [matched-time friction-history decision](../../benchmarks/results/optimization-continuation/eos5-unclamped-time-and-prediction-decision-v1.json) finds a 7.26% matched-time miss when the stored power is divided by current viscosity. A controlled replay identifies the midpoint power refresh as the main cause. Carrying preceding shear passes with normally updated history, a 0.11% baseline shift and a 0.30% shift in the signed response to incoming turbulent energy. Full-step finite predictions pass. The conclusion applies to the tested column and clocks. The [differentiation through upward crossings](../../benchmarks/results/optimization-continuation/eos5-upward-crossings-public-decision-v1.json) verifies independent forward and reverse derivatives and saves the crossing repair in draft PR910 at 0c919055. The preceding-shear formulation still needs an embedded step. All16current-head PR910 checks passed after one forcing-download retry; the original failure is retained. The original native time failure remains negative. A conservative source-rounding bound repair is saved at a5fa19e5 in draft PR910, with all physical outputs preserved; new-head CI is pending. Full Veros-step and broader-control derivatives remain unverified. Representative source/initialization and global preparation remain open. The [numerical continuity repair](../../benchmarks/results/optimization-continuation/continuity-prefix-ci-repair-decision-v1.json) remains in open PR #887 at cc35f539. Its [terminal CI record](../../benchmarks/results/optimization-continuation/continuity-production-ci-v7.json) confirms all 16 checks succeeded, including both JAX runtimes; nothing was merged. Research physics is not deployed. All protected sources, original cases and failures remain preserved. No broader-control, inference, boundary-continuity or adoption claim follows. Ordinary-native Taylor, broader finite-point/range, source interpretation and nonlinear/global acceptance remain open.

Native reverse correctness requires explicit composition validation. Reuse the
[counterexamples and interface comparisons](optimization-completion-gates.md#native-trajectory-reverse)
to isolate and scope it before dependent optimization. The newer execution audit
passes the measured full-state one-step rays with backend optimization disabled.
The [composition reconstruction](../../benchmarks/results/optimization-continuation/geometry-backend-composition-verification.json)
also verifies all three ten-step checkpoint transposes and the zero-control
thirty-day inverse objective, with saved boundary primals and tangents bitwise
unchanged. A [native regression and public API acceptance](../../benchmarks/results/optimization-continuation/device-checkpoint-api-acceptance.json)
now verify an optional reverse-only compilation workaround and device state
checkpoints. The original salinity-history negative control fails an unchanged
independent dense-column oracle. All 93 targeted tests pass, and the public
thirty-day device-checkpoint composition matches the validated host gradients
bitwise. The responsible compiler mechanism, broader caller validation, full
geometry program and useful finite updates remain open.
Independent ordinary suffix differences now also discriminate the previous
T/S tendency-history gradients. This extends the tested failure scope beyond
the original geometry-control ray while leaving historical results scoped to
their own evidence. Metadata collection queries JAX devices only for the JAX
backend, avoiding incidental client initialization during NumPy investigations.
Native observations preserving the full failed gradient locate different effective
Redi matrices, despite accurate tridiagonal solutions. Their coefficient differences
have a regular flattened-lane pattern. Reduced matrix construction passes; neither
tested identity barrier repairs the full reverse. This evidence narrows the
compiled replay diagnosis without identifying a unique compiler transformation.

The [focused device-storage contribution](../../benchmarks/results/optimization-continuation/checkpoint-device-storage-publication-v1.json) is saved as commit [`17fe0884`](https://github.com/team-ocean/veros/commit/17fe0884a5fee0f982ef76969d993009a1ea2933) in existing draft [PR881](https://github.com/team-ocean/veros/pull/881). It adds optional chosen-device RAM checkpoints, exact independent copies, placement statistics, and three storage/gradient/budget regressions. The original campaign checkout and default host path are preserved. Local bounded runs provide passing coverage for all 27 checkpoint cases, while the two module-wide timeouts are retained. A separate test-dependency compatibility fix, commit `0ad4905a`, caps pytest below 9.2 for pytest-forked. All 16 remote checks now pass at head `0ad4905a`, including both JAX and NumPy test versions. The PR remains draft. The earlier failing head and local checks are retained. This is an engineering contribution, with no change to scientific case or physics acceptance.

## 2. Affordable long integrations and derivatives

Compiled timesteps, host RAM/disk and optional device state checkpoint adjoints, recorded forcing replay,
accumulated objectives, streamed/grouped tangents, and explicit control
Jacobians supply existing execution paths. Their
[compatibility evidence](compiled-compatibility-validation.md) covers declared
CPU, GPU, and MPI scopes. Each new scientific composition requires its own
exact-response and requested-horizon checks.

Device checkpoint storage saves 1032 MiB of peak host RAM in the controlled
sixteen-payload comparison. The complete native thirty-day public workflow uses
3703 MiB peak host RAM and 4.49 GiB active GPU buffers. Compilation and allocator
reservations remain additional to checkpoint payload budgets. The separate
prescribed-mixing annual pilot verifies its three 120-day device-checkpoint
windows and full Jacobian/pullback composition, while failing ordinary-response
admission before inference. No matched whole-workflow performance gain is claimed.

Memory accounting includes live fields, executables, compilation, observation
boundaries, and storage. Preserve runtime parameter and initial-carry pullbacks,
forcing history, and all necessary multistep state. Choose tangent or reverse
products according to verified support and control/objective dimensions.

Measure whole workflows and distinguish stage, compilation, reference, replay,
and validation costs. Per-step JIT remains the baseline. Additional compilation
machinery needs a substantial repeatable end-to-end gain well beyond a few
percent or a demonstrated material workflow benefit, accounting for memory and
maintenance. Faster execution does not establish well-conditioned derivatives.

## 3. Inference, constrained optimization, and uncertainty

Convergence-controlled least squares and constrained tools require scaled
residuals, admissible control transforms, JVP/VJP products, and suitable
preconditioning. Record solver stopping, feasibility, stationarity,
complementarity, and multiple starts where relevant. A feasible candidate or
first-order check alone establishes no minimum.

Separate numerical rank from observation- and prior-scaled information. Report
weak combinations, parameter tradeoffs, and uncertainty in withheld predictions.
Use stated error correlations and measurement costs where required. Noiseless
twin recovery establishes numerical capability. Noisy observations and controlled
model discrepancy need separate experiments.

Nonlinear forward checks must exercise the declared uncertainty and update
scales. Broader posterior exploration follows evidence that the local
approximation is inadequate and an assessment of its sampling cost. Retain the
bounds and target misses indexed in the support summary instead of repeating
unchanged optimization. The
[noisy annual admission investigation](../../benchmarks/results/optimization-continuation/noisy-annual-scale-verification.json)
retains a failed Taylor gate before fitting, despite selected annual
tangent/adjoint agreement and successful finite changes at unchanged prior
amplitudes. It supplies no noisy fit or withheld forecast. Resolving the ordinary
response floor or independently specifying a numerical error model is required
before that scientific application proceeds.
The [later range and arithmetic investigations](../../benchmarks/results/optimization-continuation/annual-cpu-curvature-verification.json)
retain the ordinary-response floor, including an AD-free CPU symmetric-curvature
failure. Frozen-step curvature is resolved, and sampled EOS arithmetic improves,
but neither result clears the complete annual numerical gate.
A [revised-scale ice-crossing reconstruction](../../benchmarks/results/optimization-continuation/annual-ice-crossing-decision-v1.json)
now replays 21 baseline days exactly and independently identifies opposite sides
of the freezing threshold at day 172. Both raw fluxes cool; the mask creates an
isolated 0.05095 K/day source difference across a 2.671e-7 K state separation.
This explains the separate -6e-6 branch rejection, not the original smaller-scale
Taylor floor or neutral-branch identity. A separate frozen sensible-heat cap
reduces the local impulse to 5.400e-9 K and passes independent source-budget
checks, but changes several cells and global boundary heat exchange.
The [coupled heat-cap/source-limit decision](../../benchmarks/results/optimization-continuation/annual-ice-heat-cap-coupled-decision-v1.json)
now independently verifies both one-day steps: local separation becomes
2.534e-7 K from 2.671e-7 K, with heat/salt budgets, source, observations and all
40 saved linear systems passing. A separate cold/zero-heat counterexample still
has a finite salt-restoring jump, so general joint continuity is unsupported.
Its occurrence on the selected annual path is unproved. A separate
[prescribed-salt local pilot](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-products-decision-v1.json) makes restoring independent of cooling,
removing the joint salt jump while changing 29–30 source cells. All 60 one/two-day
derivative groups and six profile Taylor checks pass independent extended ordinary
references at the original radii and tolerances. Both one/two-step full-carry
checkpoint reverse checks now pass in their recorded scope. The
[reverse/crossing decision](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-crossing-pair-decision-v1.json) verifies exact two-step replay and a control
transpose agreeing within 2.14e-15. All 26 reference physical checks and 520
selected linear systems pass. Native binary64 differences pass 56/60 groups;
their failures remain. The actual saved crossing pair also passes two changed-
source days: local separation magnitude falls from 2.671e-7 K to 8.076e-9 K,
with independent physical checks and 80 selected linear systems passing.
The [conditional finite-pair prediction](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-finite-pair-decision-v1.json) now passes all ten existing
observation-group budgets, with maximum error at 2.01% of its allowance.
Local temperature errors of 5.397e-9 K/3.164e-11 K are accounted for by independent
staged budgets. This is a conditional incoming-state direction, not an annual
wind gradient. The changed-source annual baseline spans 360 days from the original preparation.
Native columns are finite, and all daily values agree with an independent
extended ordinary reference within original tolerances, with maximum difference
2.068e-10. Nine independently reconstructed observer differentials verify.

The [annual wind comparison](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-wind3-year-decision-v1.json) passes all twelve
whitened profile groups and three separate scalar groups at the original
+/-3e-6 radius, using the complete original annual covariance. Worst group uses
2.23% of its unchanged budget. Both extended ordinary paths verify through
360 days, with daily source/local budgets and all 14400 selected systems checked.
Global inventories retain their saved-transition/runtime scope. Captured source/
convection predicates match on owned support; full neutral-branch identity is
unverified. The fixed first-order remainder is 1.987e-10, which independently
verified algebra places in a gap where the unchanged Taylor rule cannot pass
for any second-radius remainder. The second-radius admission run is parked.
Even response dominates the odd derivative mismatch; the day-360 Southern
temperature block contains 98.14% of its squared whitened norm. A
[localized investigation](../../benchmarks/results/optimization-continuation/annual-prescribed-salt-wind3-even-response-decision-v1.json) verifies shared affine heat response
throughout the year. Exact 51-step replay and independent budgets locate a
day-255 isopycnal burst. Holding only K33 fixed reduces the even Southern
temperature increment by 99.79% in profile norm, with identical explicit
fluxes and independently verified full-column equations. Captured neutral choices
match during the inspected four days. This explains one event and does not
justify altering the physical operator. Further admission work on this fixed
response remains parked under the Taylor obstruction. Remaining controls,
reverse and useful changes remain unverified. No fitting, original annual gate,
model/physics or inference adoption follows.

## 4. Adjusted-state solves and their implicit derivatives

`equilibrium_response` and `periodic_response` provide adjusted observations
with state, stability, sensitivity, and independent-start evidence. Include
multistep histories, conservation constraints, gauges, and the stated forcing
phase. Exclude clocks and prescribed controls from stability coordinates.

For an equilibrium x = P(x, theta), solve the scaled prognostic residual and
(I - P_x) dx = P_theta dtheta with verified matrix-free products. The adjoint
uses the transpose. Annual adjustment uses the complete annual map and includes
the sensitivity of the phase-consistent starting state in monthly observations.

Check state, observation, and sensitivity accuracy separately, with tighter
solves, changed starts, and branch metadata. Estimate stability on the admissible
space. Small residuals alone cannot certify an ill-conditioned response.
Basin support is delivered. Global attracting roots or cycles remain research
questions. A climatological mean cannot replace a periodic orbit, and an
unsuccessful bounded solve does not prove that a root is absent.

## 5. Conservative trainable closures and independent references

`with_tracer_closure` installs a pure law with dynamic weights inside the actual
conservative tracer-flux calculation and checkpoint replay. State which process
it replaces or augments. The existing family uses positive diffusivity with
tracer-budget and energy checks. Any broader family needs a physical modeling
decision and its own validation.

`reference_tracer_tendencies` requires independent refined runs, physically
aligned domains, compatible forcing and integration measures, conservative
projection, boundary contributions, and a defined unresolved correction and
normalization. Preserve training and withheld states and reference provenance.

All five corrected reference programs complete with scientific failures retained.
Use representability and target-response diagnosis before new fitting or refined
adjusted reference generation. Verify short embedded behavior, then evaluate
withheld circulation separately from tendencies. Transfer without refitting
requires unchanged fitted weights. Signed column fluxes matching data alone
establish neither physical admissibility nor rollout skill.

## 6. Geometry, remapping, and compatible physics

`with_vertical_grid`, `with_wet_geometry`, and `grid_reference_error` require
geometry-dependent metrics, cell/face fractions, density-related fields,
pressure operators, and solver coefficients inside differentiation. Conservatively
remap prognostic fields and histories under a declared inventory and momentum
convention. Fixed concentrations alone do not preserve inventory when volume
changes. Preserve their existing semantics unless an alternative is requested.

Separate numerical grid accuracy from changes to the physical basin. Grid
comparisons need common physical coordinates and measures against an independent
refined solution. A passage experiment needs a realizable wet opening and an
exchange diagnostic that answers its question. Reassess connectivity, null
spaces, boundaries, and gauges. Evaluate any continuous relaxation in its
stated discrete realization.

The [separate study specifications](geometry-study-specifications.md) include
a realizable two-reservoir opening and independently reconstructed ordinary
four-hour depth responses. They retain a failed stratified-rest check and its
mixing diagnosis, and verify two compatible exact-rest controls. A separate
[matched physical initialization](../../benchmarks/results/optimization-continuation/passage-response-verification.json)
verifies native four-hour passage derivatives, ±20 m predictions, inventories
and identical physical opening volumes across partial and whole-cell grids.
Timestep halving passes, but both spatial-refinement gates fail. A later
[shared-face pressure candidate](../../benchmarks/results/optimization-continuation/passage-pressure-verification.json)
corrects a diagnosed stratified partial-cell rest defect and passes native,
ordinary-difference and useful-depth-change gates. Its fine-pair error remains
43.30%. This separate energy-disabled linear-EOS quadrature does not replace
the established energetic path or establish resolved passage transport.
Passage optimization remains gated by spatial resolution. Moving-domain
excavation remains unverified. A separate [component-pooling option](../../benchmarks/results/optimization-continuation/wet-component-policy-decision-v1.json)
now preserves target-basin tracer/momentum histories and untouched disconnected
fields in a local wet-expansion test. Select `redistribution="components"` on
`with_wet_geometry`; the existing `"domain"` default and fixed-concentration
bathymetry retain their semantics. Analytic geometry products, ordinary
differences, W-energy/work inventories, rest and two-step checkpoint/locality
checks pass. The [native closed-water decision](../../benchmarks/results/optimization-continuation/wet-closed-water-decision-v1.json) adds an opt-in `"water"`
inventory request with component pooling and free-surface pressure. It preserves
reference-depth plus linear surface storage in all pressure histories, retaining
native reference-volume tracer/momentum fields and prior defaults. Independent
saved equations and six focused/trajectory checks pass. The [saved energy decision](../../benchmarks/results/optimization-continuation/wet-event-energy-decision-v1.json) shows that water closure does not close native
KE/enthalpy/surface energy or the distinct reference-density gravitational
contribution. Physical common-ocean event adoption is parked pending a declared
and independently validated storage/work/dissipation model; variable-volume
tracer physics and total excavation energy are not established. This evidence does not extend original
passage refinement or global matrix support.

The [saved prescribed-density projection](../../benchmarks/results/optimization-continuation/passage-prescribed-shear-decision-v1.json) excludes net storage alone as the cause of
the fixed-density passage failure. Removing depth-mean flow leaves a 33.75%
transport discrepancy and vertical shear accounts for 97.81% of weighted squared
velocity disagreement. The [momentum-advection intervention](../../benchmarks/results/optimization-continuation/passage-noadv-decision-v2.json) then reduces E/W/paired
errors to 4.37%/7.20%/7.20% by zeroing only momentum-advection contributions.
Both full baseline trajectories replay bit for bit on the updated host kernel;
independent source/array checks verify the intervention. This establishes
advection necessity within the prescribed-density diagnostic, not a bug or
advection-free ocean physics. Original gates and physical/energetic scope remain
unpromoted. The [full-window advection partition](../../benchmarks/results/optimization-continuation/passage-directional-advection-decision-v1.json) closes every saved shear increment.
Zonal and vertical advection dominate the accumulated discrepancy. Same-field
processing supplies 97.14% of the advection projection; matching normal momentum-
volume footprints accounts for 80.21% of that same-field contribution. The
remaining zonal/vertical terms now satisfy independently derived nonlinear
product identities at all 192 inputs. The [flux-identity and spatial-order decision](../../benchmarks/results/optimization-continuation/passage-flux-identity-order-decision-v1.json) also rejects a
leading-quadratic finer-grid forecast on the saved field. No algebraic defect
is found on inspected support; the original spatial gates remain failed.
A [separate along-passage refinement](../../benchmarks/results/optimization-continuation/passage-anisotropic-coupled-cpu-v1-decision.json)
matches the four-hour square-grid endpoints at all three sections.
A [uniform whole-cell reference](../../benchmarks/results/optimization-continuation/passage-uniform-depth-changes-cpu-v1-decision.json)
verifies the sampled deepening response from 175 to 195 m and misses
the shoaling response to 155 m. Native aperture derivatives miss the
full gates at 155 and 195 m. At 195 m a
[prescribed-convection attribution experiment](../../benchmarks/results/optimization-continuation/passage-195-convection-control-v1-decision.json)
closes the 0.1 m discrepancy while preserving the original native
baseline. Native passage fitting remains deferred.

The separate fixed-domain grid study now has a verified physical observation map,
an actual one-day independent-reference objective with native checkpoint products,
and a frozen thirty-day refined trajectory. Bathymetry and salinity-restoring
conductance stay fixed as coordinates vary. The thirty-day coarse native
transpose, full endpoint replay and finite-gradient gates pass, but objective
and all regional-profile differences fail at all three declared finite scales.
The [independent reconstruction](../../benchmarks/results/optimization-continuation/fixed-grid-thirty-day-verification.json)
retains those failures. An ice-mask probe excludes mask switching for the
smallest failed pair. Convective-diffusivity masks differ on that pair, but a
[source-audited prescribed-schedule diagnostic](../../benchmarks/results/optimization-continuation/fixed-grid-convection-ablation-verification.json)
preserves the complete baseline and tangent while still failing both ordinary
scalar gates. This feedback alone does not explain the numerical limitation. An independent
[smaller-radius check](../../benchmarks/results/optimization-continuation/fixed-grid-original-radius-verification-v2.json)
passes the original scalar and profile tolerances at `1e-6` and `3e-7` for the
same model and horizon. It does not erase the failures at the originally declared
scales. An [independently verified original-bound trial](../../benchmarks/results/optimization-continuation/fixed-grid-original-endpoint-verification.json)
reduces the original baseline score by 5.62%; fitted-point gates remain pending. These
results establish no continuum accuracy or additional completed original cells.

Resting states, budgets, operator products, and useful finite changes must pass
for the relevant kernels and complete response. Local global-grid support and
adjusted basin fixtures do not establish trajectory or global adjusted support.
Retain guards for unsupported physics. The latest native reverse and forward
adjustment gates determine which combinations can proceed.

## 7. Statistical responses with uncertainty and convergence evidence

`statistical_response` provides means, variances, and smooth exceedance
frequencies for a stated invariant regime, including forcing-phase and
attractor-conditioning conventions. Separate periodic phase populations from
chaotic sampling and distinguish numerical error from sampling uncertainty.

The periodic provider has completed basin studies and independent forward
validation. They form M4a's scoped baseline. For chaotic-ocean research in M4b,
first establish credible stationary sampling and a response signal resolved
against autocorrelation-aware uncertainty. Compare adjustment, starts, phases,
windows, ensemble size, and effective sample size.

Candidate estimators include independent forward finite differences as well as
scalable full-response methods. Compare finite-perturbation bias, variance,
unstable-subspace and neutral-direction requirements, and complete cost.
The [feasibility study](chaotic-response-feasibility.md) and
[shadowing evaluation](shadowing-evaluation-plan.md) preserve reference benchmarks
and the omitted-response limitation of bare shadowing. Internal transpose
agreement alone cannot establish the full invariant response.

Validate any adopted estimator against independently resolved forward climates
at multiple scales. Variance and event objectives need additional sampling and
smoothing studies. A fixed burn-in or nominal window count guarantees neither
adjustment nor precision. Continue, reformulate, or defer at the declared budget
when the prerequisites remain unresolved.

## Scientific integration

The eight interface names are demo contracts. Analysis and reference-data
adapters must preserve their scientific criteria and independent validation.
The plan selects their next applications according to relevant prerequisites.

Real-data inference and the [AMOC resilience proposal](amoc-resilience-research.md)
need stated observations, historical forcing, error and discrepancy models,
and independent prediction checks. Nonlinear recovery, transitions, branch
coverage, structural uncertainty, and coupled feedbacks need further evidence.
They do not require every unrelated matrix combination to complete first.
