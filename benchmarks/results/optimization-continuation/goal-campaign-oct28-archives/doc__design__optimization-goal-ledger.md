# Differentiable-ocean goal ledger

Updated October 29, 2026. The goal remains active. The
[implementation plan](optimization-implementation-plan.md) defines commitments
and criteria. The [completion gates](optimization-completion-gates.md) remain
the authoritative capability summary. This ledger tracks their dependencies,
remaining work, and next actions across investigations. It does not replace
either document or change an original criterion.

The [publication audit][publication] establishes a reproducible support baseline
and records decisions from selected bounded investigations. It explicitly does
not complete unsupported capabilities. A passed reconstruction means that the
reported measurements were reproduced, including any failed scientific or
numerical checks. It does not mean that those checks passed.

## Status and evidence rules

- **Verified scope** means that the named evidence satisfies the stated
  commitment in its recorded configuration. Scope extensions remain conditional.
- **Scientific outcome complete** includes adequately investigated target misses
  and verified exclusions. Preserve every original failed scientific check.
- **Decision recorded** closes a bounded research decision at its stated budget.
  It does not clear a missing implementation, derivative, or physical gate.
- **Open** means required work or verification remains. A stopped or deferred
  experiment leaves its dependent capability open.
- **Conditional** means a later action is admitted only after its listed
  prerequisites. Do not run unchanged failed experiments to fill the matrix.

Each new experiment needs a versioned specification with competing hypotheses,
exact source/input/runtime lineage, response definition, original acceptance
criteria, independent validation, model/product-call and resource caps, and a
decision at its stopping rule. Reuse compatible saved evidence first. Archive
new results and failures without overwriting historical measurements, then
update the applicable rows below and the canonical completion gates.

## Milestones and deliverables

| ID | Commitment and dependencies | Status and evidence | Remaining work and next action |
| --- | --- | --- | --- |
| M0 | Maintain the configuration-, case-, source-, and cost-indexed baseline | Verified historical scope. [Baseline](optimization-baseline.md), [case audit][audit], [publication][publication] | Ongoing. Index each new result, preserve source/runtime scope and failures, and refresh only affected dependency paths. |
| M1 | Reliable finite responses, long integrations, inference; depends on D1–D4 and I1–I5 below | Verified components and historical finite studies. Native workaround accepted in selected compositions. Original decadal derivative and annual finite-update gates remain open. | Continue the selected numerical-response investigations. Do not promote a composition from a component check. |
| M2 | Equilibrium/seasonal programs and independent closure references | Scientific outcome complete for fourteen recorded basin programs, seven with scientific failures. [M2 record](optimization-m2.md) | Retain basin scope, fitted-branch and independent-start evidence. Global adjustment follows A1–A3. |
| M3 | Conservative geometry and separate grid/passage studies | Local global-grid and adjusted-fixture scopes verified. Thirty-day grid admission fails; matched passage refinement fails. [Grid][grid], [passage][passage] | The shared-face candidate passes complete native and finite checks but still fails spatial refinement; the axis comparison isolates the larger horizontal effect. The smooth-front initialization still fails spatial refinement. Saved transport decomposition excludes aperture mismatch and depth-uniform storage as sufficient explanations. Reconstruct saved hydrostatic/advection forces next. Full original trajectory and adjusted geometry remain open. |
| M4a | Periodic invariant-response baseline | Scientific outcomes complete outside geometry, including target misses. [Statistical scope](optimization-completion-gates.md#global-adjustment-and-sampling) and [paper](../paper/veros-experiments.md) | Preserve forward/fitted-branch evidence. Extend only for an admitted composition. |
| M4b | Chaotic-ocean response, conditional on S1–S4 | Decision recorded at failed sampling/physical gates. [Global decision][global], [full-response study][chaos] | Ocean capability remains open. Admit a new physical/sampling hypothesis before another ocean campaign; reference-map success cannot clear it. |
| M5 | Publish support and scientific synthesis; depends on all claimed compositions | Verified baseline of 35 original cases, with classifications preserved. [Publication][publication], [paper index][index] | Ongoing as evidence changes. Maintain tests, paper claims, hashes, costs, and a concise handoff. No whole-goal completion follows from this baseline alone. |
| B1 | Reproducible capability record for every original matrix cell | Verified scoped baseline. [Case audit][audit], [index][index] | Keep all unsupported stages explicit. Original inventory and current scientific interpretation remain separately recorded. |
| B2 | Bounded questions and continue/reformulate/defer decisions for global adjustment, chaos, turbulence policy, and passage | Decisions recorded in [global][global], [TKE][tke], [passage][passage] | New discriminating work remains actionable. These decisions do not waive unresolved derivative or implementation requirements. |

## Workstream 1: Physical derivatives

| ID | Plan commitment and dependencies | Status and evidence | Remaining work and next action |
| --- | --- | --- | --- |
| D1 | Reuse fixed full-state, salinity-entry, physical-control and history counterexamples; preserve native primals/tangents | Verified investigative scope. [Execution][execution], [history][history], [coefficient replay][coefficient] | Preserve these negative controls. Do not repeat input-history sweeps without a changed hypothesis. Use archived inputs for further isolation. |
| D2 | Identify an actionable cause, add regression, implement an evidence-supported remedy | Scoped remedy verified. [API acceptance][api] supplies reverse-only backend optimization control and the independent dense-column regression. Unique compiler mechanism remains open. | Existing default full-state failure remains a failure. Further compiler reduction must preserve the failing gradient and native primal/tangent; observers that change the gradient cannot establish original intermediate values. |
| D3 | Map callers and validate one-step, windows, and complete objectives before optimization | Selected one-step and thirty-day compositions verified. [Public composition][composition]; annual three-column composition in [annual preflight][annual] | Broader direct/full-state OceanMap and finite-response callers remain scoped candidates. Select actual scientific compositions, then verify their full response before use. A caller inventory alone is insufficient. |
| D4 | Decide neutral/TKE physical policy before further ten-year optimization | Decision recorded. [TKE formulation][tke], [signed-energy reconstruction][energy] | Neither tested policy adopted. A [two-layer finite-reservoir prerequisite](../../benchmarks/results/optimization-continuation/energy-limited-column-verification.json) passes 13 independent balance/product checks by limiting actual fluxes. The [actual native multilevel study](../../benchmarks/results/optimization-continuation/native-finite-energy-primal-v1-verification.json) passes20 research primal steps, resolved shear, positive finite W banks, separate backward-Euler heat and conservative two-column transport. Original unfunded native failure remains. The [saved native derivative verification](../../benchmarks/results/optimization-continuation/native-finite-energy-derivatives-v1-saved-verification.json) confirms three JVPs, complete VJP, 36 FD groups, positive root slopes and strict active gaps across14 physical endpoints. The [missing near-zero corner](../../benchmarks/results/optimization-continuation/native-finite-energy-corner-v1-verification.json) now passes positivity, root and per-W balance checks. Its sub-joule exchanges remain below the inherited bulk-state energy recovery bound, so relative energy accuracy is unresolved at that amplitude. The original zero-diffusivity projection failure remains. [Saved timescales](../../benchmarks/results/optimization-continuation/native-finite-energy-timescales-v1.json) give129–158s damping versus the tested3600sstep; freeze a rate-selected temporal campaign, measure cost with a reusable64step pilot, then complete temporal/active-boundary checks before broader adoption. Further unchanged decadal optimization is not admitted. |
| D5 | Exact scientific response passes physical, replay, derivative and useful-update gates | Open for original decadal/annual/trajectory-geometry failures. Workaround does not clear ordinary finite-update failures. | Apply all gates to each selected season, control family, preparation and horizon. Keep revised physics/results separate from established support. |

## Workstream 2: Long integration

| ID | Plan commitment and dependencies | Status and evidence | Remaining work and next action |
| --- | --- | --- | --- |
| L1 | Choose tangent/full Jacobian or reverse products according to control/objective dimensions | Verified execution paths in [compatibility](compiled-compatibility-validation.md), [API][api] and [annual preflight][annual] | For each admitted study record the selected product and its validation. Preserve parameter and initial-state pullbacks, forcing replay and multistep histories. |
| L2 | Validate requested-horizon closure, geometry and implicit-response compositions; depends on D5 | Verified in recorded scopes; original geometry and annual finite-response gates remain open | Validate the exact selected objective and independent evaluation. Auxiliary or one-step objectives cannot certify a terminal/full-horizon response. |
| L3 | Measure preparation, compilation, reference, replay, rejected-trial and validation costs | Historical and new guarded costs indexed in [audit][audit] and [publication][publication] | Continue whole-workflow accounting. Distinguish resumed stages from whole cases and guarded worker time from GPU-hours or elapsed project time. |
| L4 | Bound memory and retain reproducible replay | Host/disk and optional device storage verified in selected scopes. [API][api], [public composition][composition], [annual preflight][annual] | Record live arrays, executables, compilation, checkpoints and allocator reservations for each new study. Do not infer peak GPU allocation from logical payloads. |
| L5 | Adopt performance changes only after native correctness and repeated matched workflow gains | Device storage is optional; no matched whole-workflow speed/memory adoption claim | Conditional. Keep one compiled timestep with host orchestration as baseline. New compilation machinery needs a substantial repeatable gain or demonstrated material workflow benefit. |

## Workstream 3: Inference and uncertainty

| ID | Plan commitment and dependencies | Status and evidence | Remaining work and next action |
| --- | --- | --- | --- |
| I1 | Specify profile errors/correlations, priors, admissibility and data-fit region; assess weak information combinations | Specification complete for a separate prescribed-positive-mixing pilot. [Annual specification][annual-spec] | Retain original noise and prior amplitudes. Once numerical admission is resolved, evaluate prior/observation-scaled information rather than equating numerical rank with identifiability. |
| I2 | Verify annual response and useful finite changes before noisy fitting; depends on D5 | Native annual transpose/replay verified. Six unchanged-prior finite changes pass the declared screen. Vertical-mixing Taylor floor fails. [Annual scale][annual-scale] | Open. The [annual activity replay](../../benchmarks/results/optimization-continuation/annual-convection-activity-verification.json) excludes changed convective masks for the original ±1e-6 pair. Independent [sparse LU](../../benchmarks/results/optimization-continuation/annual-pressure-lu-verification.json) retains the floor, and [annual ice masks](../../benchmarks/results/optimization-continuation/annual-ice-activity-verification.json) are identical. The [ordinary opt0 comparison](../../benchmarks/results/optimization-continuation/annual-forward-opt0-verification.json) retains all baseline fields and perturbed observations bitwise. The [neutral reconstruction](../../benchmarks/results/optimization-continuation/annual-neutral-activity-verification.json) also retains identical reconstructed predicates; local extended arithmetic supplies no annual bound. The [localization](../../benchmarks/results/optimization-continuation/annual-local-defect-verification.json) matches original values/product and archives full inputs; day 250 has a local temperature defect near7.8e-9K. The [frozen-step study](../../benchmarks/results/optimization-continuation/annual-frozen-step-verification.json) resolves quadratic curvature, but the [annual range test](../../benchmarks/results/optimization-continuation/annual-curvature-range-verification.json) still fails with order 0.478 at3e-7/1e-7. Stop smaller-amplitude trials under that hypothesis. [Sampled EOS arithmetic](../../benchmarks/results/optimization-continuation/annual-eos-derivative-precision-verification.json) improves substantially, but its [native annual comparison](../../benchmarks/results/optimization-continuation/annual-eos-anomaly-verification.json) retains the floor (order 0.01634). Stop this candidate as a stand-alone remedy. The [saved branch survey](../../benchmarks/results/optimization-continuation/annual-neutral-sampled-branches-verification.json) and analytic bound exclude the horizontal maximum-arm switch in this vertical-only scope. A CPU trial restores original inputs but fails strict tangent-primal field replay at day120. The [ordinary CPU continuation](../../benchmarks/results/optimization-continuation/annual-cpu-curvature-verification.json) also fails symmetric curvature (order0.46345), excluding accelerator-only arithmetic as sufficient. The [native increment preflight](../../benchmarks/results/optimization-continuation/tracer-increment-preflight-verification.json) improves precision, and its [full annual vertical response](../../benchmarks/results/optimization-continuation/annual-tracer-increment-verification.json) passes unchanged FD/replay/Taylor gates (order 1.87621). The [remaining-column study](../../benchmarks/results/optimization-continuation/annual-tracer-increment-controls-verification.json) passes isopycnal order 1.99466 but fails weak-group wind differences at tiny scales. The [larger wind comparison](../../benchmarks/results/optimization-continuation/annual-tracer-increment-wind-verification.json) and [intermediate activity study](../../benchmarks/results/optimization-continuation/annual-tracer-increment-wind-mid-verification.json) fail, with convection/ice changes. The [conditioning probe](../../benchmarks/results/optimization-continuation/annual-wind-conditioning-verification.json) and [corrected centered projections](../../benchmarks/results/optimization-continuation/annual-wind-centered-saved-reconstruction/result.json) distinguish projection noise from state error: weak groups still fail at 3e-6 with neither mask changing, while1e-5 changes six ice cell-steps. Close stand-alone centering/scale trials. The [salinity-advection annual comparison](../../benchmarks/results/optimization-continuation/annual-salt-advection-verification.json) also fails weak wind groups with no convection/ice changes, despite improved source precision. Close this stand-alone hypothesis. Localize remaining state evaluation error using saved responses before another arithmetic or numerical-error-model decision; unchanged-prior and native reverse/checkpoint gates remain. No production adoption, CPU derivative or fit is promoted. Wind finer-column check remains unrun. |
| I3 | Test noisy synthetic recovery and independent withheld transport/later forecasts; depends on I2 | Open. No noisy fit or independent day-390–480 forecast performed | After admission, budget nonlinear fits and ordinary withheld predictions, reserve the evaluation set, and validate fitted-point products. Controlled forcing/resolution mismatch requires a separate specification. |
| I4 | Explore alternative admissible fits and nonlinear uncertainty at declared scales; depends on I3 | Open. Historical small-amplitude covariance checks and the six prior-axis screens do not quantify fitted prediction ambiguity | Compare alternative fits inside the declared data-fit region and independent predictions. Broaden posterior sampling only if nonlinear evidence warrants its measured cost. |
| I5 | Distinguish constrained feasibility, stopping, stationarity, complementarity and local optimality; depends on D4–D5 | Feasible experimental-policy ten-year witness verified; stationarity remains failed. [Constrained run][constraint] | Preserve failed `0.0078913 > 0.001` stationarity. Revisit only after physical/derivative decisions justify interpretation. No minimum-cost claim. |
| I6 | Close unchanged searches excluded by pathway/information bounds | Scientific outcomes complete for local immediate-response restriction and equilibrium/statistical observation bounds. [Completion gates](optimization-completion-gates.md#finite-prediction-and-information) | Preserve scientific failures and exact prior/error/candidate assumptions. Changed controls or information models are new experiments. |
| I7 | Extract shared production analysis only after a stable common interface emerges | Conditional | Keep transforms, priors, observations, residuals and solvers outside the timestep. Current pilot admission does not justify speculative shared infrastructure. |

## Workstream 4: Adjustment

| ID | Plan commitment and dependencies | Status and evidence | Remaining work and next action |
| --- | --- | --- | --- |
| A1 | Establish repeatable forward maps with admissible physical scope; depends on D4–D5 | Basin scope verified. Global root/annual-orbit scope open. [Global decision][global] | Select a justified physical configuration and response assumption before a new global preparation. Retain inventories, clocks/phase, histories and pressure gauges. |
| A2 | Use residual/product evidence to distinguish adjustment, inaccurate products, conditioning and inappropriate attracting-root assumptions | Bounded decision recorded. [Prepared linear reconstruction][linear], [global sampling][sampling] | Original state residual `0.418631` and linear residuals `0.117523/0.152919` remain above their respective thresholds. A new preparation/preconditioner/continuation run needs a mechanism-specific hypothesis. |
| A3 | Accepted state, stable branch, independently verified implicit sensitivity under tighter solves and changed starts | Basin scope verified; global capability open | Conditional on A1–A2. No implicit global inference or geometry optimization before these gates. Climatological means cannot substitute for annual cycles. |

## Workstream 5: Closures

| ID | Plan commitment and dependencies | Status and evidence | Remaining work and next action |
| --- | --- | --- | --- |
| C1 | Complete corrected independent-reference programs with exact alignment/projection/forcing | Scientific outcomes complete in all five recorded configurations. [M2](optimization-m2.md), [completion gates](optimization-completion-gates.md#closure-and-geometry-formulation) | Preserve failed tendency/transfer checks, fitted weights, independent references, withheld states and source lineage. No unchanged reference-generation campaign. |
| C2 | Diagnose representability and influence on circulation before enlarging a law | Shared positive-diffusivity local target excluded by a verified bound; longer fits retain circulation-transfer misses. [Assessment](optimization-assessment.md#what-can-actually-be-achieved) | Scientific reporting complete for the unchanged family. A broader physical family needs explicit missing transport/state-information hypotheses; more weights within the excluded family do not fix representability. |
| C3 | Broader law passes budgets/energetics, numerical checks and short embedded rollout before new climates | Conditional | If selected, specify replaced/augmented process and avoid double counting. Signed column flux fits alone do not justify adoption. |
| C4 | Separate tendency accuracy, embedded stability and withheld circulation/transfer with unchanged weights | Scientific outcome complete for recorded family; conditional for a new one | Require C2–C3 before longer transfer experiments or new refined adjusted climates. |

## Workstream 6: Geometry

| ID | Plan commitment and dependencies | Status and evidence | Remaining work and next action |
| --- | --- | --- | --- |
| G1 | Separate fixed-domain grid accuracy from physical passage changes | Specifications and dedicated modules delivered. [Geometry specifications](geometry-study-specifications.md) | Keep distinct case identities, physics, observations, references and acceptance criteria. Neither completes an unresolved original cell. |
| G2 | Fixed-domain observations and independent reference; useful finite grid design after full response gates | Static map, one-day response and frozen thirty-day reference verified. Full thirty-day transpose passes but ordinary differences fail. [Grid][grid], [ice probe][ice] | Open. Ice-mask switching excluded. [Convective activity](../../benchmarks/results/optimization-continuation/fixed-grid-convection-activity-verification.json) changes at 7/14 interface-steps for the same failed pair. The [frozen-schedule attribution](../../benchmarks/results/optimization-continuation/fixed-grid-convection-ablation-verification.json) preserves all 121 baseline fields and tangent but fails both original scalar gates. This mechanism alone is insufficient. The [saved input diagnosis](../../benchmarks/results/optimization-continuation/fixed-grid-saved-activity-diagnosis-v2.json) finds no exactly-zero owned wet internal Nsqr among785340interface-steps. This does not determine neutral quadrature orientation, which uses different EOS/gradient stencils. Diagnose those and observer remap branches from saved boundaries before another trajectory ablation. Preserve the initial manifest-equality assertion failure; all139original source hashes match despite later benchmark-helper manifest extensions. No optimized grid or continuum-accuracy claim. |
| G3 | Realizable passage, matched partial/discrete domain and resolved useful finite exchange; depends on resting-state/pressure validation | Native derivatives, ±20 m predictions, matched opening volume/inventories and time refinement verified. Spatial refinement fails. [Passage][passage] | Matched zero-mixing stratified rest identifies a partial-cell pressure/initialization inconsistency: [independent reconstruction](../../benchmarks/results/optimization-continuation/passage-stratified-rest-verification.json). The [separate common-face candidate](../../benchmarks/results/optimization-continuation/passage-pressure-verification.json) passes native/finite gates but retains 43.30% fine-pair error. The [axis comparison](../../benchmarks/results/optimization-continuation/passage-resolution-axes-verification.json) attributes the tested error mainly to horizontal refinement (43.2%, versus 1.7% vertical). A separately specified [40 km smooth-front study](../../benchmarks/results/optimization-continuation/passage-smooth-front-verification.json) reduces paired error to 23.72% but retains its 10% failure. Initial force resolution and inventory/storage checks pass. Smoothing alone is insufficient. The [saved transport decomposition](../../benchmarks/results/optimization-continuation/passage-smooth-transport-diagnosis.json) finds identical whole-cell apertures, no y-aggregation cancellation and 84.49% of weighted velocity disagreement in vertical shear. The storage term contributes algebraically 34.03% of paired-flux difference; depth-mean removal still leaves 15.69% shear transport mismatch. The [independent terminal force reconstruction](../../benchmarks/results/optimization-continuation/passage-terminal-force-partition-v2.json) passes raw momentum/AB/surface balances. Hydrostatic differences dominate smooth-case terminal shear acceleration, while sharp-case advection has a different balance. Diagnose evolving density feedback before another ocean intervention; terminal dominance is not whole-trajectory causality. Preserve the established pressure/enthalpy identity before adoption. Preserve original refinement failures. |
| G4 | Declare inventory/momentum conventions, remap histories and rebuild metrics/pressure/gauges | Conservative geometry foundations and local global-grid scope verified. [Local geometry][local-geometry] | Maintain fixed-concentration bathymetry semantics. Passage depth comparisons currently define separate initial-value problems; excavation-event remapping and redistribution from one common ocean remain open. |
| G5 | Continuous aperture independently evaluated in a physically equivalent discrete realization | Version 1 rounding is inequivalent. Version 2 matches volumes, entrance areas and analytic inventories but fails transport refinement. [Passage][passage] | Open. Equal opening measures alone do not establish equivalent resistance or converged flow. Require G3 before design adoption. |
| G6 | Complete selected finite-response study, then adjusted/statistical extensions only when those responses exist | Open beyond accepted local/one-day and native four-hour scopes | Require D5 plus G2 or G3. Global equilibrium/seasonal/statistical geometry additionally requires A3 or S1–S4. Retain unsupported-physics guards. |

## Workstream 7: Statistics

| ID | Plan commitment and dependencies | Status and evidence | Remaining work and next action |
| --- | --- | --- | --- |
| S0 | Retain M4a stable periodic means, variances and smooth-event results with independent forward/fitted-branch evidence | Scientific outcomes complete outside geometry. [Paper](../paper/veros-experiments.md), [chaotic feasibility][chaos] | Preserve phase-population interpretation. Extend the provider only for an admitted composition with compatible annual adjustment evidence. |
| S1 | Establish credible stationary ocean sampling, including calendar matching, changed starts, preparation, correlation times and precision; depends on admissible physics | Failed years-21–50 drift screens independently reconstructed. [Sampling][sampling], [global decision][global] | Ocean gate open. A changed physical/sampling hypothesis must distinguish slow adjustment from variability. Calendar matching has already excluded sampled-season differences; detrending is not a stationarity certificate. |
| S2 | Resolve finite-response signal and uncertainty at multiple control sizes; depends on S1 | Conditional, not performed for an accepted stationary ocean | Budget independent perturbed climates first. Any paired-run variance reduction needs measured covariance. Retain finite-step bias versus sampling-noise distinctions. |
| S3 | Budget full-response estimators against forward ensembles; depends on S1–S2 | Reference-system feasibility and NILSS/NILSAS comparisons delivered. [Chaos][chaos], [shadowing plan](shadowing-evaluation-plan.md) | No ocean estimator adopted. Bound tangent growth, unstable/neutral dimensions, replay, orthogonalization and higher-derivative cost only for the selected physical study. |
| S4 | Independent full-response validation across starts, phases, segments, windows and populations; depends on S3 | Reference scope verified; ocean capability open | Internal tangent/adjoint agreement is insufficient. Define attractor/occupancy assumptions. Variance/event studies additionally need sampling and smoothing-width evidence. |

## Current execution and handoff

1. D4's actual native finite-bank primal/energy stage passes. Independently
   reconstruct the completed native derivative products/FD and active-root gaps.
   The missing finite corner is verified with its explicit energy precision
   limit. Preserve the projection failure. Rate-selected temporal levels need a
   reusable cost pilot before the larger campaign; active-boundary checks remain.
2. I2's increment candidate passes vertical/isopycnal checks. Wind remains open
   after larger amplitudes, active-set replay and corrected affine projections.
   Salinity-advection centering also fails the unchanged annual wind gate.
   Localize state evaluation error or justify a numerical error model before
   prior screens, reverse/checkpoint checks, adoption or inference.
3. G3's shared-face pressure passes rest/native/finite gates but fails spatial
   refinement. Axis comparisons locate the tested sensitivity mainly horizontally.
   The 40 km smooth-front study reduces paired mismatch to23.72% but still fails.
   Terminal momentum reconstruction identifies hydrostatic differences in the
   smooth case. Diagnose density feedback before another run.
4. Keep G2's ordinary finite-response failure and D3's broader compositions open.
   Revisit D4/A1/S1 physical and response dependencies as evidence permits.
   No bounded deferral, publication audit or derivative failure completes the goal.

The original matrix interpretation remains 18 passing, 11 completed scientific
target misses, three unresolved-verification cases and three incomplete global
geometry cases. Preserve the original inventory's separate labels. Check live
process identity and resource admission before launching an ocean job; saved
`running` reports are historical evidence until verified otherwise.

[publication]: ../../benchmarks/results/optimization-continuation/plan-baseline-publication.json
[audit]: ../../benchmarks/results/optimization-triage/assessment-passage-grid-oct27.json
[index]: ../paper/veros-experiment-evidence.json
[execution]: ../../benchmarks/results/optimization-continuation/geometry-backend-execution-verification.json
[history]: ../../benchmarks/results/optimization-continuation/geometry-history-probe-verification.json
[coefficient]: ../../benchmarks/results/optimization-continuation/geometry-coefficient-replay-reconstruction.json
[api]: ../../benchmarks/results/optimization-continuation/device-checkpoint-api-acceptance.json
[composition]: ../../benchmarks/results/optimization-continuation/geometry-public-device-checkpoint-verification.json
[tke]: neutral-tke-formulation-decision.md
[energy]: ../../benchmarks/results/optimization-continuation/tke-admissibility-reconstruction.json
[annual]: ../../benchmarks/results/optimization-continuation/noisy-annual-preflight-verification.json
[annual-scale]: ../../benchmarks/results/optimization-continuation/noisy-annual-scale-verification.json
[annual-spec]: ../../benchmarks/results/optimization-continuation/noisy-annual-prediction-specification.json
[constraint]: ../../benchmarks/results/optimization-continuation/public-tke-terminal-constraint-resume/result.json
[global]: global-response-feasibility-decision.md
[linear]: ../../benchmarks/results/optimization-continuation/prepared-linear-verification.json
[sampling]: ../../benchmarks/results/optimization-continuation/global-sampling-reconstruction.json
[chaos]: chaotic-response-feasibility.md
[grid]: ../../benchmarks/results/optimization-continuation/fixed-grid-thirty-day-verification.json
[ice]: ../../benchmarks/results/optimization-continuation/fixed-grid-ice-gate-verification.json
[passage]: ../../benchmarks/results/optimization-continuation/passage-response-verification.json
[local-geometry]: ../../benchmarks/results/optimization-continuation/geometry-local-completion-verified.json
