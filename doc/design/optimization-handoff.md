# Active differentiable-ocean goal handoff

The single goal remains active and incomplete. The [implementation plan](optimization-implementation-plan.md)
defines the work, [completion gates](optimization-completion-gates.md) record
canonical status, and the [ledger](optimization-goal-ledger.md) tracks all 44
commitments. Preserve existing uncommitted work, original criteria, failed checks,
and frozen artifacts.

## Current work

**Objective and mode** — A2 consolidation of the global
steady-map feasibility diagnosis. The [saved support audit](../../benchmarks/results/optimization-continuation/global-adjustment-tke-support-v1-decision.json)
found an 18.44-fold increase in the unweighted TKE deficit on fewer
interfaces. The [archived implicit column reconstruction](../../benchmarks/results/optimization-continuation/global-adjustment-tke-column-v1-decision.json)
replays the original map bitwise. At the worst persistent interface,
inherited TKE contributes `−1.54074e-2 m²/s²` and the signed volume
sources contribute `−1.04455e-5 m²/s²`. The vertical buoyancy conversion
is the largest sink after solving the coupled column. The comparison
column has a positive source balance.

The [nonnegative-input replay](../../benchmarks/results/optimization-continuation/global-adjustment-tke-projection-v1-decision.json)
clips every negative TKE history coordinate and recomputes the original
map. The two observed implicit matrices and sources remain bitwise
identical. Only TKE and its tendency change in the packed output. Negative
TKE reappears at 8,152 wet interfaces before advection, with 8,130 remaining
after it. The scaled root residual remains 0.418631. This excludes clipping
as a repair for this archived input and leaves the original global root
and physical gates open.

The [source-budget reconstruction](../../benchmarks/results/optimization-continuation/global-adjustment-funding-screen-v1-decision.json)
finds that the focal column starts with zero TKE and has a negative
integrated source balance despite positive mechanical surface input. The
[saved global bound](../../benchmarks/results/optimization-continuation/global-adjustment-funding-coverage-v2-decision.json)
certifies the same integrated obstruction in at least 37 of 2,320 wet
columns, including 31 of 35 with zero incoming TKE throughout. Conservative
vertical redistribution and damping alone cannot produce a nonnegative
implicit solution there. The previously verified energy-limited laws do
not cover these archived sources and geometry.

[Issue #922](https://github.com/team-ocean/veros/issues/922) reports the
same interior TKE mechanism in the shipped `global_1deg` setup. In this
prepared partial-cell `global_4deg` replay, [removing the diagnosed advection
work debit at fixed coefficients](../../benchmarks/results/optimization-continuation/global-adjustment-advective-work-source-v1-decision.json)
leaves both focal interior source entries identical. The term was a
surface credit in that column at this step. The replay does not diagnose
the onset of negative EKE reported in the issue.

**Effort** — This cycle used 96.79 guarded seconds for two ordinary GPU
steps and 1.71 host seconds for independent checks. The linked preparation,
linear solve and replay workers total 622.33 guarded seconds. No adjoint
or fitting work was performed. Active effort was unmeasured.

**Saved engineering** — The partial-cell restart reader verifies the
wet-cell indices against existing fractions, including in files without
vertical metadata. The [witness](../../benchmarks/results/optimization-continuation/partial-cell-hdf5-topology-v1-decision.json)
exhibits a declared wet tracer cell with zero occupied thickness after a
mismatched read. The check is saved as local commit `e016d29af` in
`build/optimization-partial-cell-restart-pr/source`. Five focused branch
tests and four combined-checkout tests pass. The original global HDF5
file agrees with all 28,499 wet tracer cells of the saved carry.

The [vertical-grid witness](../../benchmarks/results/optimization-continuation/vertical-grid-hdf5-reference-v1-decision.json)
finds a 0.179% temperature inventory difference on the wrong same-shaped
grid. Commit `d2f7dcc38` in `build/optimization-vertical-grid-restart-pr/source`
records the layer widths in new files and checks them before loading fields.
Serial JAX and NumPy checks pass, including the legacy file path. The
[immediate observer check](../../benchmarks/results/optimization-continuation/published-geometry-hdf5-observer-v1-decision.json)
separately measures changes of +0.03264 PW and +0.01141 Sv after a legacy
read. The [GM reconstruction](../../benchmarks/results/optimization-continuation/published-geometry-hdf5-gm-v1-decision.json)
recovers both transports using the previous histories on the archived
path. It added 2.21 guarded seconds, for 317.85 seconds across the linked L4
workers. The tutorial update is saved on the partial-cell branch.

The native grid setup now has a focused local patch that rejects
nonfinite or nonpositive `dzw` before using the metrics. Commit
`beada8f34` on `codex/validate-vertical-grid-setup` is saved in
`build/optimization-vertical-grid-setup-pr/source`. Four serial NumPy
tests and 19 serial JAX CPU tests pass. The linked patch and review draft
are recorded in the [local verification](../../build/optimization-vertical-grid-setup-pr/verification.json).

**Current objective and mode** — A2 consolidation of the 4° annual
adjustment evidence. The [second annual map](../../benchmarks/results/optimization-continuation/global-adjustment-second-seasonal-cycle-v2-result.json)
keeps TKE and EKE positive without a surface correction. The
[same-phase audit](../../benchmarks/results/optimization-continuation/global-adjustment-second-seasonal-audit-v1-decision.json)
finds a smaller salinity maximum and a larger full residual, now 27.40,
set by EKE at a different 65 m wet level. The [daily EKE audit](../../benchmarks/results/optimization-continuation/global-adjustment-second-seasonal-eke-audit-v1-decision.json)
reproduces the annual endpoint bitwise. Local sources exceed damping
and net export, with horizontal friction the largest annual source
and skew conversion nearly as large as friction in the last quarter.

**Next** — Check the mean-flow kinetic energy lost to horizontal
friction and the finite tracer enthalpy transferred by skew mixing
at the new EKE witness. This distinguishes a conversion imbalance
from continued adjustment of the flow before another annual run.
Keep the original root and response gates and the partial-cell
IDEMIX guard.

**Effort** — The linked A2 runs total about 1,702 guarded seconds. This
cycle used 130.56 guarded seconds, 4.31 host seconds, 360 native steps
and their exact replay, and zero AD calls. Active effort is unmeasured.

## Pressure crossing evidence

**Objective and mode** — D3 consolidation of pressure response through the
day-17 TKE recipient switch. The [ten-day comparison](../../benchmarks/results/optimization-continuation/published-anchor-pressure-window-v1-decision.json)
matches all 137 archived day-20 fields. Three centered pairs fail when the
negative perturbation switches the focal recipient off. The remaining pair
matches the cached adjoint. The [held-out crossing test](../../benchmarks/results/optimization-continuation/published-anchor-pressure-crossing-v1-decision.json)
correctly brackets the change in each momentum direction and predicts the
`1.56532e-6` pressure jump from one prior crossing. The original derivative
failures and thirty-day finite-inverse decision remain in force.

**Effort** — 109.91 guarded seconds, 157 forward steps, and 10 reverse calls
across the window and held-out comparisons. The linked cache and pressure
studies total 695.20 guarded seconds. Active effort was unmeasured.

## One-step pressure evidence

**Objective and mode** — D3 consolidation of the cached day-10 pressure
response on the retained positive geometry carry. The [verified comparison](../../benchmarks/results/optimization-continuation/published-anchor-pressure-v1-decision.json)
passes 26 wet momentum-history entries against the independent 2,320-cell
pressure system. Both directions pass centered native differences at `3e-4`
and `1e-4`. The largest full-wet pressure-response error is `2.94e-8` relative
to the sparse solution. All 137 fields match at restore and day-11 replay,
and one recorded cache load serves the reverse.

**Effort** — 62.08 guarded seconds, 11 forward steps, and one reverse call.
The linked cache and pressure studies total 585.29 guarded seconds. Active
effort was unmeasured.

## Cached tracer-seed evidence

**Objective and mode** — D2 consolidation of the cached CUDA reverse on the
published build. The [verified tracer-seed comparison](../../benchmarks/results/optimization-continuation/published-reverse-tracer-seeds-v2-decision.json)
passes 162 wet-level comparisons for mixed, temperature-only, and salinity-only
terminal seeds at the two original columns. Cross-tracer history responses
are exactly zero, and the separated results sum exactly to the mixed result
at those entries. All 137 model fields replay bitwise in each lane. One verified
executable load serves all three reverse calls. The preceding run stopped on
the Python JIT wrapper counter after the mixed reverse and remains archived.

**Effort** — 169.29 guarded seconds including the retained attempt, with
83.70 seconds, seven forward steps, and three reverse calls in the verified
worker. The linked cache work totals 523.21 guarded seconds. Active effort
was unmeasured.

## Coarse passage prediction

**Objective and mode** — G3 consolidation of the coarse-only shear predictor.
The [coarse reconstruction and reflected-field check](../../benchmarks/results/optimization-continuation/passage-coarse-predictor-limits-v1-verification.json)
preserve the coarse face transports and occupied continuity. With measured
storage, the coarse-only shear prediction leaves endpoint transport errors of
25.66%, 38.62%, and 38.62%. Starting from the exact restricted fine velocity
changes its endpoint shear by only 3.5% of the archived shear norm. Two fine
fields with identical coarse transports yield a lower bound of 93.35% of the
archived norm on the common prediction's error for at least one field. The
reflected field is a diagnostic construction from the saved velocities. Park
the tested reconstruction and preserve the original coupled spatial gate.

**Effort** — The predictor and attribution used 20.67 guarded seconds and
0.24 seconds for independent checks, with no ocean steps or products.
Cumulative guarded time for the linked fixed-density runs and diagnostics
is 131.62 seconds. Active effort was unmeasured.

## Support reconciliation

**Objective and mode** — M5 synthesis of the checkpoint, coupled TKE, and
fixed-grid predictor evidence. The [reconciliation](../../benchmarks/results/optimization-continuation/checkpoint-tke-grid-support-reconciliation-v1.json)
adds 14 evidence references and verifies all 35 original primary reports.
It indexes 380.37 guarded seconds, including the two TKE configuration
failures, for 1,469.33 seconds across this and the prior geometry reconciliation.
The reconciliation used no ocean calls and leaves all 35 classifications
and 44 ledger commitments intact. Active effort was unmeasured.

## Fixed-grid prediction evidence

The [verified archived comparison](../../benchmarks/results/optimization-continuation/fixed-grid-finite-prediction-v1-verification.json)
rules out the tested quadratic and rescalings of the native tangent as
quantitative finite predictors at the two saved coordinates. Keep the 5.62%
verified endpoint improvement and original stop-before-fit decision.

**Effort** — This comparison used 0.20 guarded seconds plus 0.01 seconds
for independent arithmetic, with no ocean steps or products. Six core
grid and reference workers used 600.73 earlier guarded seconds. Active effort
was unmeasured.

## Coupled TKE evidence

The [two-step replay](../../benchmarks/results/optimization-continuation/published-inverse-coupled-tke-v3-decision.json)
used the same day-16 carry for both policies and reproduced the archived
standard focal fields. The optional policy returned day-18 focal diffusivity
to the background value. Outside the focal column, 914 of 26,166 interfaces
dropped below the declared one-percent excess above background and none
crossed above it. The largest outside-column change was `0.0603 m²/s`,
roughly 1,000 times the focal change. The optional policy also increased
day-17 surface share of the allocated numerical work from 2.8% to 9.4%.
Park this option as a localized remedy. The two-day comparison does not
establish a long-run TKE policy or clear the original derivative gates.

**Effort** — This coupled comparison used 136.84 guarded seconds and 18
ordinary steps including two preserved setup failures. The verified run
used 75.91 seconds and 10 steps. Active effort was unmeasured.

## Checkpoint evidence

**Comparison** — The [retained day-10 checkpoint](../../benchmarks/results/optimization-continuation/published-geometry-anchor-v1-decision.json)
stores 184 array leaves and restores all 137 original model fields
bitwise. A fresh worker reaches day 20 without the initial control map
or first ten timesteps and matches the archived model fields bitwise.
The [standard HDF5 test](../../benchmarks/results/optimization-continuation/published-geometry-hdf5-v1-decision.json)
verified all 27 fields on disk and matched 79 of 137 model fields after read
and 63 at day 20. The [controlled replay](../../benchmarks/results/optimization-continuation/published-geometry-hdf5-split-v1-decision.json)
restored all 137 day-20 fields after replacing only the eight rebuilt geometry
arrays. Replacing only the 50 omitted fields reproduced the standard HDF5
result to the precision recorded in the comparison. The largest owned wet
temperature difference was `1.06e-11 K`, and the maximum normalized observation
difference was `4.03e-12`. This is one ordinary path on the pinned CUDA build.
The [M5 reconciliation](../../benchmarks/results/optimization-continuation/published-geometry-support-reconciliation-v1.json)
adds the published geometry and TKE evidence to the paper and support
record while retaining all 35 original case records and classifications.

**Effort** — The checkpoint comparison used 243.32 guarded seconds and
70 ordinary steps across all three stages. The M5 reconciliation verified 22 new references
without ocean calls and accounts for 1,088.96 earlier guarded seconds
across the geometry and TKE stages. Active effort by objective was not
measured.

## Preserved earlier work

The original 30-day grid study passes native transpose and replay, but fails its
three declared finite-difference scales. A separately configured test on the
same model at `1e-6` and `3e-7` passes the unchanged scalar and four profile
tolerances; [independent verification](../../benchmarks/results/optimization-continuation/fixed-grid-original-radius-verification-v2.json)
confirms the saved results. The [hotspot diagnosis](../../benchmarks/results/optimization-continuation/fixed-grid-hotspot-neutral-diagnosis-execution.json)
identifies strong local finite curvature, rather than an incorrect local derivative.
Neither result erases the original failures.

The original grid-bound trials completed 60 ordinary steps in 23.92 guarded
seconds at 1288 MiB. The lower bound achieves a 5.62% reduction from the original zero-coordinate
score, exceeding the original 5% target; [independent saved verification](../../benchmarks/results/optimization-continuation/fixed-grid-original-endpoint-verification.json)
confirms the score and physical screens. The upper bound worsens it by 11.19%. The separate candidate derivative diagnostic V2 completed in 65.30 guarded
seconds at 3259 MiB. Its JVP and VJP agree and all 121 fields replay bitwise,
but scalar and all four profile groups fail at all three original FD scales.
[Independent saved verification](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-saved-verification.json) confirms those failures. [Saved candidate conditioning](../../benchmarks/results/optimization-continuation/fixed-grid-candidate-conditioning-diagnosis.json) reproduces selected local coefficient products but does not isolate the global cause or justify extra scales. No fit has run. Evaluate admission against the original criteria before a fit;
record the endpoint and its actual limitations rather than silently revising a gate.

The original annual increment candidate passes vertical and isopycnal checks,
but its binary64 wind groups and original Taylor gate remain failed. A separate
63-mantissa-bit ordinary reference has a verified 360-day baseline and four
original wind perturbation paths. The [independent full-year reconstruction](../../benchmarks/results/optimization-continuation/annual-extended-wind-full-response-saved-v1.json)
confirms all twelve profile groups at both original scales. The original Taylor
decision still fails: remainders `6.25e-10` and `6.94e-11` straddle its
`1e-10` order-resolution floor and absolute remainder threshold. Stored
convection/ice masks match on compared owned wet support, both against native
paths and against the extended baseline; neutral branch identity is not proven.
This is separate reference arithmetic, not a native binary64 repair. A [saved
ice-margin study](../../benchmarks/results/optimization-continuation/annual-extended-wind-ice-margins-v2.json)
finds large local checkpoint margins but cannot bound intervening days; the
archived ±1e-5 trial changes six ice cell-steps. The separately specified ±6e-6 hypothesis has independently verified first
steps and day-120 prefixes. Its [day-120 pair](../../benchmarks/results/optimization-continuation/annual-extended-wind6-day120-pair-saved-v1.json)
passes four profile groups. The [positive day-240 continuation](../../benchmarks/results/optimization-continuation/annual-extended-wind6-plus-continuation-saved-v1.json)
passes independent verification. The negative continuation stopped at day 172
on one ice change at `[14, 6]`, independently reconstructed in the [saved
failure check](../../benchmarks/results/optimization-continuation/annual-extended-wind6-branch-failure-saved-v1.json).
The revised case fails its branch gate; its crossing mechanism remains unresolved.
It cannot replace the original failed Taylor rule. Native
full-objective reverse, useful-change and fitted-point gates remain open. No
annual fit or production adoption is admitted.

The [prescribed-density passage diagnostic](../../benchmarks/results/optimization-continuation/passage-prescribed-density-verification-v1.json)
passes independent saved verification but fails its separate 10% spatial gate:
E/W/paired errors are 35.30%/32.00%/32.00%. Evolving density feedback is not
necessary for this diagnostic's mismatch; the remaining mechanism is unresolved.
This externally forced experiment makes no closed-energy or adoption claim. The
original coupled 23.72% failure remains.

The [finite-energy temporal recovery](../../benchmarks/results/optimization-continuation/native-finite-energy-temporal-recovery-v3.json)
verifies all 1,792 saved step pairs. Refined potential-energy and heat allocation
pass the declared common-hour temporal gate, but the original hourly step
allocates 62.16% of the initial bank more potential energy than the finest run.
The result covers the stated linear-EOS fixture, not global closure support.
Preserve the preceding driver and serialization failures; do not rerun completed
trajectories. A [saved boundary prediction](../../benchmarks/results/optimization-continuation/native-finite-energy-boundary-saved-v1.json)
locates the hourly discrete-map transition at shear amplitude 1.46613, with a
unique consuming interface within each of four identical columns. The refined
unsheared cases are already funded. The [separate boundary campaign](../../benchmarks/results/optimization-continuation/native-finite-energy-boundary-verification-v1.json)
passes independent strict-side physical and derivative checks. A `1e-10`
limited-branch safety margin means exact continuity is not established. Hourly
temporal inadequacy prohibits interpreting its kink as a resolved physical
transition. A [saved coupled-rate screen](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-rate-verification-v1.json)
passes its one-percent work and heat comparison to the finest saved hour
(0.501% of the initial bank). Four converged starts do not prove global
uniqueness; a [separately specified native primal step](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-primal-saved-v1.json)
now passes independent reconstruction. Its first tracing failure is preserved;
[Native JAX products](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-derivatives-saved-v1.json)
now pass independent saved verification on the same unsheared tile. The first
JVP exposed an unbatched tdma primitive; the sequential-map correction and
failed attempt are preserved. The separately specified [32-step temporal pilot](../../benchmarks/results/optimization-continuation/native-finite-energy-coupled-temporal-pilot-v1-cpu/result.json)
completed its recorded checks in 6.62 guarded seconds with 932 MiB peak process-tree
memory. It still requires independent saved-state verification before a separate
continuation admission; this prefix does not establish temporal convergence.
Broader-physics commitments remain open.

## Runtime and provenance

Use `PYTHONPATH=. env/veros-verification/bin/python` from the repository root.
GPU jobs require host access. Freeze specs and resource guards before numerical
work, serialize numerical workers, and check actual process identity before
launching. A historical `running` report alone does not establish a live worker.
Do not edit frozen producers, specifications, or reports in place.

[Source compatibility](../../benchmarks/results/optimization-continuation/annual-convection-source-compatibility.json)
accounts for seven evidence-only changes in `triage.py`; do not bypass a new
numerical-source mismatch. The native full-state reverse has a verified explicit
reverse-only compiler workaround, while its unique cause and broader
compositions remain open. Do not repeat unchanged failed hypotheses.

The original matrix interpretation remains 18 passing, 11 completed scientific
target misses, three unresolved-verification cases, and three incomplete global
geometry cases. The [October 29–31 reconciliation](../../benchmarks/results/optimization-continuation/goal-campaign-oct29-31-reconciliation-v2.json)
adds 15 scoped reports, preserves all 44 ledger rows and 35 classifications,
and accounts for 385.02 additional guarded seconds across 27 unique guards.
Its initial schema failure and all prior index snapshots and audits are preserved.
Reconcile subsequent results in a new versioned record.

The [next evidence reconciliation](../../benchmarks/results/optimization-continuation/goal-campaign-oct31-continuation-reconciliation-v1.json)
adds eight scoped reports and counts 734.80 additional guarded seconds across
13 unique workers, while preserving all 44 commitments and 35 case records.
Earlier evidence-index snapshots and the candidate derivative failure remain
unchanged. Reconcile later results in a new versioned record.

The [wind evidence reconciliation](../../benchmarks/results/optimization-continuation/goal-campaign-oct31-wind240-reconciliation-v2.json)
indexes 13 verified reports through day 240 and records 1,693.53 additional
guarded seconds across 26 workers, preserving all 35 case records and 44 ledger
commitments. Reconcile later day-360 evidence separately.
