# Differentiable research acceptance demos

Forty-four executable experiments define acceptance criteria for scientific uses
of Veros AD. Unmet criteria are reported as failures.

The [implementation and research plan](../../doc/design/optimization-implementation-plan.md)
sets experiment priorities and distinguishes the published capability baseline
from open research. The [support status](../../doc/design/optimization-completion-gates.md)
records verified configurations and unresolved gates. Scoped study results do
not replace the original global acceptance requirements.

The [optimization capability matrix](MATRIX.md) adds 35 scientific cases covering
all seven tasks across local, trajectory, equilibrium, seasonal, and statistical
responses. It records the research-question coverage and proposed APIs needed
to make currently unsupported studies run. Export it with `--matrix`, run it
with `--demo matrix`, and select cells using `--task` and `--response`.

The seven focused scientific cases are bathymetry optimization, forcing
response, joint state/forcing estimation, mixing calibration, observation
design, closure learning, and equilibrium sensitivity. Gradient-horizon and
checkpoint-replay cases exercise shared infrastructure. The closure and
equilibrium experiments are explicitly column prototypes using Veros' TDMA
primitive. Their results do not establish global ocean closure learning or
equilibrium sensitivity.

## Running

Use a Python environment with Veros' JAX dependencies installed, from the
repository root:

```sh
python -m benchmarks.ad_demos --list
python -m benchmarks.ad_demos --mode smoke --output /tmp/ad-smoke
python -m benchmarks.ad_demos --mode acceptance --output /tmp/ad-acceptance
python -m benchmarks.ad_demos --demo forcing_response --setup global_4deg \
  --mode acceptance --output /tmp/ad-global-forcing
```

Each case runs in a fresh serial process with a timeout. The parent continues
after failures and exits with a nonzero code if any case fails, errors, or
times out. Each experiment produces a JSON report and a log. `summary.json`
collects all results. JSON retains measured values, tolerances, failed checks,
configuration, versions, elapsed time, and process peak RSS where available.
The M1 and M2 runners also accept `--device gpu`. Run GPU jobs with a CUDA-enabled
JAX environment and the native CUDA TDMA extension. Select the device using
workload measurements; small basin cycles can be faster on CPU.
Checks are saved incrementally so completed measurements survive a timeout or
process failure. Nonfinite measurements serialize as `null` and fail checks. A
previous report is removed before rerunning its case. Supply a separate output
directory for each configuration you want to retain.

Reports also retain dependency versions, CPU affinity, source fingerprints and
source snapshots, native-extension fingerprints, seeds, and local asset hashes.
Physical source and extension fingerprints follow the imported Veros package,
including runs that load a frozen package outside the checkout.
Executing matrix cases record their model settings and preparation time. Inverse
reports distinguish optimizer stopping from numerical rank and observation
strength. These diagnostics do not change the scientific checks.

Perturbation optimizers save completed stages, accepted iterates, and evaluated
constraint control/value/gradient pairs through callbacks without additional
numerical evaluations. The host descent and constrained solver accept an
explicit `value_and_grad_fn`; `forward_value_and_grad` assembles a scalar
gradient from sequential JVPs for measured small-control workloads. Their default
derivatives and the independent response audits retain reverse products.

Statuses distinguish `passed`/`failed` acceptance runs from
`smoke_passed`/`smoke_failed`, execution `error`, and `timeout`. **A smoke pass
is not scientific acceptance.** The focused ocean fixtures use six smoke steps
and default to 30 days for acceptance, with a minimum-window check. `--steps`
overrides the integration length without bypassing that check. Matrix cases use
the preparation and response windows in [MATRIX.md](MATRIX.md), including
annual and ten-year trajectory experiments. These acceptance windows still
require scientific validation. The column closure acceptance window is 96
steps, with a four-times-longer held-out rollout. Column equilibrium acceptance
uses 512, 2048, and 8192 daily steps to test convergence to the adjusted state
and its sensitivity.

Small ACC runs use an 8 × 8 × 15 grid and 600-second momentum/tracer steps. This
is a numerical fixture with a restricted geographic domain, not a realistic ACC
simulation. Global runs retain the stock 90 × 40 × 15 grid and its 86400-second
tracer/1800-second momentum timesteps. Global setup needs its external assets.
`--spinup-steps` advances the starting state before constructing controls and
records its initial time. This state is held fixed during differentiation.
Spinup parameter dependence is not included.

Initial-temperature controls update all three tracer slots and recompute density,
stratification, and enthalpy fields. Velocity and tendency histories remain fixed.
The control does not construct a dynamically balanced initial state.

`--physics default` preserves enabled setup physics. `--physics fixed` disables
TKE/EKE/IDEMIX and uses constant mixing as a separate controlled experiment.
Its background vertical diffusivity is set to `1e-5` m²/s so positive log-scaled
calibration controls have a nonzero baseline.
Neutral and skew mixing stay enabled. Results from this configuration do not
validate the default parameterizations. The forcing kernel now handles inactive
TKE, allowing global fixed-mixing experiments to initialize. See the reports
below for measured configuration limits. `--device gpu` selects GPU execution.
Finite-response matrix cases can also use `--checkpoint-storage device` to keep
state RAM checkpoints on that device. Host storage remains the default. Slot and
byte budgets count the checkpoint payload in the selected location; compilation,
live fields, forcing records and allocator reservations require additional memory.
The native GPU regression and thirty-day inverse composition pass with device
checkpoints and `--reverse-backend-optimization-level 0`. The latter option
disables backend optimization only for the checkpoint reverse executable. It is
an explicit workaround for the measured native reverse discrepancy, with unchanged
forward compilation and physics. See the
[acceptance record](../results/optimization-continuation/device-checkpoint-api-acceptance.json)
for its numerical and resource scope. These options require finite-response
matrix cases and do not configure direct `OceanMap` reverses.
`--tke-policy positive_diffusion` enables an experimental turbulence
discretization through `enable_tke_positive_diffusion`. It combines implicit
positive-part diffusion and damping, a surface energy constraint, and continuous
global allocation of numerical work. The stored interior energy can remain
negative after forcing and advection. The setting is off by default. Reports
record the policy explicitly; the preserved ten-year candidate results and
current public verification are detailed in the
[continuation record](../../doc/design/optimization-continuation.md).
PyOM transfer rejects the enabled policy because its Fortran model does not
implement these equations.

These experiments initialize no MPI communicator, including in MPI-enabled
installations. `--timeout` sets a per-case limit in seconds (default 600).

## Scientific cases

| Case | Controls and observations | Required behavior |
| --- | --- | --- |
| `bathymetry_optimization` | A 20 m sill-depth mode in an 8 × 10 × 4 basin with partial bottom cells, constant mixing, stable stratification, and surface pressure. Synthetic sea surface height and surface velocity sensors. | AD, finite-difference, and Taylor checks pass. Training misfit falls by 90%. Maximum depth error is below 1 m. A double-length held-out trajectory improves by 50%. RAM/disk replay gradients agree. |
| `forcing_response` | Two latitude cosine patterns, each with zero wet-area mean and unit area-weighted RMS. 20 W/m² per unit control. Objective is regional heat-content change, in joules, normalized by an imposed heat-input scale. | AD checks pass. A projected update increases regional heat content. Control norm stays below one. Both prescribed and actually applied added flux remain globally balanced. |
| `state_forcing_twin` | A 1 K upper-ocean initial-temperature mode and two flux modes. Synthetic regional T/S profiles and section transport at three times. Fit the first two times and hold out the last. | Training misfit falls by 90%. Held-out misfit falls by 50%. Scaled controls recover within Euclidean distance 0.15. Failure of recovery can expose an unobservable control or insufficient optimization. |
| `mixing_calibration` | Positive log-scaled `c_k`/`c_eps` with TKE, or `kappaH_0`/`K_iso_0` with fixed mixing. Fit regional T/S profiles and transport against a known-parameter trajectory. | Training misfit falls by 90%. Double-length rollout error falls by 50%. Log-parameter recovery error is below 0.1. |
| `observation_design` | Whitened observation Jacobian of the twin experiment. A unit Gaussian prior on scaled controls. Greedy selection targets the first flux-mode variance. | Transpose identity and finite perturbation prediction hold. Observations reduce target variance by 20%. Smallest Jacobian singular value exceeds 0.1. A sampled local posterior reproduces its predicted variance. |
| `closure_learning` | Conservative implicit column diffusion with positive face diffusivity `1e-3 * exp(z0 + z1 * tanh(dT/dz / 0.02))`, in m²/s. | Training misfit falls by 90%. A different initial profile and four-times-longer rollout improve by 50%. Diffusivity stays positive. Column heat is conserved. Parameters recover within 0.15. |
| `equilibrium_sensitivity` | A diffusively coupled column with bottom heat input and 30-day surface restoring. Compare a stationary TDMA solution, a residual-equation adjoint, and finite adjustment trajectories. | Stationary residual is below tolerance. Adjoint and solver AD agree. Adjusted objective and its gradient converge to equilibrium within `1e-4`. |

The ocean observation operator uses interior wet-cell volume weights, excludes
halos, and computes upper-1000-m meridional transport in Sv at the middle
V-grid section, including partial-layer overlap. It is not a density-binned
overturning diagnostic. The focused inverse fixtures generate synthetic truth
with the same model. Matrix closure and grid-design cases instead require
independently refined Veros references. Passing demonstrates the
numerical workflow under those assumptions, not performance against real
observations or model discrepancy.

The twin/design uncertainty scales are 0.05 K for temperature, 0.02 g/kg for
salinity, and 0.5 Sv for transport. Mixing calibration instead normalizes each
observation by its truth/baseline difference, floored at `1e-4` in that
observation's units. These explicit numerical fixtures need reassessment before
using real data. Observation-design covariance is a local linear-Gaussian
calculation, not a validated nonlinear posterior.
Its small Jacobian is assembled from individual JVPs, so this experiment does
not require batching support in every numerical primitive.

Global added flux is applied after the stock forcing calculation and blocked
where the combined flux would cool water below the setup's -1.8 °C ice threshold.
Ice blocking can break the prescribed zero-integral flux budget. The applied
budget check intentionally exposes this. The heat budget check covers the added
flux, not the entire ocean heat budget or density-related energy conversions.

## Shared validation

`gradient_horizon` checks up to three increasing lengths up to the requested window.
Each length compares primal values, forward/reverse directional derivatives,
central differences at five perturbation scales, Taylor remainders, and an
actual finite descent step. It starts from the configured state. Repeat with
other spinup lengths and forcing/physics configurations before asserting a
supported horizon. It does not choose a model-wide horizon from one objective.

The Taylor check requires an observed order between 1.7 and 2.3 in at least one
resolved interval, or all remainders below `1e-9 * max(1, abs(loss))` for a
response whose curvature is unresolved at the tested scales. This also admits
affine objectives. Central differences must agree at two or more scales.
If the original five scales do not resolve agreement, the sweep adds four
smaller scales down to `1e-6` with the same tolerance. Reports retain every
measurement and the number of matches in the original sweep.
For a diagnosed narrower branch, programmatic response configurations can set
`gradient_finer_scales` to an explicit tuple of additional perturbation sizes.
Those pairs run only if the existing plateau or Taylor check fails, retaining
all earlier measurements and the same tolerances and two-scale requirement.
Branch-dependent objectives may fail these conditions. The report retains
the measurements and failed checks.

`checkpoint_replay` compares composed AD with RAM/disk replay using one or two
RAM slots. It checks loss, control-map VJP, runtime parameter gradient, and storage
budgets. It uses a terminal objective. Diagnostic-window replay is covered
separately in `test/checkpointing_test.py`.

The bathymetry case uses the partial-cell API described in
`doc/tutorial/differentiation.rst`. It runs its own basin fixture independently
of `--setup` and `--physics`, starts from rest, and rejects nonzero spinup.
Its acceptance window is 96 steps at 300 seconds, or eight hours. The held-out
trajectory is sixteen hours. These lengths test the inverse workflow rather
than a general ocean sensitivity horizon. Observation residuals use one
truth/baseline response scale per sensor type, floored at `1e-8` in that type's
units. Geometry changes retain initial concentrations and zero velocity
histories. The experiment checks local fixed-topology depth controls. It does
not validate moving coastlines or global bathymetry estimation.

The default neutral-slope policy is unchanged. `--neutral-policy nonstable`
selects zero slope at nonstable and surface quadrature stencils through
`enable_neutral_nonstable_zero_slope`. Stable stencils retain their original
formula. This opt-in discretization requires its own forward and derivative
validation.
Distinguish runner and import errors from numerical or scientific failures.

## Pytest acceptance lane

Ordinary tests check the harness without requiring the scientific cases to pass.
The expensive acceptance lane is opt-in:

```sh
python -m pytest test/ad_demo_test.py --backend jax
VEROS_RUN_AD_ACCEPTANCE=1 python -m pytest test/ad_acceptance_test.py
```

`VEROS_AD_SETUP`, `VEROS_AD_PHYSICS`, and `VEROS_AD_TIMEOUT` select the acceptance
configuration. Column cases retain their column scope regardless of the ocean
setup selection. Matrix cases require global geometry in acceptance mode and
include explicit failures for missing ocean closure, adjustment, statistical,
and geometry capabilities. Existing column fixtures retain their smaller scope.
Ordinary coverage tests and response-contract tests are in `test/ad_matrix_test.py`.

## M0 baseline investigations

The opt-in baseline runner requires `psutil`. It profiles the existing terminal
checkpoint driver and streamed per-step tangents independently of the matrix's
direct-AD response adapter. Horizons and preparation are timestep counts, so one
global 4-degree tracer step is one day. Global profiles require `--global`.

```sh
python -m benchmarks.ad_demos.baseline --lane profile --global \
  --horizons 1 7 30 --preparation 0 30 --objectives heat transport \
  --output /tmp/ad-m0-global
python -m benchmarks.ad_demos.baseline --lane diagnose \
  --output /tmp/ad-m0-diagnosis
python -m benchmarks.ad_demos.baseline --lane checklist \
  --output /tmp/ad-m0
```

The checklist reads `/tmp/ad-m0/smoke/summary.json`, produced by the matrix runner.
Diagnosis repeats the unchanged inverse objectives with larger iteration budgets
and several starting points. Perturbation investigations search for feasible
bounded controls. Observation investigations compare the selected sensors with
the information from every candidate. These are supporting investigations and
do not replace the primary acceptance reports.

Each profile or diagnosis runs in a fresh serial CPU process. Defaults allow 600
seconds and 5500 MiB of process-tree RSS while reserving 3000 MiB of available
system memory. Resource stops retain completed measurements and their stopping
reason. A `measured` status means the investigation completed; its numerical
checks can still fail. See the
[M0 baseline report](../../doc/design/optimization-baseline.md) for measured scope
and the dependency checklist.

Use `--products tangent` or `--products finite_difference` to measure stages in
separate processes. `--fd-epsilons` selects distinct perturbation scales.
`--control-family` isolates initial-state, forcing, or parameter directions.
The baseline runner's `--neutral-policy surface` control reuses the surface
neutral probe inside a worker process. `--neutral-policy nonstable` selects the
opt-in model setting described above.

## M1 finite response execution

Local and trajectory matrix cases use host checkpoint adjoints and streamed
JVPs. Observation cotangents pass backward through each observation boundary,
including initial-state and runtime-parameter controls. Local cases process
their four forcing phases sequentially. `--ram-checkpoints` and
`--disk-checkpoints` set storage slots, defaulting to four RAM slots and no disk
slots. Observation-boundary carries and compiled executables also consume
memory outside these slots.

Trajectory perturbation objectives use `Response.terminal_feature` for affine
functions of the final observation. The factory compares validated forward and
replay counts for one complete checkpoint traversal and the existing segmented
path. Small checkpoint budgets can favor segmentation. Both paths pull state
and runtime-parameter cotangents through the same control transform and retain
the original objectives, derivative criteria and optimization checks. The count
comparison does not predict wall time or disk I/O cost.

Small-control Jacobians share each timestep's primal linearization across
columns. Their tangent workspace grows with control count rather than horizon.
Individual JVPs remain available for matrix-free analysis. The `jacobian` lane
compares these products, checkpoint adjoints, and end-to-end Jacobian time.

Inverse cases use scaled Gauss-Newton with backtracking, a physical control-norm
constraint, and up to three starts. A converged exact-recovery loss below
`1e-14` ends further starts. Noise-free synthetic recovery uses an
unregularized objective. The analysis solver also supports Gaussian priors for
regularized inverse problems. Reports retain convergence and observable
combinations.
Perturbation cases restore feasibility before minimizing control cost and retain
stationarity, complementarity, and failed searches. A failed bounded search does
not certify infeasibility. Observation design accepts correlated errors and
measurement costs through its analysis functions and checks a nonlinear ensemble
against future transport.

The guarded M1 runner adds a process-tree memory limit and a system memory
reserve. Large global cases release alternate tangent/adjoint executables when
switching products. A persistent JAX compilation cache can reduce recompilation
time across processes. These runs remain opt-in and use one compiled timestep.

```sh
python -m benchmarks.ad_demos.m1 --lane matrix --setup global_4deg \
  --mode acceptance --spinup-steps 360 --neutral-policy nonstable \
  --timeout 43200 --reserve-mib 1200 --output /tmp/ad-m1-global
python -m benchmarks.ad_demos.m1 --lane statistics --output /tmp/ad-m1-statistics
python -m benchmarks.ad_demos.m1 --lane reference --output /tmp/ad-m1-reference
python -m benchmarks.ad_demos.m1 --lane ocean --setup global_4deg \
  --spinup-steps 360 --neutral-policy nonstable --output /tmp/ad-m1-ocean
```

The statistics lane tests an understood stable system and an expanding chaotic
map, including an omitted unstable response contribution. The
[full-response reference benchmark](../../doc/design/chaotic-response-feasibility.md)
also checks nonzero density responses against analytic formulas and independent
forward ensembles. It does not select an
ocean statistical estimator. The reference lane starts conservative tracer
projection from an independently refined basin. Its rollout discrepancy includes
state divergence and needs matched-state process tendencies before closure
training. JSON reports under `benchmarks/results/` are ignored by Git.

## M2 adjusted responses and closures

The adjusted-response methods solve a full prognostic residual and its implicit
sensitivities using per-step products and checkpoint adjoints. The closure
augments implicit vertical tracer diffusion with carried weights. Independent
refined runs provide matched-state vertical process corrections and rollout
targets. Reference generation retains the coarse physical boundary faces and
saves coarse/fine coordinates and widths for independent alignment checks.
The closure program rejects unresolved alignment before fitting.
The [M2 report](../../doc/design/optimization-m2.md) records verification
status and physical scope.

Eligible CPU cycle segments use shared eight-step compiled pullbacks and
outer checkpoints every thirty-two steps. Eligibility requires a length
divisible by eight and enough RAM slots for the stored carries plus eight
carry-sized reverse-tape slots. Other segments retain binomial replay.
Checkpoint statistics record the selected method and storage bound; other AD
activations, cotangents, and executables consume additional memory.

The forced `adjusted_basin` configuration has an 8 × 10 × 4 Cartesian grid,
nonlinear equation of state, neutral/skew mixing, tracer restoring, and momentum
damping. `study` mode runs the scientific windows on this alternative
configuration; global acceptance keeps its stock-grid requirement.

```sh
python -m benchmarks.ad_demos.m2 --setup adjusted_basin --physics fixed \
  --neutral-policy nonstable --output /tmp/ad-m2-basin
python -m benchmarks.ad_demos.m2 --setup global_4deg --physics default \
  --spinup-steps 360 --neutral-policy nonstable --output /tmp/ad-m2-global
```

The research geometry reference provider compares finite endpoints, equilibrium
fields and matched phases of a stable periodic orbit on independent native
grids. Statistical geometry uses a declared `invariant_periodic` method and
independently initialized forward climates. Native small equilibrium and
short-period seasonal/statistical fixtures verify derivatives and JIT; annual
and global adjusted geometry remain unverified. Global statistical geometry
without a declared method stops before setup.

The fine grid retains physical wet depths and exact spherical comparison areas;
native model budgets retain their original metrics. The scalar grid-design
gradient uses the complete streamed control Jacobian and its explicit transpose.
Native small checkpoint adjoints pass; the global fine-state checkpoint adjoint
exceeds the current host's memory reserve. Full geometry-case acceptance still
requires fitting, derivative, refined-grid and discrete-realization checks.

The recorded local global-grid geometry program completes all 33 checks through
a source-bound staged run. Its retained prefix and fresh grid/depth design are
validated by the [completion report](../results/optimization-continuation/geometry-local-completion-verified.json).
This does not establish the remaining four geometry cases or a fresh acceptance
batch on every current source. Native GPU fixture products also pass staged
primal, tangent, transpose, finite-difference and JIT checks. Host callbacks need
both CUDA and CPU backends available, and numerical work retains the model's
device. Public ordinary and JIT diagnostics also pass a native adjusted GPU
fixture without manual priming. Concrete GPU solves execute outside host
callbacks; traced diagnostics restore the model device. This fixture does not
establish cold implicit AD, annual adjustment or global GPU support.
Global GPU geometry remains unverified.

Stable periodic statistical references can use a supplied `stability_solver`,
with the same native eigenpair checks as `periodic_response`. The provider is
responsible for dominant-spectrum coverage. This allows a verified spectral
calculation to be reused after checking the requested native operator, while
retaining state, sensitivity and independent-forward gates.

### Separate passage preflight and ordinary response

The [grid/passage specifications](../../doc/design/geometry-study-specifications.md)
separate fixed-domain numerical accuracy from physical exchange. A new idealized
two-reservoir passage has a realizable opening below 300 m. Its native NumPy
geometry and ordinary four-hour responses have an
[independent verification](../results/optimization-continuation/passage-native-verification.json).
These are additional study fixtures, not new completed matrix cells.

Use fresh output directories and run the following serially:

```sh
VEROS_BACKEND=numpy OPENBLAS_NUM_THREADS=1 python -m benchmarks.ad_demos.passage_preflight --output /tmp/passage-geometry
VEROS_BACKEND=numpy OPENBLAS_NUM_THREADS=1 python -m benchmarks.ad_demos.passage_forward --output /tmp/passage-forward
VEROS_BACKEND=numpy OPENBLAS_NUM_THREADS=1 python -m benchmarks.ad_demos.passage_rest_diagnosis --output /tmp/passage-rest
```

The original forward program retains its failed stratified-rest check. The
diagnosis distinguishes prescribed mixing of a nonstationary profile from an
exact zero-flux rest state. Read the result status rather than treating process
completion as scientific acceptance. Geometry AD, refined forward comparisons,
moving-domain remaps and equivalent realizations remain prerequisites for design.


### Additional formulation prerequisites

`passage_pressure.py` supplies experimental shared-face hydrostatic quadrature
for linear-EOS physical cell averages. The separately archived native study
passes rest and derivative/finite-change checks but retains failed transport
refinement. It does not replace the established pressure/enthalpy energy path.
`energy_limited_column.py` supplies a finite-reservoir two-layer mixing experiment
with actual flux limits, explicit background work and independent physical-energy
checks. It is not a native global TKE replacement. These are research helpers,
not additional registered matrix cells. The
[goal ledger](../../doc/design/optimization-goal-ledger.md) and
[completion gates](../../doc/design/optimization-completion-gates.md) link their
current evidence and remaining native/physical requirements.
