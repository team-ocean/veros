Differentiating a simulation
============================

Use JAX to compute how a trajectory objective responds to initial conditions,
forcing, or physical coefficients. Start with ``prepared`` and ``initial`` from
:ref:`prepared-integration`.

Initial state and forcing
-------------------------

In the ACC basic setup, scale the restoring target ``t_star`` and
differentiate the final temperature sum::

    import jax

    def objective(scale):
        carry = prepared.replace_variables(
            initial, t_star=scale * initial.variables.t_star
        )
        final, records = prepared.advance(carry, n_steps=24)
        return final.variables.temp[..., final.variables.tau].sum()

    sensitivity = jax.grad(objective)(1.0)

You can also differentiate with respect to forcing arrays supplied through
``step_inputs``. Build the arrays inside the objective to connect them to
their inputs.

Physical coefficients
---------------------

Use the TKE-disabled setup from :ref:`runtime-physical-parameters` to
differentiate with respect to the background tracer diffusivity::

    import jax
    import jax.numpy as jnp

    def loss(diffusivity):
        final, _ = mixing_integrator.advance(
            mixing_initial,
            n_steps=24,
            parameters={"kappaH_0": diffusivity},
            final_only=True,
        )
        vs = final.variables
        return jnp.sum(vs.temp[2:-2, 2:-2, :, vs.tau] ** 2)

    sensitivity = jax.grad(loss)(mixing_simulation.state.settings.kappaH_0)

Every step in the example uses the same diffusivity. To differentiate
parameters of a time-varying schedule, call ``step`` inside the objective
and compute each coefficient with JAX operations.

Diagnostic objectives and memory
--------------------------------

Objectives based on diagnostic records should use the records' ``valid``
masks and diagnostics that provide compiled sampling and finalization.
For reverse-mode differentiation, prepare with ``checkpoint=True`` to
recompute timestep intermediates and reduce stored data.

Restart files support forward continuation. A trajectory read from a
restart starts a new computation for automatic differentiation.


Differentiating MPI runs
------------------------

With a compiled MPI integrator, JAX differentiates through halo exchanges,
global sums, and the pressure solve. When you select PETSc, the pressure
derivative uses the operator prepared at setup and runs a transpose solve in
reverse mode.

For example, to find how the global final temperature responds to the same
forcing scale on every rank, sum the local contributions without the horizontal
halo cells. Run the same code on every rank::

    import jax
    from mpi4py import MPI
    from veros import runtime_settings, runtime_state
    from veros.distributed import global_sum
    from veros.routines import tracing_context

    def loss(scale):
        carry = prepared.replace_variables(
            initial, t_star=scale * initial.variables.t_star
        )
        final, _ = prepared.advance(carry, n_steps=24)
        vs = final.variables
        with tracing_context():
            return global_sum(vs.temp[2:-2, 2:-2, :, vs.tau].sum())

    local_grad = jax.jit(
        jax.grad(lambda scale: loss(scale) / runtime_state.proc_num)
    )(1.0)
    gradient = runtime_settings.mpi_comm.allreduce(float(local_grad), op=MPI.SUM)

``global_sum`` returns the same loss on each rank. Differentiating the full
loss on every rank would count that scalar once per rank and multiply the summed
gradient by the number of ranks. Dividing by ``runtime_state.proc_num`` gives
the derivative of one copy of the loss. For a forward-mode directional
derivative, use the unscaled ``loss`` with the same input tangent on every
rank. Each rank receives the global directional derivative.


Disk and RAM checkpoint schedules
---------------------------------

``CheckpointedIntegrator`` computes first-order initial-state and runtime-setting
gradients using a host schedule, compiled forward steps, and one-step pullbacks::

    from pathlib import Path
    from veros.checkpointing import CheckpointedIntegrator, PeriodicDiskSchedule

    def terminal_objective(final):
        vs = final.variables
        return jnp.sum(vs.temp[2:-2, 2:-2, :, vs.tau])

    directory = Path("adjoint-checkpoints")
    directory.mkdir(exist_ok=True)
    driver = CheckpointedIntegrator(prepared, terminal_objective=terminal_objective)
    schedule = PeriodicDiskSchedule(24, disk_interval=4, ram_checkpoints=2)
    result = driver.value_and_grad(
        initial, n_steps=24, schedule=schedule, directory=directory
    )
    forcing_scale_gradient = jnp.sum(
        result.gradient.variables.t_star * initial.variables.t_star
    )

The result contains ``value``, the initial-carry cotangent ``gradient``, ``final``,
``statistics``, and ``parameter_gradient``. Integer and Boolean cotangent leaves
have JAX's ``float0`` dtype. Runtime overrides use the ``parameters`` argument.
Both objectives may accept a ``parameters`` keyword for direct dependence on
settings. If optimization parameters also construct the initial carry, apply
that construction's VJP to ``result.gradient`` and combine it with
``result.parameter_gradient``. Supported inputs and fixed configuration follow the pure API.

For diagnostic losses, pass ``record_objective(records)``. It returns a scalar
contribution per original forward step and receives a singleton leading step
axis, matching ``advance(n_steps=1)``. Numerical diagnostic windows and resets
are replayed across checkpoint intervals. Objective callbacks must be pure.
Replay writes no diagnostic files and leaves the simulation state unchanged.

An iterable ``step_inputs`` supplies external forcing. The driver reads and
records each input once, then uses the recorded arrays during replay. Set
``input_storage="disk"`` to save them under ``directory``. Input-array derivatives
use the pure trajectory API. ``observer(index, carry)`` runs once per original
forward step and is excluded from recomputation.

``BinomialSchedule(n_steps, ram_checkpoints=..., disk_checkpoints=...)`` bounds
slots in both tiers, including the initial checkpoint. Disk holds outer splits
and RAM deeper splits. ``PeriodicDiskSchedule`` stores interval starts on disk
and uses binomial RAM replay inside each interval. Zero RAM slots are supported.
Intervals and action indices count model timesteps.

Stores preserve every carry leaf's shape and explicit dtype. RAM copies live
on the host by default. Pass ``checkpoint_device=jax.devices()[0]`` to keep state
checkpoints on a chosen JAX device. Slot and byte budgets apply to that location.
Forcing inputs retain their ``input_storage`` policy. Disk archives occupy an owned
temporary subdirectory and are
removed on success or a Python exception. Tree metadata stays in the process,
so archives cannot serve as persistent simulation restarts. Use a disk-backed
filesystem when offloading memory, since ``tmpfs`` consumes host RAM.

``max_checkpoint_ram_bytes`` and ``max_input_ram_bytes`` bound stored RAM arrays.
Slot and byte limits exclude live states, adjoints, compiled executables, and
step-local differentiation buffers. Statistics report storage peaks, disk
traffic, original/recomputed/reverse step counts, and available XLA memory
estimates. Reverse steps include their own forward reevaluation in the
recomputation count. Executables are reused across trajectory lengths.

MPI ranks store local states and follow the same schedule. Objectives must
return the same global scalar on each rank, for example through ``global_sum``
inside ``tracing_context()``. The driver divides adjoint seeds across ranks and
sums shared parameter gradients once. ``shared_parameters=()`` selects rank-local
parameters. ``shared_variables`` names replicated initial controls whose
cotangents should be summed. Other initial-state cotangents remain rank-local.
Host validation and storage failures propagate across ranks before the next
numerical operation.

Custom schedules expose ``n_steps``, ``ram_checkpoints``, optional
``disk_checkpoints``, and a repeatable ``actions()`` iterator. Actions are
``advance``, ``save``, ``restore``, ``drop``, ``turn``, and ``reverse``. ``turn``
ends the original forward traversal. Reverse actions consume one timestep in
backward order. ``validate_schedule`` checks ordering, availability, budgets,
and complete release before model execution.

The driver is a host operation that cannot be transformed with ``jax.jit`` or
``jax.grad``. It supports CPU, GPU, and coordinated MPI replay. The pure API's
numerical gradient limitations still apply. ``benchmarks/dynamic_parameters_demo.py``
provides synthetic parameter fitting, derivative checks, and RAM/disk replay.

Adjusted responses and tracer closures
--------------------------------------

``prepared.equilibrium_response(initial, observe=observe)`` solves a phase-zero
fixed point. ``prepared.periodic_response`` instead accepts ``period_steps``
and increasing fractional ``phases`` in ``[0, 1)`` to observe a periodic orbit.
Both use scaled prognostic fields and multistep histories, include adjustment
in their first-order derivatives, and return observations with state, stability,
and sensitivity residuals. They require serial execution and disabled diagnostic
accumulators. Unresolved adjustment raises an error. Converged roots still need
stability checks and independent physical validation.

``prepared.with_tracer_closure(initial, law=law, weights=weights)`` augments
implicit vertical tracer diffusion in compiled timesteps. Declare scalar
``research_closure_scale`` and ``research_closure_state`` variables before
preparing the model. The pure JAX ``law(variables, weights)`` returns a floating
field with the ``kappaH`` shape. Its two weights remain dynamic carried inputs
through differentiation and checkpoint replay. Changing the law requires a
newly prepared integrator. Independent closure-reference data come from a
setup-declared ``build_tracer_reference`` provider.

Adjusted stability solvers
--------------------------

``prepared.equilibrium_response`` and ``prepared.periodic_response`` accept an
optional host ``stability_solver``. Its signature is
``solver(operator, k=...)`` and its result is ``(eigenvalues, eigenvectors)``,
with eigenvectors stored as columns. The supplied operator is the constrained,
scaled state-map Jacobian. Return at least ``k`` largest-modulus eigenpairs;
the provider must establish dominant-spectrum coverage for that actual operator.
Modes nearest a chosen shift alone do not satisfy this requirement.

Every supplied pair receives an independent residual check using the original
operator. Nonfinite arrays and zero eigenvectors are rejected, and unresolved
residuals retain the usual stability gate. Selecting a solver does not change
the physical map, its adjustment, or its implicit sensitivities. Without this
argument, the standard stability solver is used.

Partial-cell bathymetry
-----------------------

Set ``enable_partial_cells=True`` before setup to vary bottom depths within
fixed wet cells. The supported configuration uses serial JAX execution, the
``scipy_jax`` pressure solver, and surface pressure. Constant mixing, TKE, EKE,
energy exchanges, and energy diagnostic records are supported. IDEMIX, TEM
friction, biharmonic mixing/friction, streamfunction mode, and active
overturning diagnostics are rejected. Turbulence support retains the native
scheme's sign limitations and can produce negative energy states.

Tracer and momentum transport, vertical mixing, wind stress, and quadratic
bottom drag use occupied cell thicknesses or open face areas.
Horizontal harmonic friction integrates stress over shared wet faces and
divides its divergence by occupied momentum-cell volumes. Free-slip boundaries
conserve momentum; no-slip wall stresses dissipate kinetic energy. Momentum-source
and drag work use occupied velocity volumes. Energy inventories use native
U/V volumes for kinetic energy and occupied T volumes for enthalpy; diagnostic
work fields retain their nominal W-grid quadrature.
Neutral and skew tracer diffusion use open horizontal faces and occupied
tracer volumes. Their vertical cross and diagonal quadrature terms carry
matching horizontal face fractions to retain the paired tensor structure.
The implicit Redi solve also uses occupied tracer thickness.
Reference vertical difference distances remain fixed. Choose the timestep for
the smallest occupied cells in the admissible geometry range.

Tracer-monitor volumes and vertical CFL estimates also use occupied thicknesses.
Bathymetry controls hold reference vertical levels and difference distances
fixed. Neighboring velocity faces use the smaller occupied thickness of their
adjacent tracer cells. Pressure solves rebuild depth-dependent numerical coefficients so
operator derivatives include changes in geometry.

For a configured partial-cell model, construct candidate geometry inside the
objective::

    import jax
    import jax.numpy as jnp

    prepared = simulation.prepare_integrator(record_diagnostics=())
    initial = prepared.pack(simulation.state)
    lower, upper = prepared.bathymetry_bounds(initial, minimum_fraction=0.1)

    def objective(control):
        depth = lower + (upper - lower) * jax.nn.sigmoid(control)
        candidate = prepared.with_bathymetry(initial, depth)
        final, _ = prepared.advance(candidate, n_steps=24)
        vs = final.variables
        misfit = jnp.mean((vs.psi[2:-2, 2:-2, vs.tau] / 9.81 - observed_ssh) ** 2)
        return jnp.where(final.failure_code == 0, misfit, jnp.nan), final

    (value, final), gradient = jax.value_and_grad(objective, has_aux=True)(control)
    prepared.check_status(final)

Depth arrays contain the interior grid, excluding halos, in positive meters
below the surface. Land depths must be zero. The lower bound preserves at least
``minimum_fraction`` of each wet bottom cell. The upper bound fills that cell
completely. Invalid depths set failure code 4 and freeze the trajectory.
Geometry persists through continuation, installation, restart output, and
adjoint checkpoint replay.
Restart reads require the same reference grid and wet-cell indices. The
partial-cell reader checks the wet-cell indices against the saved fractions
before restoring state.

By default, ``with_bathymetry`` preserves tracer concentrations, velocities,
and tendency histories. Changing volume at fixed concentration changes total
tracer content. Pass ``conserve=("temp", "salt", "momentum")`` to retain column
inventories instead. This policy stretches the original column profile in
relative depth and adjusts its cell averages for the new column volume. It
also remaps tendency histories and rebuilds density and vertical velocity.
It preserves nonnegative cell averages and requires the same wet topology.
Construct other depth-dependent initial profiles or balanced velocities inside
the objective after updating geometry.

New restart files record the vertical layer widths. Set up the matching
vertical grid before reading the file. Older files without this metadata
rely on the setup to supply the matching widths.

``prepared.with_vertical_grid(initial, widths=widths)`` moves fixed-count levels
at fixed wet depth. Widths and their derived staggered spacings must be positive.
Widths must retain the original total depth
and wet-cell indices. The transform conserves temperature, salinity, horizontal
momentum, and their stored tendency histories. It reconstructs density and
vertical velocity from the remapped tracers and momentum. A continuous
quadratic cell reconstruction supports first derivatives where new interfaces
cross old interfaces. Nonnegative cell averages remain nonnegative in exact
arithmetic. Invalid widths set failure code 5 and freeze the trajectory.

Active TKE/EKE and all their advection tendencies retain
their native W-volume inventories. Their densities adjust if moving levels
changes the covered W depth. Lagged vertical dissipation retains its nominal
W work integral, and active energy diffusivities rebuild after remapping.
IDEMIX energy remapping remains unsupported. Setups with volume sources must
declare a ``rebuild_vertical_forcing`` routine with
``supports_compilation=True`` to evaluate prescribed sources on the new grid.
Partial-cell physics retains its other configuration guards.

Bathymetry gradients describe the discretization within fixed bottom indices.
The minimum of neighboring depths is nonsmooth where the shallower side changes.
Use the channel transform below for explicitly declared new wet columns.

``prepared.with_wet_geometry`` opens selected dry columns from a closed
reference carry. Supply ``opening_m`` and an interior boolean ``channel`` mask.
A string channel name requires a compiled ``wet_geometry_channel`` setup hook
that returns that mask. Existing wet columns retain their depths. Each new
column receives the retained domain's volume-weighted tracer and momentum
means, with proportional dilution of the retained fields to conserve total
inventories. Tendency histories follow the same policy. Density, continuity,
masks, and pressure coefficients are rebuilt. This initialization conserves
domain inventories and requires a separate equilibrium adjustment.

Pass ``redistribution="components"`` to pool within each connected basin of
the opened geometry. A disconnected basin outside the opening keeps its
tracer, momentum, and tendency histories. Each new wet component must connect
to retained water from which to draw its inventories. The option uses the
same fixed reference-volume convention as domain pooling.

Every candidate must start from the same closed reference carry. The setup
must declare ``rebuild_wet_forcing`` with ``supports_compilation=True`` so
prescribed fields are defined on newly wet cells. Changing either hook
requires repreparation. Invalid depths, empty dry-column selections, or bottom
fractions below ``minimum_fraction`` set failure code 6. Derivatives apply
inside an admissible bottom-cell interval. Zero opening is the closed forward
endpoint. With ``realized=True``, depth rounds to the nearest whole-layer
interface for independent forward validation. This mode provides a discrete
comparison whose rounded decisions do not supply geometry derivatives.
Partial-cell physics and diagnostic guards remain in force.
Adjusted responses
retain candidate masks and bottom indices in their dynamic inputs. Their pressure
gauge preserves the initial wet-area mean sea level separately in each connected
basin, including connectivity across cyclic boundaries. A changed connection can
change this constraint; geometry derivatives still apply within the declared
admissible interval.

For a host-managed adjoint, retain the bathymetry construction's VJP when
building the initial candidate::

    candidate, pullback = jax.vjp(
        lambda depth: prepared.with_bathymetry(initial, depth), depth
    )

After checkpoint replay, ``pullback(result.gradient)[0]`` returns the
depth-control gradient.


Optional turbulence and neutral-slope policies
----------------------------------------------

``enable_tke_positive_diffusion=True`` selects implicit positive-part TKE
diffusion and damping, a nonnegative surface-energy constraint, and continuous
global allocation of numerical work. It is disabled by default. Interior stored
energy can remain negative after forcing and advection. PyOM transfer rejects
this option because the Fortran model does not implement these equations.

``enable_neutral_nonstable_zero_slope=True`` sets neutral slopes to zero at
nonstable and surface quadrature stencils. Stable stencils retain their
original formula. This option is disabled by default and requires independent
validation for each physical configuration.


Periodic invariant statistics
-----------------------------

``prepared.statistical_response`` supports the explicitly selected
``method="invariant_periodic"``. Supply ``period_steps``, ``sample_stride``,
``thresholds``, and the independent forward experiment's ``window_steps``,
``burnin_steps``, ``n_windows``, and ``seed``. The provider adjusts a periodic
orbit and returns means, variances, and smooth exceedance frequencies in
``observations``. Their derivatives include the orbit's adjustment.

The sampled discrete orbit's phases are evaluated as a complete finite
population, so its Monte Carlo standard error is zero. Root and derivative
tolerances, phase sampling, and physical model uncertainty remain separate
limitations. Diagnostic calls retain state, stability, and sensitivity checks;
an unstable or unresolved orbit returns nonfinite statistics. Independent
forward integration is still required to validate the chosen physical scope.
This method provides no chaotic invariant-response estimator.
