Running compiled simulations
============================

A compiled timestep groups forcing, physics, state updates, and supported
diagnostic calculations into one JAX program. From Python, you can apply
JAX transformations such as ``jax.grad`` to functions that use this timestep.
You can also drive the timestep with inputs that change during a run, such
as a prescribed diffusivity schedule. Setup and file output run on the host.

Compiled execution supports CPU, GPU, and distributed MPI runs with JAX or
PETSc pressure solvers.

Running a simulation
--------------------

Use ``--compilation`` on the command line or ``compilation=`` in
``simulation.run()``. Veros reports the execution path it selects.

* ``auto`` (the default) uses compiled timesteps for compatible JAX setups
  and falls back to ordinary execution otherwise.
* ``kernel`` uses JIT-compiled JAX kernels and lets Python orchestrate each
  timestep.
* ``timestep`` requires whole-timestep compilation and raises an error if the
  setup is incompatible.

The ``kernel`` and ``timestep`` modes require the JAX backend.

To run a fixed number of timesteps with diagnostics, restarts, and progress,
call ``simulation.run_compiled(n_steps=24)`` after setup. Without ``n_steps``,
the driver uses ``settings.runlen``, rounded up to a whole timestep. Results are
installed into ``simulation.state`` after each step. Numerical failures raise
on the host, and the driver writes a final restart when execution stops.

To require compiled execution from the command line::

    veros run acc_basic.py --backend jax --compilation timestep

The first timestep's reported duration includes compilation. Subsequent timers
measure synchronized numerical steps, input preparation, diagnostics, and I/O.
Use ordinary execution for timings of individual numerical routines.

Run across MPI ranks
--------------------

Compiled MPI runs require mpi4jax 1.0.0 or later. Install the MPI dependencies
from a Veros checkout::

    python -m pip install -e '.[jax-mpi]'

Run a model on a 2 by 2 process grid::

    mpiexec -n 4 veros run acc_basic.py --backend jax --device cpu \
        --num-proc 2 2 --compilation timestep

The default linear solver setting, ``best``, selects PETSc for distributed
compiled runs when available and uses replicated JAX solves otherwise.
Set ``VEROS_LINEAR_SOLVER=petsc`` to select PETSc explicitly or
``VEROS_LINEAR_SOLVER=scipy_jax`` to select the JAX solver, which assembles
and solves the full pressure system on every rank. In Python, set
``runtime_settings.linear_solver`` before setup.

All ranks must use the same timestep count, parameter names, and integration
options. Custom timestep routines such as ``set_forcing`` and
``after_timestep`` receive rank-local model arrays during compiled execution.
See :ref:`compiled-custom-hooks` for the routine and plugin requirements.
Parallel file output requires MPI-enabled HDF5.

JAX runs PETSc solves in host callbacks that can call MPI from worker threads.
Veros raises an error when preparing the compiled PETSc solver if MPI provides
less than ``MPI_THREAD_MULTIPLE``. PETSc callbacks use CPU vectors, including
for GPU runs.

.. _prepared-integration:

Advance a model from Python
---------------------------

Prepare a timestep and advance the model in memory::

    from veros import runtime_settings
    runtime_settings.backend = "jax"

    from veros.setups.acc_basic import ACCBasicSetup
    configuration = dict(nx=16, ny=16, nz=15, dt_mom=600, dt_tracer=600)
    simulation = ACCBasicSetup(override=configuration)
    simulation.setup()
    prepared = simulation.prepare_integrator(record_diagnostics=("averages",))
    initial = prepared.pack(simulation.state)
    final, records = prepared.advance(initial, n_steps=24)
    prepared.check_status(final)

``IntegrationState`` carries model variables, diagnostic accumulators, and the
first numerical failure. ``step(carry)`` returns one timestep and event records.
``advance`` composes the same compiled timestep in a Python loop. Its records
have a leading timestep axis and a ``valid`` mask for diagnostic output events.
``final_only=True`` returns only the last timestep's records. Failed trajectories
freeze after their first failure.

Packing, installation, and output are host operations. Call
``prepared.install(final)`` to update the model state and
``prepared.write_records(records)`` to write diagnostic output.

Explicit forcing inputs
-----------------------

``prepared.step`` accepts a ``step_inputs`` mapping of forcing names to arrays.
``prepared.advance`` accepts a sequence containing one mapping per timestep::

    import jax.numpy as jnp

    forcing = jnp.full_like(initial.variables.forc_temp_surface, 0.01)
    final, records = prepared.advance(
        initial,
        n_steps=2,
        step_inputs=[{"forc_temp_surface": forcing}] * 2,
    )

Inputs replace forcing values after the setup's native forcing hook. Each array
must match the prepared variable's full shape, including horizontal halos, and
is converted to its dtype. Accepted names are ``surface_taux``, ``surface_tauy``,
``forc_temp_surface``, ``forc_salt_surface``, ``forc_tke_surface``,
``forc_iw_surface``, ``forc_iw_bottom``, ``temp_source``, and ``salt_source``.
The corresponding variable must be active in the configured model.

``simulation.run_compiled(step_inputs=...)`` also accepts an iterator. Its
provider runs on the host before each timestep and must yield exactly one
mapping per timestep. Prepare forcing values outside numerical hooks when they
require file reads or other host operations.

.. _runtime-physical-parameters:

Runtime physical parameters
---------------------------

Pass scalar floating setting overrides through ``parameters=``. Use ``step``
to supply values for one timestep or ``advance`` to apply the same values
throughout a segment. Kernels and hooks read the effective values through
``state.settings``. Supply overrides again on each continuation call. Changing
values reuses the compiled step when the names and normalized dtypes match.

For example, disable TKE and increase the prescribed background tracer
diffusivity ``kappaH_0`` after two hours of model time::

    settings = {
        **configuration,
        "identifier": "acc_runtime_mixing",
        "enable_tke": False,
    }
    mixing_simulation = ACCBasicSetup(override=settings)
    mixing_simulation.setup()
    mixing_integrator = mixing_simulation.prepare_integrator(record_diagnostics=())
    mixing_initial = mixing_integrator.pack(mixing_simulation.state)

    carry = mixing_initial
    for _ in range(24):
        diffusivity = 1e-5 if float(carry.variables.time) < 2 * 3600 else 2e-5
        carry, _ = mixing_integrator.step(carry, parameters={"kappaH_0": diffusivity})
    mixing_integrator.check_status(carry)

Overrides reject nonfloating settings, nonscalar values, and settings that
define frozen grid data, reference constants, or schedules: ``pi``, ``radius``,
``degtom``, ``omega``, ``x_origin``, ``y_origin``, ``rho_0``, ``grav``,
``dt_mom``, ``dt_tracer``, ``runlen``, and ``restart_frequency``. Setup and
plugin authors must list additional settings used to prepare cached data in
``prepare_integrator(fixed_parameters=(...))``. Overrides do not rerun setup
or rebuild a fixed pressure operator.

With neutral diffusion enabled, overrides of ``K_iso_0`` or ``iso_slopec``
are checked against the isoneutral stability criterion before stepping.
Call ``check_status`` on the host to report a failed trajectory.

When resuming a prescribed schedule, continue supplying ``parameters=`` to the
prepared integrator. A schedule based on model time picks up from the clock
restored from the restart file.

Restart continuation
--------------------

Use the same setup and point it to the restart file. The file restores the
model state and clock. The setup supplies the run settings, so repeat any
explicit overrides you used for the original run. When writing to the same
directory, give the resumed run a new identifier for its diagnostic files.

An observation taken immediately after a restart read may depend on derived
fields that the restart file omits. For example, meridional heat transport in
the research examples uses the Gent--McWilliams streamfunction ``B1_gm``.
Save the observation or its derived inputs if you need that value at the
restart time.

Command line
++++++++++++

.. code-block:: bash

    veros run acc_basic.py --backend jax --compilation timestep \
        -s restart_input_filename acc_basic_0024.restart.h5 \
        -s identifier acc_continued

Python
++++++

In a new Python session, select the backend before importing the setup.

.. code-block:: python

    from veros import runtime_settings

    runtime_settings.backend = "jax"

    from veros.setups.acc_basic import ACCBasicSetup

    resumed = ACCBasicSetup(
        override=dict(restart_input_filename="acc_basic_0024.restart.h5", identifier="acc_continued")
    )
    resumed.setup()
    resumed.run(compilation="timestep")

.. _compiled-custom-hooks:

Custom hooks and diagnostics
----------------------------

Grid topology, fixed settings, diagnostic schedules, and hooks are captured
when you prepare an integrator. Prepare again after changing them. Changing
model arrays of the same shapes and dtypes reuses the compiled step.

Numerical hooks and plugin entrypoints must declare
``@veros_routine(supports_compilation=True)``. This promises JAX operations
without host side effects during a timestep. Diagnostics used inside pure
numerical execution must provide sampling and ``finalize`` methods. All built-in
diagnostics support this contract.
Configure output variables before setup and frequencies before preparation.

Legacy diagnostics can declare ``observes_model = True`` to run their existing
``diagnose`` and ``output`` methods on the host during compiled execution. They
may update their own accumulators and write output, but must preserve model
variables and settings. Sampling schedules and rotating time indices match
ordinary execution.

A subclass overriding a compiled diagnostic's ``output()`` must declare its own
``supports_compilation = True`` contract and provide equivalent behavior through
``finalize`` and ``write_finalized``. Otherwise automatic selection uses ordinary
execution to preserve the overridden method.

See :doc:`differentiation` for gradients of a trajectory and
:doc:`/reference/api/integration` for the Python API.
