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
