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

Halo exchanges and collectives support forward and reverse differentiation.
PETSc derivatives use the fixed pressure operator and its separately prepared
transpose.

Global diagnostic values are replicated across ranks. Seed a replicated scalar
objective once by differentiating ``loss / runtime_state.proc_num`` on each
rank. Sum the local sensitivities to obtain the gradient for a shared
parameter. Identical forward tangents on each rank give the shared
directional derivative directly.
