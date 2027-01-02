Compiled integration
====================

See :doc:`/tutorial/compiled-integration` for forward runs and
:doc:`/tutorial/differentiation` for gradient examples.

.. autoclass:: veros.integration.PreparedIntegrator
   :members:

.. autoclass:: veros.integration.IntegrationState

.. autoclass:: veros.integration.DiagnosticRecord

.. autofunction:: veros.integration.run_compiled

Host-managed adjoint checkpoints
--------------------------------

.. autoclass:: veros.checkpointing.CheckpointedIntegrator
   :members:

.. autoclass:: veros.checkpointing.CheckpointedResult

.. autoclass:: veros.checkpointing.CheckpointStore
   :members:

.. autoclass:: veros.checkpointing.BinomialSchedule
   :members:

.. autoclass:: veros.checkpointing.PeriodicDiskSchedule
   :members:

.. autoclass:: veros.checkpointing.CheckpointAction

.. autofunction:: veros.checkpointing.validate_schedule
