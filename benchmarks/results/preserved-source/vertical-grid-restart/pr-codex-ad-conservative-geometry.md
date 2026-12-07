#### Relevant issue or PR

Follow-up to [#889](https://github.com/team-ocean/veros/pull/889).

#### Description of changes

Reject a restart whose saved layer widths differ from the active vertical grid. Restoring remapped tracer arrays onto the wrong same-shaped grid can silently change their inventories. In the regression basin, reading those arrays onto the original widths lost 0.179% of the temperature inventory in every history slot.

New files record their layer widths in an HDF5 file attribute. The reader checks the attribute before loading model fields. Legacy files without the attribute still use the grid supplied by setup.

#### Testing done

- On the #889 head plus the patch, the JAX CPU regression checks mismatch rejection before modifying state, exact readback on the matching grid, and legacy compatibility. The existing vertical-grid operator, derivative, and replay test also passes.
- Three focused JAX CPU tests and the NumPy ordinary restart test pass in the combined checkout.
- The updated tutorial section parses with Docutils. The validation here used serial HDF5.
