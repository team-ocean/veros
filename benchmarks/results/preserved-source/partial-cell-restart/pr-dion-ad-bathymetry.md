#### Relevant issue or PR

Follow-up to [#882](https://github.com/team-ocean/veros/pull/882).

#### Description of changes

Preserve partial-cell geometry when reading an HDF5 restart. The reader used to convert saved tracer-cell fractions to depths and back, which could change their last bits and introduce drift in a resumed calculation. Rebuild the face fractions and column metrics directly from the saved fractions. Existing restart files work with the same API and schema. The tutorial now explains that an observation taken immediately after a read can still require derived fields omitted from the restart. The reader also checks the configured wet-cell indices against the saved fractions before installing model fields.

#### Testing done

- The basin regression now requires exact equality for all eight geometry arrays after the standard write and read. Three focused JAX CPU tests passed on the current #882 head plus this change.
- Five focused JAX CPU cases on the #882 review branch cover matching and mismatched wet-cell indices, periodic boundaries, and exact geometry readback. The mismatch check also works on files without vertical-width metadata.
- Twenty-five JAX CPU tests passed on the combined research checkout, covering partial-cell operators, adjustment coordinates, closed-water events, and ordinary restart continuation.
- The original global 4° HDF5 checkpoint restores all eight geometry arrays exactly. All 137 model fields match the full-carry reference after ten CUDA steps. The HDF5 file carries the same subset of model fields as before.
