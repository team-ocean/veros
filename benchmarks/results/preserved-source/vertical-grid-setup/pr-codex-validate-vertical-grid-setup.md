# Reject invalid vertical spacing during setup

Strictly positive layer widths can produce negative tracer-center spacing on the staggered grid. For example, splitting one 25 m layer into 20 m and 5 m layers can make the spacing above it alternate between −5 m and 55 m. Vertical diffusion then uses those invalid distances, and the run can still produce plausible transport diagnostics.

Reject nonfinite or nonpositive `dzw` during grid setup, before initialization uses the derived metrics. The error identifies the layer widths to inspect. This applies the same spacing criterion already used when changing the grid on a prepared carry.

## Validation

- The exact split-layer regression is rejected. Uniform 5 m and valid nonuniform grids still initialize.
- Serial NumPy passed four focused tests, including the ACC Basic setup. Serial JAX CPU passed 19 focused setup, nested-grid reference and bathymetry tests.
