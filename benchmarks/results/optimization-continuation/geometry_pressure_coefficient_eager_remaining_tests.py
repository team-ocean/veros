"""Verify the remaining pressure coefficient scales after the recorded cap stop."""

import os
from test_record import run

os.environ["JAX_DISABLE_JIT"] = "true"
run("benchmarks/results/optimization-continuation/geometry-pressure-coefficient-eager-remaining-tests.json",
    ["test/scipy_jax_residual_test.py::test_geometry_coefficients_and_boundary_pullback[100000000.0]",
     "test/scipy_jax_residual_test.py::test_geometry_coefficients_and_boundary_pullback[1e-100]",
     "--backend", "jax", "-v", "-s"])
