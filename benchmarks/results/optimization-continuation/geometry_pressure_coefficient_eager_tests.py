"""Check pressure coefficient derivatives without outer JIT compilation."""

import os
from test_record import run

os.environ["JAX_DISABLE_JIT"] = "true"
run("benchmarks/results/optimization-continuation/geometry-pressure-coefficient-eager-tests.json",
    ["test/scipy_jax_residual_test.py", "--backend", "jax", "-k", "geometry_coefficients", "-v", "-s"])
