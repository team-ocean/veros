"""Record compiled pressure coefficient checks independently of older tests."""

from test_record import run

run("benchmarks/results/optimization-continuation/geometry-pressure-coefficient-compiled-tests.json",
    ["test/scipy_jax_residual_test.py", "--backend", "jax", "-k", "geometry_coefficients", "-v", "-s"])
