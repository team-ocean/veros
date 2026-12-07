"""Record isolated geometry-dependent pressure solver derivative checks."""

from test_record import run

run("benchmarks/results/optimization-continuation/geometry-pressure-coefficient-tests.json",
    ["test/scipy_jax_residual_test.py", "--backend", "jax", "-v", "-s"])
