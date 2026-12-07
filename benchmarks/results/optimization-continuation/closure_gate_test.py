from test_record import run
run('benchmarks/results/optimization-continuation/closure-gate-test.json',['test/tracer_closure_test.py::test_unresolved_fitted_closure_stops_before_refined_transfer','--backend','jax','-v','-s'])
