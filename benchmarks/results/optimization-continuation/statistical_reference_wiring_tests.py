from test_record import run
run('benchmarks/results/optimization-continuation/statistical-reference-wiring-tests.json',['test/tracer_closure_test.py','--backend','jax','-v','-s'])
