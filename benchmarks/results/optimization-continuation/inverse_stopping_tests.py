from test_record import run
run('benchmarks/results/optimization-continuation/inverse-stopping-tests.json',['test/ad_finite_test.py','--backend','jax','-v','-s'])
