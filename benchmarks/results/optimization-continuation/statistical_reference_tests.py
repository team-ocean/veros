from test_record import run
run('benchmarks/results/optimization-continuation/statistical-reference-tests.json',['test/statistical_reference_test.py','--backend','jax','-v','-s'])
