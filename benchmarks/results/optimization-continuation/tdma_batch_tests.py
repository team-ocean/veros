from test_record import run
run('benchmarks/results/optimization-continuation/tdma-batch-tests.json',['test/tdma_ad_test.py','test/ad_matrix_test.py','--backend','jax','-v','-s'])
