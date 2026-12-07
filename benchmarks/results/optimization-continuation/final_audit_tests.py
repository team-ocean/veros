from test_record import run
run('benchmarks/results/optimization-continuation/final-audit-tests.json',['test/ad_triage_test.py','test/ad_feasibility_test.py','--backend','jax','-v','-s'])
