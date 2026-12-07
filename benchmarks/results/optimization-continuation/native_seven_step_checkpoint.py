from test_record import run
run('benchmarks/results/optimization-continuation/native-seven-step-checkpoint.json',['test/ocean_adjustment_test.py::test_native_cycle_checkpoint_budget_preserves_transpose[7]','test/ad_triage_test.py','--backend','jax','-v','-s'])
