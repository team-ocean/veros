from test_record import run
run('benchmarks/results/optimization-continuation/native-one-step-checkpoint-retry.json',['test/ocean_adjustment_test.py::test_native_cycle_checkpoint_budget_preserves_transpose[1]','--backend','jax','-v','-s'])
