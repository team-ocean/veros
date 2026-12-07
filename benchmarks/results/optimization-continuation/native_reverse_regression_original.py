"""Record the full native regression on the original numerical sources."""
import os
from pathlib import Path
os.environ['XLA_FLAGS'] = '--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1'
os.environ.update(JAX_PLATFORMS='cuda,cpu', XLA_PYTHON_CLIENT_PREALLOCATE='false')
from benchmarks.ad_demos.native_reverse_regression import run
output = Path(__file__).resolve().parent / 'native-reverse-regression-original/result.json'
assert not output.exists()
report = run(output)
print(report['status'], report['samples'], flush=True)
assert report['status'] == 'failed', 'The negative control must reproduce the original discrepancy'
