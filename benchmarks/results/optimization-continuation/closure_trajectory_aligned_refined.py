from pathlib import Path
from benchmarks.ad_demos.__main__ import worker

output = Path('benchmarks/results/optimization-continuation/closure-trajectory-aligned-refined/result.json')
assert not output.exists(), 'Preserve earlier evidence'
worker('closure_trajectory', dict(setup='adjusted_basin', mode='study', physics='fixed', device='cpu', steps=None,
                                 spinup_steps=0, neutral_policy='nonstable', ram_checkpoints=64, disk_checkpoints=0), output)
