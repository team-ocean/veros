from pathlib import Path
from benchmarks.ad_demos.__main__ import worker

output = Path("benchmarks/results/optimization-continuation/geometry-local-current/result.json")
assert not output.exists(), "Preserve earlier evidence"
worker("geometry_local", dict(setup="global_4deg", mode="study", physics="default", device="cpu", steps=1,
                              spinup_steps=0, neutral_policy="nonstable", ram_checkpoints=4, disk_checkpoints=0), output)
