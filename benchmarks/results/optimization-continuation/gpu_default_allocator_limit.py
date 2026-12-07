"""Record a fresh default allocator limit without an ocean integration."""

from pathlib import Path
import hashlib
import json
import os

os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")
assert "XLA_PYTHON_CLIENT_MEM_FRACTION" not in os.environ
import jax
import jax.numpy as jnp

value = jnp.zeros(1)
value.block_until_ready()
device = jax.devices("gpu")[0]
output = Path(__file__).resolve().parent / "gpu-default-allocator-limit.json"
assert not output.exists()
output.write_text(json.dumps(dict(status="measured", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), device=str(device), jax_version=jax.__version__, allocator_statistics=device.memory_stats(), new_ocean_steps=0, scope="Fresh process with preallocation disabled and no explicit memory fraction. This measures the current default allocator budget, not the exact earlier failed process or physical VRAM capacity."),indent=2)+"\n")
