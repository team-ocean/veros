"""Exact default-convention comparison with the saved public implementation."""
from pathlib import Path
import json,sys,importlib.util
import numpy as np
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.prepared_column_events import integrate
jax.config.update('jax_enable_x64',True)
legacy_path=Path(sys.argv[1]);spec=importlib.util.spec_from_file_location('native_history_before',legacy_path);legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
reference=json.loads(Path('test/reference_data/prepared_column_events.json').read_text());args=tuple(jnp.asarray(v,dtype=jnp.float64) for v in reference['inputs'].values());old=jax.jit(legacy.integrate);new=jax.jit(integrate)
for beta in (0.,-.001):
    changed=list(args);changed[6]=args[6]*jnp.exp(beta);a=old(*changed);b=new(*changed);jax.block_until_ready((a,b));assert a.keys()==b.keys();assert all(np.array_equal(np.asarray(a[k]),np.asarray(b[k])) for k in a), beta
print(json.dumps(dict(default_native_outputs_bitwise_preserved=True,original_inputs_and_negative_trial=2)))
