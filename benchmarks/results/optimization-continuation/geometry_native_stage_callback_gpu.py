"""Compare checkpoint, visible-primal and host pullbacks on one native timestep."""
from pathlib import Path
import gc
import hashlib
import importlib.metadata
import json
import os
import time
import traceback
import zipfile
root = Path(__file__).resolve().parent
parent_path = root / 'geometry-inverse-transpose-localization-gpu/result.json'
parent = json.loads(parent_path.read_text())
assert parent['status'] == 'measured'
for name, version in parent['provenance']['versions'].items():
    assert importlib.metadata.version(name) == version, name
for name, digest in parent['provenance']['native_extensions'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
for asset in parent['provenance']['assets'].values():
    if asset.get('present'):
        with Path(asset['path']).open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == asset['sha256']
for name, digest in parent['provenance']['source_sha256'].items():
    if not name.endswith('/triage.py'):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
os.environ['XLA_FLAGS'] = parent['config']['xla_flags']
os.environ.update(JAX_PLATFORMS='cuda,cpu', XLA_PYTHON_CLIENT_PREALLOCATE='false', XLA_PYTHON_CLIENT_MEM_FRACTION='0.90', JAX_COMPILATION_CACHE_DIR='.cache/optimization-debug/resume/jax-gpu')
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.checkpointing import CheckpointedIntegrator
directory = root / 'geometry-native-stage-callback-gpu'
assert not directory.exists()
directory.mkdir()
output = directory / 'result.json'
config = dict(parent['config'], artifact_directory=str(directory))
started = time.perf_counter()
report = dict(status='running', config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()), provenance=collect(config, source_directory=directory / 'sources'), modes=[], completed_case=False, scope='Stream native physics-stage dynamic values and tangents through callbacks. Each observation wrapper delegates its JVP to JAX on the unchanged native routine and retains the original public/private timestep output signature. Require all 124 final floating primal and tangent fields to match the saved native references bitwise before using any snapshots. No reverse or complete case is accepted.')

def save():
    report['seconds'] = time.perf_counter() - started
    write_result(output, report)

def restore(path, prefix, template, prepared):
    zero = jax.tree.map(lambda leaf: jnp.zeros_like(leaf) if np.issubdtype(leaf.dtype, np.floating) else np.zeros(leaf.shape, dtype=jax.dtypes.float0), template)
    with np.load(path) as arrays:
        fields = {name[len(prefix):]: jnp.asarray(arrays[name]) for name in arrays.files if name.startswith(prefix)}
    return prepared.replace_variables(zero, **fields)

def dot(left, right):
    terms = [np.sum(np.asarray(value, dtype=np.longdouble) * np.asarray(getattr(right.variables, name), dtype=np.longdouble), dtype=np.longdouble) for name, value in left.variables.items() if value.dtype != jax.dtypes.float0]
    return float(np.sum(np.array(terms, dtype=np.longdouble), dtype=np.longdouble))

def compare(actual, expected):
    return [dict(field=name, bitwise_equal=bool(np.array_equal(value, getattr(expected.variables, name))), maximum_relative_error=float(np.max(abs(np.asarray(value) - np.asarray(getattr(expected.variables, name))))) / max(1, float(np.max(abs(np.asarray(getattr(expected.variables, name))))))) for name, value in actual.variables.items() if np.issubdtype(value.dtype, np.floating)]

def save_gradient(path, gradient):
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, value in gradient.variables.items():
            if value.dtype != jax.dtypes.float0:
                with archive.open(name + '.npy', 'w', force_zip64=True) as stream:
                    np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
save()
try:
    ocean = ResearchOcean(config, CASES['geometry_trajectory'])
    initial, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    frame = next((row for row in parent['tangents'] if row['boundary'] == 0))['arrays']
    window = next((row for row in parent['windows'] if row['start'] == 0))['arrays']
    for reference in (frame, window):
        assert hashlib.sha256(Path(reference['path']).read_bytes()).hexdigest() == reference['sha256']
    with np.load(frame['path']) as data:
        assert all((np.array_equal(value, data['value_' + name]) for name, value in initial.variables.items() if np.issubdtype(value.dtype, np.floating)))
    tangent = restore(frame['path'], 'tangent_', initial, ocean.prepared)
    seed = restore(window['path'], 'terminal_', initial, ocean.prepared)
    dp = jax.tree.map(jnp.zeros_like, parameters)
    import ctypes
    from veros.core import momentum, thermodynamics
    prepared = ocean.prepared
    excluded_snapshots = {'sss_clim', 'sst_clim', 'qnec', 'qnet', 'taux', 'tauy', 'research_heat_mean', 'research_heat_seasonal', 'research_wind_mean', 'research_wind_seasonal', 'research_salt_mean', 'research_salt_seasonal', 'research_closure_scale', 'research_closure_state'}
    snapshot_names = tuple((name for name in initial.variables.fields() if ocean.sim.state.var_meta[name].time_dependent and name not in excluded_snapshots))
    report['snapshot_fields'] = list(snapshot_names)
    report['omitted_snapshot_fields'] = [name for name in initial.variables.fields() if name not in snapshot_names]
    report['stages'] = []

    def record_stage(label, values, directions):
        path = directory / (label + '.npz')
        assert not path.exists()
        with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for prefix, fields in (('value', values), ('tangent', directions)):
                for name, value in fields.items():
                    with archive.open(prefix + '_' + name + '.npy', 'w', force_zip64=True) as stream:
                        np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
        report['stages'].append(dict(stage=label, arrays=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
        save()

    def observe_stage(original, label):

        def raw(variables, settings, solver_ok):
            local = prepared._make_state(variables)
            local._settings = settings
            local._solver_residual_ok = solver_ok
            with local.variables.unlock():
                original(local)
            return (local.variables, jnp.asarray(local._solver_residual_ok))

        @jax.custom_jvp
        def observed(variables, settings, solver_ok):
            return raw(variables, settings, solver_ok)

        @observed.defjvp
        def observed_jvp(primals, directions):
            output, product = jax.jvp(raw, primals, directions)
            values = {name: getattr(output[0], name) for name in snapshot_names}
            tangents = {name: getattr(product[0], name) for name in snapshot_names if getattr(product[0], name).dtype != jax.dtypes.float0}
            jax.debug.callback(lambda values, directions: record_stage(label, values, directions), values, tangents, ordered=True)
            return (output, product)

        def wrapper(state):
            variables, solver_ok = observed(state.variables, state.settings, jnp.asarray(state._solver_residual_ok))
            state.variables.update(variables)
            state._solver_residual_ok = solver_ok
        return wrapper
    momentum.momentum = observe_stage(momentum.momentum, 'momentum')
    thermodynamics.thermodynamics = observe_stage(thermodynamics.thermodynamics, 'thermodynamics')
    momentum.vertical_velocity = observe_stage(momentum.vertical_velocity, 'vertical_velocity')
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    report['phase'] = 'observed_native_jvp'
    save()
    step = lambda carry, params: prepared.step(carry, parameters=params)[0]
    primal, product = jax.jit(lambda carry, params, dc, dp: jax.jvp(step, (carry, params), (dc, dp)))(initial, parameters, tangent, dp)
    jax.block_until_ready((primal, product))
    jax.effects_barrier()
    prepared.check_status(primal)
    assert [row['stage'] for row in report['stages']] == ['momentum', 'thermodynamics', 'vertical_velocity']
    primal_path = root / 'geometry-native-pressure-capture-gpu/result.json'
    primal_reference = json.loads(primal_path.read_text())
    assert primal_reference['status'] == 'measured' and primal_reference['parent']['sha256'] == hashlib.sha256(parent_path.read_bytes()).hexdigest()
    primal_hashes = {item['field']: item['ordinary_sha256'] for item in primal_reference['endpoint_comparisons']}
    jvp_path = root / 'geometry-native-step-jvp-primal-gpu/result.json'
    jvp_reference = json.loads(jvp_path.read_text())
    assert jvp_reference['status'] == 'measured' and jvp_reference['parent']['sha256'] == hashlib.sha256(parent_path.read_bytes()).hexdigest()
    assert hashlib.sha256(Path(jvp_reference['tangent']['path']).read_bytes()).hexdigest() == jvp_reference['tangent']['sha256']
    report['primal_reference'] = dict(path=str(primal_path), sha256=hashlib.sha256(primal_path.read_bytes()).hexdigest())
    report['jvp_reference'] = dict(path=str(jvp_path), sha256=hashlib.sha256(jvp_path.read_bytes()).hexdigest())
    report['final_primal_comparisons'] = [dict(field=name, bitwise_equal=hashlib.sha256(np.asarray(value).tobytes()).hexdigest() == primal_hashes[name]) for name, value in primal.variables.items() if np.issubdtype(value.dtype, np.floating)]
    with np.load(jvp_reference['tangent']['path']) as data:
        report['final_tangent_comparisons'] = [dict(field=name, bitwise_equal=bool(np.array_equal(value, data[name]))) for name, value in product.variables.items() if value.dtype != jax.dtypes.float0]
    report['primal_bitwise_equal'] = all((row['bitwise_equal'] for row in report['final_primal_comparisons']))
    report['tangent_bitwise_equal'] = all((row['bitwise_equal'] for row in report['final_tangent_comparisons']))
    report.update(status='measured', phase='complete', new_ocean_steps=1, matched_native_products=report['primal_bitwise_equal'] and report['tangent_bitwise_equal'])
    save()
except Exception:
    report.update(status='error', error=traceback.format_exc())
    save()
    raise
