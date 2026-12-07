"""Validate native primal and tangent parity without per-step rematerialization."""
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
directory = root / 'geometry-native-step-no-remat-jvp-gpu'
assert not directory.exists()
directory.mkdir()
output = directory / 'result.json'
config = dict(parent['config'], artifact_directory=str(directory), step_rematerialization=False)
started = time.perf_counter()
report = dict(status='running', config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()), provenance=collect(config, source_directory=directory / 'sources'), modes=[], completed_case=False, scope='At the saved failing inverse baseline, compare all floating fields of one ordinary native timestep with the primal returned by the identical queued JVP expression. Save the physical tangent and its fixed recorded seed contraction. Release initialization and ordinary-step compilation caches before the next product. No reverse product or case is accepted.')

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
report['scope'] = 'Use the existing public integrator API with per-step rematerialization disabled, retaining identical numerical physics. Verify the ordinary state, full physical tangent and localized salinity tangent against source-bound native measurements before a matching checkpoint reverse. No production policy or complete trajectory is accepted.'
assert jax.default_backend() == 'gpu'
save()
try:
    ocean = ResearchOcean(config, CASES['geometry_trajectory'])
    initial, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    assert ocean.prepared._checkpoint
    ocean.prepared = ocean.sim.prepare_integrator(record_diagnostics=(), checkpoint=False)
    assert not ocean.prepared._checkpoint
    report['actual_step_rematerialization'] = ocean.prepared._checkpoint
    frame = next((row for row in parent['tangents'] if row['boundary'] == 0))['arrays']
    window = next((row for row in parent['windows'] if row['start'] == 0))['arrays']
    for reference in (frame, window):
        assert hashlib.sha256(Path(reference['path']).read_bytes()).hexdigest() == reference['sha256']
    with np.load(frame['path']) as data:
        assert all((np.array_equal(value, data['value_' + name]) for name, value in initial.variables.items() if np.issubdtype(value.dtype, np.floating)))
    tangent = restore(frame['path'], 'tangent_', initial, ocean.prepared)
    seed = restore(window['path'], 'terminal_', initial, ocean.prepared)
    dp = jax.tree.map(jnp.zeros_like, parameters)
    step = lambda c, p: ocean.prepared.step(c, parameters=p)[0]
    import ctypes
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    ordinary = step(initial, parameters)
    import ctypes
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    jvp = jax.jit(lambda c, p, dc, dp: jax.jvp(step, (c, p), (dc, dp)))
    primal, propagated = jvp(initial, parameters, tangent, dp)
    jax.block_until_ready((primal, propagated))
    expected = dot(seed, propagated)
    report['jvp_contraction'] = expected
    capture_path = root / 'geometry-native-pressure-capture-gpu/result.json'
    capture = json.loads(capture_path.read_text())
    assert capture['status'] == 'measured'
    baseline_hashes = {row['field']: row['ordinary_sha256'] for row in capture['endpoint_comparisons']}
    report['original_ordinary_reference'] = dict(path=str(capture_path), sha256=hashlib.sha256(capture_path.read_bytes()).hexdigest())
    report['ordinary_original_comparisons'] = [dict(field=name, sha256=hashlib.sha256(np.asarray(value).tobytes()).hexdigest(), bitwise_equal=hashlib.sha256(np.asarray(value).tobytes()).hexdigest() == baseline_hashes[name]) for name, value in ordinary.variables.items() if np.issubdtype(value.dtype, np.floating)]
    original_jvp_path = root / 'geometry-native-step-jvp-primal-gpu/result.json'
    original_jvp = json.loads(original_jvp_path.read_text())
    reference = original_jvp['tangent']
    assert hashlib.sha256(Path(reference['path']).read_bytes()).hexdigest() == reference['sha256']
    report['original_jvp_reference'] = dict(path=str(original_jvp_path), sha256=hashlib.sha256(original_jvp_path.read_bytes()).hexdigest())
    with np.load(reference['path']) as arrays:
        report['tangent_original_comparisons'] = [dict(field=name, bitwise_equal=bool(np.array_equal(value, arrays[name])), maximum_absolute_difference=float(np.max(abs(np.asarray(value)-arrays[name])))) for name, value in propagated.variables.items() if value.dtype != jax.dtypes.float0]
    ordinary_path = directory / 'ordinary.npz'
    save_gradient(ordinary_path, ordinary)
    report['ordinary'] = dict(path=str(ordinary_path), sha256=hashlib.sha256(ordinary_path.read_bytes()).hexdigest())
    report['jvp_primal_comparisons'] = compare(primal, ordinary)
    with np.load(reference['path']) as arrays:
        report['full_tangent_original_bitwise_equal'] = all(np.asarray(value).tobytes()==arrays[name].tobytes() for name,value in propagated.variables.items() if value.dtype!=jax.dtypes.float0)
    report['ordinary_original_bitwise_equal'] = all(row['bitwise_equal'] for row in report['ordinary_original_comparisons'])
    save()
    assert report['full_tangent_original_bitwise_equal'] and report['ordinary_original_bitwise_equal'] and all(row['bitwise_equal'] for row in report['jvp_primal_comparisons'])
    cell_path=root/'geometry-native-step-salt-localization-unique-gpu/result.json'
    cell=json.loads(cell_path.read_text())['selected']
    assert hashlib.sha256(Path(cell['tangent']['path']).read_bytes()).hexdigest()==cell['tangent']['sha256']
    zero=jax.tree.map(lambda leaf:jnp.zeros_like(leaf) if leaf.dtype!=jax.dtypes.float0 else leaf,tangent)
    cell_direction=ocean.prepared.replace_variables(zero,salt=jnp.zeros_like(initial.variables.salt).at[tuple(cell['index'])].set(cell['input_tangent']))
    report['phase']='cell_jvp'
    save()
    cell_primal,cell_product=jvp(initial,parameters,cell_direction,dp)
    jax.block_until_ready((cell_primal,cell_product))
    report['cell_primal_comparisons']=compare(cell_primal,ordinary)
    with np.load(cell['tangent']['path']) as arrays:
        report['cell_tangent_original_comparisons']=[dict(field=name,bitwise_equal=np.asarray(value).tobytes()==arrays[name].tobytes()) for name,value in cell_product.variables.items() if value.dtype!=jax.dtypes.float0]
    report.update(cell_jvp_contraction=dot(seed,cell_product),cell_tangent_original_bitwise_equal=all(row['bitwise_equal'] for row in report['cell_tangent_original_comparisons']),cell_reference=dict(path=str(cell_path),sha256=hashlib.sha256(cell_path.read_bytes()).hexdigest()))
    save()
    assert report['cell_tangent_original_bitwise_equal'] and all(row['bitwise_equal'] for row in report['cell_primal_comparisons']) and report['cell_jvp_contraction']==cell['jvp_contraction']
    save()
    path = directory / 'step-jvp.npz'
    save_gradient(path, propagated)
    report.update(status='measured', phase='complete', tangent=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()), new_ocean_steps=3, jvp_primal_bitwise_equal=all((row['bitwise_equal'] for row in report['jvp_primal_comparisons'])))
    save()
except Exception:
    report.update(status='error', error=traceback.format_exc())
    save()
    raise
