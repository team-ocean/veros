"""Decompose the native one-step transpose gap using only cached forward products."""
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
directory = root / 'geometry-native-step-input-fields-gpu'
assert not directory.exists()
directory.mkdir()
output = directory / 'result.json'
config = dict(parent['config'], artifact_directory=str(directory))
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
    step = lambda c, p: ocean.prepared.step(c, parameters=p)[0]
    import ctypes
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    report['scope'] = 'Original native one-step JVP with the fixed failing seed. Reproduce the full physical tangent, test the zero direction and separate the nonzero input-field directions. Compare each product against contractions of the saved unchanged checkpoint gradient. Preserve strict transpose failures and independently check directional additivity. No new reverse, unique primitive diagnosis or complete trajectory acceptance.'
    old_jvp_path = root / 'geometry-native-step-jvp-primal-gpu/result.json'
    old_reverse_path = root / 'geometry-native-step-checkpoint-reverse-reserve-gpu/result.json'
    old_jvp = json.loads(old_jvp_path.read_text())
    old_reverse = json.loads(old_reverse_path.read_text())
    gradient_reference = old_reverse['modes'][0]['gradient']
    for reference in (old_jvp['tangent'], gradient_reference):
        assert hashlib.sha256(Path(reference['path']).read_bytes()).hexdigest() == reference['sha256']
    report['original_jvp'] = dict(path=str(old_jvp_path), sha256=hashlib.sha256(old_jvp_path.read_bytes()).hexdigest())
    report['original_reverse'] = dict(path=str(old_reverse_path), sha256=hashlib.sha256(old_reverse_path.read_bytes()).hexdigest())
    capture_path = root / 'geometry-native-pressure-capture-gpu/result.json'
    capture = json.loads(capture_path.read_text())
    baseline_hashes = {row['field']: row['ordinary_sha256'] for row in capture['endpoint_comparisons']}
    report['ordinary_reference'] = dict(path=str(capture_path), sha256=hashlib.sha256(capture_path.read_bytes()).hexdigest())
    zero = jax.tree.map(lambda leaf: jnp.zeros_like(leaf) if leaf.dtype != jax.dtypes.float0 else leaf, tangent)
    active = [name for name, value in tangent.variables.items() if value.dtype != jax.dtypes.float0 and bool(np.any(np.asarray(value)))]
    report.update(phase='full_jvp', active_input_fields=active, samples=[], original_rtol=1e-5, original_atol=1e-9, linearity_rtol=1e-9, linearity_atol=1e-10, new_reverse_products=0)
    save()
    jvp = jax.jit(lambda c, p, dc, dp: jax.jvp(step, (c, p), (dc, dp)))
    primal, full_product = jvp(initial, parameters, tangent, dp)
    jax.block_until_ready((primal, full_product))

    def primal_matches(carry):
        return all(hashlib.sha256(np.asarray(value).tobytes()).hexdigest() == baseline_hashes[name] for name, value in carry.variables.items() if np.issubdtype(value.dtype, np.floating))

    assert primal_matches(primal)
    with np.load(old_jvp['tangent']['path']) as arrays:
        assert all(np.asarray(value).tobytes() == arrays[name].tobytes() for name, value in full_product.variables.items() if value.dtype != jax.dtypes.float0)
    full_contraction = dot(seed, full_product)
    assert full_contraction == old_jvp['jvp_contraction']
    report.update(full_jvp_contraction=full_contraction, baseline_primal_bitwise_equal=True, baseline_tangent_bitwise_equal=True, new_jvp_products=1)
    save()
    del primal, full_product
    report['phase'] = 'zero_jvp'
    save()
    primal, product = jvp(initial, parameters, zero, dp)
    jax.block_until_ready((primal, product))
    assert primal_matches(primal)
    report['zero_maximum_absolute_product'] = max(float(np.max(abs(np.asarray(value)))) for value in product.variables.values() if value.dtype != jax.dtypes.float0)
    report['new_jvp_products'] += 1
    save()
    del primal, product
    with np.load(gradient_reference['path']) as arrays:
        expected = {name: float(np.sum(arrays[name].astype(np.longdouble)*np.asarray(getattr(tangent.variables, name)).astype(np.longdouble), dtype=np.longdouble)) for name in active}
    report['full_saved_adjoint_contraction'] = old_reverse['modes'][0]['contraction']
    assert np.isclose(float(np.sum(np.asarray(list(expected.values()), dtype=np.longdouble))), report['full_saved_adjoint_contraction'], rtol=1e-13, atol=1e-13)
    for name in active:
        report['phase'] = 'field_' + name
        save()
        direction = ocean.prepared.replace_variables(zero, **{name: getattr(tangent.variables, name)})
        primal, product = jvp(initial, parameters, direction, dp)
        jax.block_until_ready((primal, product))
        terms = {field: float(np.sum(np.asarray(value).astype(np.longdouble)*np.asarray(getattr(seed.variables, field)).astype(np.longdouble), dtype=np.longdouble)) for field, value in product.variables.items() if value.dtype != jax.dtypes.float0}
        forward = float(np.sum(np.asarray(list(terms.values()), dtype=np.longdouble)))
        reverse = expected[name]
        row = dict(field=name, jvp_contraction=forward, saved_adjoint_contraction=reverse, gap=reverse-forward, transpose_matches=bool(np.isclose(reverse, forward, rtol=1e-5, atol=1e-9)), primal_bitwise_equal=primal_matches(primal), output_contractions=terms)
        if not row['transpose_matches']:
            path = directory / ('field-' + name + '.npz')
            save_gradient(path, product)
            row['tangent'] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        report['samples'].append(row)
        report['new_jvp_products'] += 1
        save()
        del primal, product, direction
        if not row['primal_bitwise_equal']:
            break
    sum_forward = float(np.sum(np.asarray([row['jvp_contraction'] for row in report['samples']], dtype=np.longdouble)))
    sum_reverse = float(np.sum(np.asarray([row['saved_adjoint_contraction'] for row in report['samples']], dtype=np.longdouble)))
    report.update(status='measured', phase='complete', expected_fields_complete=len(report['samples']) == len(active), summed_jvp_contraction=sum_forward, summed_adjoint_contraction=sum_reverse, jvp_additivity_gap=sum_forward-full_contraction, jvp_additivity_matches=bool(np.isclose(sum_forward, full_contraction, rtol=1e-9, atol=1e-10)), full_original_transpose_gate_cleared=False)
    report['decomposition_admitted'] = report['expected_fields_complete'] and report['zero_maximum_absolute_product'] == 0 and report['jvp_additivity_matches'] and all(row['primal_bitwise_equal'] for row in report['samples'])
    save()
except Exception:
    report.update(status='error', error=traceback.format_exc())
    save()
    raise
