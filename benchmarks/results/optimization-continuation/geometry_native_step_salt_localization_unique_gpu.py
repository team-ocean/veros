"""Localize the salinity transpose discrepancy by history, depth and horizontal bisection."""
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
directory = root / 'geometry-native-step-salt-localization-unique-gpu'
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
    report['scope'] = 'Forward-only localization of the original native salinity input transpose discrepancy. Reproduce its source-bound complete field tangent, partition history and depth, then bisect the horizontal rectangle along its longest axis while following the largest absolute gap. Check additivity at every partition. Preserve strict transpose failures; no unique primitive or full case is accepted.'
    prior_path = root / 'geometry-native-step-salt-localization-gpu/result.json'
    report['prior_localization'] = dict(path=str(prior_path), sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest())
    decomposition_path = root / 'geometry-native-step-input-fields-gpu/result.json'
    decomposition = json.loads(decomposition_path.read_text())
    assert decomposition['status'] == 'measured' and decomposition['decomposition_admitted']
    report['decomposition_parent'] = dict(path=str(decomposition_path), sha256=hashlib.sha256(decomposition_path.read_bytes()).hexdigest())
    salt_reference = next(row for row in decomposition['samples'] if row['field'] == 'salt')
    gradient_report_path = root / 'geometry-native-step-checkpoint-reverse-reserve-gpu/result.json'
    gradient_report = json.loads(gradient_report_path.read_text())
    gradient_reference = gradient_report['modes'][0]['gradient']
    for reference in (salt_reference['tangent'], gradient_reference):
        assert hashlib.sha256(Path(reference['path']).read_bytes()).hexdigest() == reference['sha256']
    with np.load(gradient_reference['path']) as arrays:
        gradient = arrays['salt'].astype(np.longdouble)
    host_salt = np.asarray(tangent.variables.salt)
    zero = jax.tree.map(lambda leaf: jnp.zeros_like(leaf) if leaf.dtype != jax.dtypes.float0 else leaf, tangent)
    capture_path = root / 'geometry-native-pressure-capture-gpu/result.json'
    capture = json.loads(capture_path.read_text())
    hashes = {row['field']: row['ordinary_sha256'] for row in capture['endpoint_comparisons']}
    report['ordinary_reference'] = dict(path=str(capture_path), sha256=hashlib.sha256(capture_path.read_bytes()).hexdigest())
    jvp = jax.jit(lambda c, p, dc, dp: jax.jvp(step, (c, p), (dc, dp)))
    report.update(samples=[], partitions=[], new_reverse_products=0, new_jvp_products=0, original_rtol=1e-5, original_atol=1e-9, linearity_rtol=1e-9, linearity_atol=1e-10, field_shape=list(host_salt.shape))

    def evaluate(label, bounds, baseline=False):
        report['phase'] = label
        save()
        selected = tuple(slice(start, end) for start, end in bounds)
        direction_array = np.zeros_like(host_salt)
        direction_array[selected] = host_salt[selected]
        direction = ocean.prepared.replace_variables(zero, salt=jnp.asarray(direction_array))
        primal, product = jvp(initial, parameters, direction, dp)
        jax.block_until_ready((primal, product))
        primal_equal = all(hashlib.sha256(np.asarray(value).tobytes()).hexdigest() == hashes[name] for name, value in primal.variables.items() if np.issubdtype(value.dtype, np.floating))
        assert primal_equal
        forward = dot(seed, product)
        reverse = float(np.sum(gradient*direction_array.astype(np.longdouble), dtype=np.longdouble))
        row = dict(label=label, bounds=[list(pair) for pair in bounds], jvp_contraction=forward, saved_adjoint_contraction=reverse, gap=reverse-forward, transpose_matches=bool(np.isclose(reverse, forward, rtol=1e-5, atol=1e-9)), primal_bitwise_equal=primal_equal)
        if baseline:
            with np.load(salt_reference['tangent']['path']) as arrays:
                assert all(np.asarray(value).tobytes() == arrays[name].tobytes() for name, value in product.variables.items() if value.dtype != jax.dtypes.float0)
            assert forward == salt_reference['jvp_contraction'] and reverse == salt_reference['saved_adjoint_contraction']
            row['baseline_tangent_bitwise_equal'] = True
        if all(end-start == 1 for start, end in bounds):
            path = directory / (label + '-cell-tangent.npz')
            save_gradient(path, product)
            row['tangent'] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            index = tuple(start for start, end in bounds)
            row.update(index=list(index), input_tangent=float(host_salt[index]), saved_gradient=float(gradient[index]), initial_salinity=float(np.asarray(initial.variables.salt)[index]), longitude=float(np.asarray(initial.variables.xt)[index[0]]), latitude=float(np.asarray(initial.variables.yt)[index[1]]), depth=float(np.asarray(initial.variables.zt)[index[2]]))
        report['samples'].append(row)
        report['new_jvp_products'] += 1
        save()
        return row

    def partition(label, parent_row, children):
        forward = float(np.sum(np.asarray([row['jvp_contraction'] for row in children], dtype=np.longdouble)))
        reverse = float(np.sum(np.asarray([row['saved_adjoint_contraction'] for row in children], dtype=np.longdouble)))
        row = dict(label=label, parent=parent_row['label'], children=[child['label'] for child in children], jvp_sum=forward, adjoint_sum=reverse, jvp_additivity_gap=forward-parent_row['jvp_contraction'], jvp_additivity_matches=bool(np.isclose(forward,parent_row['jvp_contraction'],rtol=1e-9,atol=1e-10)), adjoint_additivity_matches=bool(np.isclose(reverse,parent_row['saved_adjoint_contraction'],rtol=1e-13,atol=1e-13)))
        report['partitions'].append(row)
        save()
        assert row['jvp_additivity_matches'] and row['adjoint_additivity_matches']
        return max(children, key=lambda child: abs(child['gap']))

    bounds = tuple((0, size) for size in host_salt.shape)
    baseline = evaluate('salt', bounds, baseline=True)
    histories = []
    for history in range(host_salt.shape[3]):
        child = list(bounds); child[3] = (history, history+1)
        histories.append(evaluate('history_'+str(history), tuple(child)))
    selected = partition('histories', baseline, histories)
    bounds = tuple(tuple(pair) for pair in selected['bounds'])
    levels = []
    for level in range(host_salt.shape[2]):
        child = list(bounds); child[2] = (level, level+1)
        levels.append(evaluate('level_'+str(level), tuple(child)))
    selected = partition('levels', selected, levels)
    depth = 0
    while any(end-start > 1 for start, end in selected['bounds'][:2]):
        bounds = tuple(tuple(pair) for pair in selected['bounds'])
        axis = max((0,1), key=lambda axis: bounds[axis][1]-bounds[axis][0])
        start, end = bounds[axis]
        middle = (start+end)//2
        children = []
        for side, pair in enumerate(((start,middle),(middle,end))):
            child = list(bounds); child[axis] = pair
            children.append(evaluate('split_'+str(depth)+'_'+str(side), tuple(child)))
        selected = partition('split_'+str(depth), selected, children)
        depth += 1
    report.update(status='measured', phase='complete', selected=selected, all_partitions_additive=True, original_full_gate_cleared=False, decomposition_admitted=True)
    save()
except Exception:
    report.update(status='error', error=traceback.format_exc())
    save()
    raise
