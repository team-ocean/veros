"""Capture the native post-momentum state on the localized salinity ray."""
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
directory = root / 'geometry-native-post-momentum-capture-gpu'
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
    report['scope'] = 'Observation-only post-momentum snapshots of the native ordinary timestep at baseline and the selected deep salinity perturbations. Require all 124 baseline endpoint fields to replay bitwise and reproduce saved paired output differences. Verify that all post-momentum variables except salinity remain bitwise unchanged. No staged derivative or full case is accepted.'
    localization_path = root / 'geometry-native-step-salt-localization-unique-gpu/result.json'
    fd_path = root / 'geometry-native-step-salt-cell-finite-difference-gpu/result.json'
    localization = json.loads(localization_path.read_text())
    fd = json.loads(fd_path.read_text())
    assert localization['decomposition_admitted'] and fd['strict_plateau_resolved'] and fd['resolved_product']=='jvp'
    selected = localization['selected']
    index, amplitude = tuple(selected['index']), selected['input_tangent']
    report['input_evidence'] = [dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (localization_path,fd_path)]
    report['snapshots'] = []
    from veros.core import momentum
    original_momentum = momentum.momentum

    def capture(fields, solver_ok):
        path = directory / (report['phase'] + '-momentum.npz')
        assert not path.exists()
        np.savez_compressed(path, **fields)
        report['snapshots'].append(dict(label=report['phase'],solver_ok=bool(solver_ok),arrays=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
        save()

    def observed_momentum(state):
        result = original_momentum(state)
        jax.debug.callback(capture,dict(state.variables.items()),state._solver_residual_ok,ordered=True)
        return result

    momentum.momentum = observed_momentum
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    weights = {name: np.asarray(value,dtype=np.longdouble) for name,value in seed.variables.items() if value.dtype != jax.dtypes.float0}
    baseline = None
    scale = 1e-4
    report.update(selected_index=list(index),input_tangent=amplitude,scale=scale,new_ad_products=0,new_ocean_steps=0,output_differences=[])
    for label, sign in (('baseline',0),('plus',1),('minus',-1)):
        report['phase'] = label
        save()
        candidate = initial if sign==0 else ocean.prepared.replace_variables(initial,salt=initial.variables.salt.at[index].add(sign*scale*amplitude))
        final,_ = ocean.prepared.step(candidate,parameters=parameters)
        jax.block_until_ready(final)
        jax.effects_barrier()
        ocean.prepared.check_status(final)
        fields = {name:np.asarray(value) for name,value in final.variables.items() if np.issubdtype(value.dtype,np.floating)}
        if baseline is None:
            reference_path = root / 'geometry-native-pressure-capture-gpu/result.json'
            reference = json.loads(reference_path.read_text())
            hashes = {row['field']:row['ordinary_sha256'] for row in reference['endpoint_comparisons']}
            report['baseline_endpoint_comparisons'] = [dict(field=name,bitwise_equal=hashlib.sha256(value.tobytes()).hexdigest()==hashes[name]) for name,value in fields.items()]
            assert all(row['bitwise_equal'] for row in report['baseline_endpoint_comparisons'])
            baseline = fields
        else:
            delta = float(np.sum(np.asarray([np.sum(weights[name]*(fields[name].astype(np.longdouble)-baseline[name].astype(np.longdouble)),dtype=np.longdouble) for name in weights],dtype=np.longdouble),dtype=np.longdouble))
            expected = next(row for row in fd['samples'] if row['scale']==scale)[label+'_difference']
            assert delta == expected
            report['output_differences'].append(dict(label=label,difference=delta))
        report['new_ocean_steps'] += 1
        save()
    assert len(report['snapshots'])==3 and all(row['solver_ok'] for row in report['snapshots'])
    with np.load(report['snapshots'][0]['arrays']['path']) as arrays:
        before = {name:arrays[name] for name in arrays.files}
    comparisons=[]
    for row in report['snapshots'][1:]:
        with np.load(row['arrays']['path']) as arrays:
            assert set(arrays.files)==set(before)
            changed=[name for name in arrays.files if arrays[name].tobytes()!=before[name].tobytes()]
            comparisons.append(dict(label=row['label'],changed_fields=changed))
            assert changed==['salt']
    report.update(status='measured',phase='complete',post_momentum_comparisons=comparisons,baseline_endpoint_bitwise_equal=True,selected_prefix_identity_verified=True)
    save()
except Exception:
    report.update(status='error',error=traceback.format_exc())
    save()
    raise
