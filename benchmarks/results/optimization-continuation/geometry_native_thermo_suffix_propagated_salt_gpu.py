"""Validate and reverse the native post-momentum suffix on the selected salinity ray."""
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
directory = root / 'geometry-native-thermo-suffix-propagated-salt-gpu'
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
    report['scope'] = 'Native dynamics suffix beginning at thermodynamics, supplied with an independently verified ordinary post-momentum snapshot. For the selected deep salinity ray, require exact ordinary endpoint and physical-tangent replay before a suffix salinity reverse. Preserve original strict derivative gates. This diagnoses a numerical factorization, not full trajectory acceptance.'
    capture_path = root / 'geometry-native-post-momentum-capture-gpu/result.json'
    localization_path = root / 'geometry-native-step-salt-localization-unique-gpu/result.json'
    capture = json.loads(capture_path.read_text())
    localization = json.loads(localization_path.read_text())
    assert capture['status']=='measured' and capture['selected_prefix_identity_verified'] and capture['baseline_endpoint_bitwise_equal']
    assert localization['decomposition_admitted']
    selected = localization['selected']
    index, amplitude = tuple(selected['index']), selected['input_tangent']
    reference = next(row['arrays'] for row in capture['snapshots'] if row['label']=='baseline')
    for item in (reference,selected['tangent']):
        assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()==item['sha256']
    with np.load(reference['path']) as arrays:
        assert set(arrays.files)==set(dict(initial.variables.items()))
        stage = ocean.prepared.replace_variables(initial,**{name:jnp.asarray(arrays[name]) for name in arrays.files})
        assert all(np.asarray(getattr(stage.variables,name)).tobytes()==arrays[name].tobytes() for name in arrays.files)
    assert np.asarray(stage.variables.salt).tobytes()==np.asarray(initial.variables.salt).tobytes()
    report['input_evidence']=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (capture_path,localization_path)]
    from momentum_prefix_map import build
    prefix_map, prefix_metadata = build(ocean.prepared, directory)
    report['prefix_map'] = prefix_metadata
    zero=jax.tree.map(lambda leaf:jnp.zeros_like(leaf) if leaf.dtype!=jax.dtypes.float0 else leaf,tangent)
    input_direction=ocean.prepared.replace_variables(zero,salt=jnp.zeros_like(initial.variables.salt).at[index].set(amplitude))
    report['phase']='prefix_jvp'
    save()
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    (prefix_fields,prefix_ok),(prefix_tangent,_) = jax.jit(lambda carry,params,dc,dp:jax.jvp(prefix_map,(carry,params),(dc,dp)))(initial,parameters,input_direction,dp)
    jax.block_until_ready((prefix_fields,prefix_tangent))
    assert bool(prefix_ok)
    with np.load(reference['path']) as arrays:
        report['prefix_primal_comparisons']=[dict(field=name,bitwise_equal=np.asarray(value).tobytes()==arrays[name].tobytes()) for name,value in prefix_fields.items()]
    report['prefix_primal_bitwise_equal']=all(row['bitwise_equal'] for row in report['prefix_primal_comparisons'])
    report['prefix_nonzero_tangent_fields']=[name for name,value in prefix_tangent.items() if value.dtype!=jax.dtypes.float0 and bool(np.any(np.asarray(value))) ]
    save()
    assert report['prefix_primal_bitwise_equal'] and report['prefix_nonzero_tangent_fields']==['salt']
    propagated_direction=ocean.prepared.replace_variables(zero,**{name:value for name,value in prefix_tangent.items() if value.dtype!=jax.dtypes.float0})
    prefix_path=directory/'prefix-tangent.npz'
    np.savez_compressed(prefix_path,**{name:np.asarray(value) for name,value in prefix_tangent.items() if value.dtype!=jax.dtypes.float0})
    report['prefix_tangent']=dict(path=str(prefix_path),sha256=hashlib.sha256(prefix_path.read_bytes()).hexdigest())
    del prefix_fields,prefix_tangent,input_direction
    from thermodynamic_suffix_override import install
    report['suffix_override']=install(ocean.prepared,directory)
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    report['phase']='ordinary_suffix'
    save()
    final,_=ocean.prepared.step(stage,parameters=parameters)
    jax.block_until_ready(final)
    ocean.prepared.check_status(final)
    ordinary_path=root/'geometry-native-pressure-capture-gpu/result.json'
    ordinary_report=json.loads(ordinary_path.read_text())
    hashes={row['field']:row['ordinary_sha256'] for row in ordinary_report['endpoint_comparisons']}
    report['primal_reference']=dict(path=str(ordinary_path),sha256=hashlib.sha256(ordinary_path.read_bytes()).hexdigest())
    report['ordinary_comparisons']=[dict(field=name,bitwise_equal=hashlib.sha256(np.asarray(value).tobytes()).hexdigest()==hashes[name]) for name,value in final.variables.items() if np.issubdtype(value.dtype,np.floating)]
    report['ordinary_bitwise_equal']=all(row['bitwise_equal'] for row in report['ordinary_comparisons'])
    save()
    assert report['ordinary_bitwise_equal']
    zero=jax.tree.map(lambda leaf:jnp.zeros_like(leaf) if leaf.dtype!=jax.dtypes.float0 else leaf,tangent)
    direction=propagated_direction
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    report['phase']='suffix_jvp'
    save()
    primal,product=jax.jit(lambda carry,dc:jax.jvp(lambda carry:ocean.prepared.step(carry,parameters=parameters)[0],(carry,),(dc,)))(stage,direction)
    jax.block_until_ready((primal,product))
    report['jvp_primal_comparisons']=compare(primal,final)
    with np.load(selected['tangent']['path']) as arrays:
        report['tangent_comparisons']=[dict(field=name,bitwise_equal=np.asarray(value).tobytes()==arrays[name].tobytes()) for name,value in product.variables.items() if value.dtype!=jax.dtypes.float0]
    forward=dot(seed,product)
    report.update(jvp_contraction=forward,jvp_primal_bitwise_equal=all(row['bitwise_equal'] for row in report['jvp_primal_comparisons']),tangent_bitwise_equal=all(row['bitwise_equal'] for row in report['tangent_comparisons']))
    save()
    assert report['jvp_primal_bitwise_equal'] and report['tangent_bitwise_equal'] and forward==selected['jvp_contraction']
    path=directory/'suffix-tangent.npz'
    save_gradient(path,product)
    report['tangent']=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    del primal,product,final
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)

    def objective(salt,carry,params,cotangent):
        carry=ocean.prepared.replace_variables(carry,salt=salt)
        final,_=ocean.prepared.step(carry,parameters=params)
        return sum(jnp.vdot(value,getattr(cotangent.variables,name)) for name,value in final.variables.items() if np.issubdtype(value.dtype,np.floating))

    report['phase']='suffix_salt_reverse'
    save()
    gradient=jax.jit(jax.grad(objective,argnums=0))(stage.variables.salt,stage,parameters,seed)
    jax.block_until_ready(gradient)
    host=np.asarray(gradient)
    assert np.isfinite(host).all()
    reverse=float(np.longdouble(host[index])*np.longdouble(amplitude))
    path=directory/'suffix-salt-gradient.npz'
    np.savez_compressed(path,salt=host)
    report.update(status='measured',phase='complete',gradient=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()),adjoint_contraction=reverse,difference=reverse-forward,transpose_matches=bool(np.isclose(reverse,forward,rtol=1e-5,atol=1e-9)),original_rtol=1e-5,original_atol=1e-9,original_checkpoint_contraction=selected['saved_adjoint_contraction'],selected_index=list(index),input_tangent=amplitude,original_full_gate_cleared=False)
    save()
except Exception:
    report.update(status='error',error=traceback.format_exc())
    save()
    raise
