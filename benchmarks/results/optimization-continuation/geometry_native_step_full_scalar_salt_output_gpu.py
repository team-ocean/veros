"""Differentiate the full native state but retain only its salinity gradient."""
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
directory = root / 'geometry-native-step-full-scalar-salt-output-gpu'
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
    report['scope'] = 'Differentiate the same native one-step linear observation with respect to the initial salinity array only. Pass the initial carry, parameters and seed as dynamic JIT arguments and return all primal fields for exact replay checks. Compare the restricted gradient against the saved full-state checkpoint gradient and both source-bound salinity JVP contractions. No full trajectory or production remedy is accepted.'
    decomposition_path = root / 'geometry-native-step-input-fields-gpu/result.json'
    localization_path = root / 'geometry-native-step-salt-localization-unique-gpu/result.json'
    reverse_path = root / 'geometry-native-step-checkpoint-reverse-reserve-gpu/result.json'
    decomposition = json.loads(decomposition_path.read_text())
    localization = json.loads(localization_path.read_text())
    original_reverse = json.loads(reverse_path.read_text())
    assert decomposition['decomposition_admitted'] and localization['decomposition_admitted']
    report['input_evidence'] = [dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (decomposition_path,localization_path,reverse_path)]
    expected_field = next(row for row in decomposition['samples'] if row['field']=='salt')
    selected = localization['selected']
    index = tuple(selected['index'])
    amplitude = selected['input_tangent']
    assert float(np.asarray(tangent.variables.salt)[index]) == amplitude

    def objective(carry, parameters, cotangent):
        final, _ = ocean.prepared.step(carry, parameters=parameters)
        terms = [jnp.vdot(value, getattr(cotangent.variables,name)) for name,value in final.variables.items() if np.issubdtype(value.dtype,np.floating)]
        return sum(terms), final

    comparison_paths=[root/'geometry-native-step-salt-only-reverse-released-gpu/result.json',root/'geometry-native-step-visible-reverse-released-gpu/result.json']
    report['interface_comparisons']=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in comparison_paths]
    report['host_heap_environment']={name:os.environ.get(name) for name in ('MALLOC_ARENA_MAX','MALLOC_TRIM_THRESHOLD_')}
    report['actual_step_rematerialization']=ocean.prepared._checkpoint
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    import psutil
    report['pre_reverse_rss_mib']=psutil.Process().memory_info().rss/2**20
    report['scope']='Full native initial-carry and parameter gradient of an explicitly weighted scalar one-step observation, returning the entire primal as auxiliary output. All gradient inputs remain active, matching the visible-primal VJP. Compare complete primal hashes and full-physical, salinity-field and single-entry transpose gates. No production remedy or full trajectory acceptance.'
    report['phase'] = 'full_scalar_reverse'
    save()
    def projected_reverse(carry,params,cotangent):
        (value,final),(gradient,parameter_gradient)=jax.value_and_grad(objective,argnums=(0,1),has_aux=True,allow_int=True)(carry,params,cotangent)
        return (value,final),gradient.variables.salt

    report.update(gradient_inputs='full_carry_and_parameters',retained_gradient_outputs=['salt'])
    report['scope']='Differentiate the full initial carry and parameters with the same native scalar objective, but project the computed gradient to salinity inside the JIT. Return the complete primal as before. This holds differentiation inputs fixed against the failing full-state scalar reverse while changing only retained gradient outputs. Preserve exact primal replay and strict salinity gates; no production remedy or full trajectory acceptance.'
    (value, final), gradient = jax.jit(projected_reverse)(initial, parameters, seed)
    jax.block_until_ready((value,final,gradient))
    ocean.prepared.check_status(final)
    capture_path = root / 'geometry-native-pressure-capture-gpu/result.json'
    capture = json.loads(capture_path.read_text())
    hashes = {row['field']: row['ordinary_sha256'] for row in capture['endpoint_comparisons']}
    report['primal_reference'] = dict(path=str(capture_path), sha256=hashlib.sha256(capture_path.read_bytes()).hexdigest())
    report['primal_comparisons'] = [dict(field=name, bitwise_equal=hashlib.sha256(np.asarray(array).tobytes()).hexdigest()==hashes[name]) for name,array in final.variables.items() if np.issubdtype(array.dtype,np.floating)]
    host_gradient = np.asarray(gradient)
    assert np.isfinite(host_gradient).all()
    contraction = float(np.sum(host_gradient.astype(np.longdouble)*np.asarray(tangent.variables.salt).astype(np.longdouble), dtype=np.longdouble))
    point_contraction = float(np.longdouble(host_gradient[index])*np.longdouble(amplitude))
    reference = original_reverse['modes'][0]['gradient']
    assert hashlib.sha256(Path(reference['path']).read_bytes()).hexdigest() == reference['sha256']
    with np.load(reference['path']) as arrays:
        old_gradient = arrays['salt']
    path = directory / 'salt-gradient.npz'
    np.savez_compressed(path, salt=host_gradient)
    report.update(status='measured',phase='complete',primal_bitwise_equal=all(row['bitwise_equal'] for row in report['primal_comparisons']),objective_value=float(value),gradient=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()),full_salt_contraction=contraction,expected_full_salt_jvp=expected_field['jvp_contraction'],expected_full_salt_checkpoint=expected_field['saved_adjoint_contraction'],full_salt_transpose_matches=bool(np.isclose(contraction,expected_field['jvp_contraction'],rtol=1e-5,atol=1e-9)),selected_index=list(index),input_tangent=amplitude,point_contraction=point_contraction,expected_point_jvp=selected['jvp_contraction'],expected_point_checkpoint=selected['saved_adjoint_contraction'],point_transpose_matches=bool(np.isclose(point_contraction,selected['jvp_contraction'],rtol=1e-5,atol=1e-9)),original_salt_gradient_bitwise_equal=host_gradient.tobytes()==old_gradient.tobytes(),original_salt_gradient_maximum_absolute_difference=float(np.max(abs(host_gradient-old_gradient))),original_full_gate_cleared=False)
    save()
except Exception:
    report.update(status='error', error=traceback.format_exc())
    save()
    raise
