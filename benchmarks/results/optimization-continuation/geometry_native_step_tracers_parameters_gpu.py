"""Control gradient-input activity for the native salinity counterexample."""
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
directory = root / 'geometry-native-step-tracers-parameters-gpu'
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
    report['scope']='Compare native scalar-objective reverse derivatives while changing only the differentiated input set. First reproduce a salinity-only dictionary baseline, then activate parameters, then temperature if the previous point gate passes. Require full ordinary primal replay. Preserve every failed strict gate and stop on the first newly failing point. No production remedy or complete trajectory acceptance.'
    local_path=root/'geometry-native-step-salt-localization-unique-gpu/result.json'
    salt_path=root/'geometry-native-step-salt-only-reverse-released-gpu/result.json'
    scalar_path=root/'geometry-native-step-full-scalar-reverse-gpu/result.json'
    local=json.loads(local_path.read_text())
    salt=json.loads(salt_path.read_text())
    scalar=json.loads(scalar_path.read_text())
    assert salt['point_transpose_matches'] and salt['primal_bitwise_equal'] and not scalar['point_transpose_matches']
    selected=local['selected']
    index,amplitude=tuple(selected['index']),selected['input_tangent']
    report['input_evidence']=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (local_path,salt_path,scalar_path)]
    capture_path=root/'geometry-native-pressure-capture-gpu/result.json'
    capture=json.loads(capture_path.read_text())
    hashes={row['field']:row['ordinary_sha256'] for row in capture['endpoint_comparisons']}
    report['primal_reference']=dict(path=str(capture_path),sha256=hashlib.sha256(capture_path.read_bytes()).hexdigest())
    report.update(trials=[],selected_index=list(index),input_tangent=amplitude,expected_point_jvp=selected['jvp_contraction'],original_rtol=1e-5,original_atol=1e-9,actual_step_rematerialization=ocean.prepared._checkpoint,host_heap_environment={name:os.environ.get(name) for name in ('MALLOC_ARENA_MAX','MALLOC_TRIM_THRESHOLD_')})

    def objective(active,params,carry,cotangent):
        carry=ocean.prepared.replace_variables(carry,**active)
        final,_=ocean.prepared.step(carry,parameters=params)
        return sum(jnp.vdot(value,getattr(cotangent.variables,name)) for name,value in final.variables.items() if np.issubdtype(value.dtype,np.floating)),final

    prior_path=root/'geometry-native-step-active-inputs-gpu/result.json'
    prior=json.loads(prior_path.read_text())
    assert prior['trials'][0]['label']=='salt_dictionary' and prior['trials'][0]['point_transpose_matches'] and prior['trials'][0]['primal_bitwise_equal']
    report['activity_parent']=dict(path=str(prior_path),sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest())
    report['scope']='Fresh native salinity-plus-parameters scalar-objective reverse, using the identical dictionary interface whose salinity-only baseline passes. Keep ordinary primal and strict point-transpose gates. This isolates the previously resource-stopped activity trial; no production remedy or complete trajectory acceptance.'
    parameter_path=root/'geometry-native-step-salt-parameters-gpu/result.json'
    parameter_report=json.loads(parameter_path.read_text())
    assert parameter_report['status']=='measured' and parameter_report['trials'][0]['point_transpose_matches'] and parameter_report['trials'][0]['primal_bitwise_equal']
    report['parameter_activity_parent']=dict(path=str(parameter_path),sha256=hashlib.sha256(parameter_path.read_bytes()).hexdigest())
    report['scope']='Native salinity, temperature and parameter scalar-objective reverse. The same salinity-plus-parameters dictionary interface already passes; add only the initial temperature array to the differentiated inputs. Keep exact primal replay and the original strict selected-entry gate. No production remedy or complete trajectory acceptance.'
    configurations=(('tracers_parameters',('salt','temp'),True),)
    for label,names,parameter_active in configurations:
        jax.clear_caches()
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
        report['phase']=label
        save()
        active={name:getattr(initial.variables,name) for name in names}
        argnums=(0,1) if parameter_active else (0,)
        (value,final),gradients=jax.jit(jax.value_and_grad(objective,argnums=argnums,has_aux=True))(active,parameters,initial,seed)
        jax.block_until_ready((value,final,gradients))
        ocean.prepared.check_status(final)
        field_gradients=gradients[0]
        assert all(np.isfinite(np.asarray(value)).all() for value in field_gradients.values())
        point=float(np.longdouble(np.asarray(field_gradients['salt'])[index])*np.longdouble(amplitude))
        path=directory/(label+'-gradients.npz')
        np.savez_compressed(path,**{name:np.asarray(value) for name,value in field_gradients.items()})
        row=dict(label=label,active_fields=list(names),parameters_active=parameter_active,gradient=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()),point_contraction=point,point_gap=point-selected['jvp_contraction'],point_transpose_matches=bool(np.isclose(point,selected['jvp_contraction'],rtol=1e-5,atol=1e-9)),primal_comparisons=[dict(field=name,bitwise_equal=hashlib.sha256(np.asarray(array).tobytes()).hexdigest()==hashes[name]) for name,array in final.variables.items() if np.issubdtype(array.dtype,np.floating)],parameter_gradients={name:float(value) for name,value in gradients[1].items()} if parameter_active else {})
        row['primal_bitwise_equal']=all(item['bitwise_equal'] for item in row['primal_comparisons'])
        report['trials'].append(row)
        save()
        del value,final,gradients,field_gradients,active
        if not row['primal_bitwise_equal'] or not row['point_transpose_matches']:
            report['stopping_trial']=label
            break
    report.update(status='measured',phase='complete',original_full_gate_cleared=False)
    save()
except Exception:
    report.update(status='error',error=traceback.format_exc())
    save()
    raise
