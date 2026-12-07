"""Test the full native checkpoint reverse without per-step rematerialization."""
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
directory = root / 'geometry-native-step-no-remat-reverse-gpu'
assert not directory.exists()
directory.mkdir()
output = directory / 'result.json'
config = dict(parent['config'], artifact_directory=str(directory), step_rematerialization=False)
started = time.perf_counter()
report = dict(status='running', config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()), provenance=collect(config, source_directory=directory / 'sources'), modes=[], completed_case=False, scope='Run the unchanged standalone production checkpoint reverse with the original 4000-MiB probe ceiling and 1500-MiB available-memory reserve, using the source-bound measured native JVP reference. Preserve the earlier 1800-MiB cap stop. This is a one-step diagnostic, not trajectory acceptance.')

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
report['scope'] = 'Use the existing public integrator API without per-step rematerialization, retaining host checkpoint reverse and the original numerical physics. Compare full physical and localized salinity contractions against matching parity-verified native JVPs under unchanged strict tolerance. No production policy or full trajectory case is accepted.'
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
    jvp_path = root / 'geometry-native-step-no-remat-jvp-gpu/result.json'
    jvp_report = json.loads(jvp_path.read_text())
    assert jvp_report['status'] == 'measured' and jvp_report['jvp_primal_bitwise_equal']
    assert jvp_report['parent']['sha256'] == hashlib.sha256(parent_path.read_bytes()).hexdigest()
    assert all((jvp_report['config'][key] == value for key, value in config.items() if key != 'artifact_directory'))
    assert jvp_report['full_tangent_original_bitwise_equal'] and jvp_report['ordinary_original_bitwise_equal'] and jvp_report['cell_tangent_original_bitwise_equal']
    expected = jvp_report['jvp_contraction']
    report['jvp_contraction'] = expected
    report['native_jvp'] = dict(path=str(jvp_path), sha256=hashlib.sha256(jvp_path.read_bytes()).hexdigest())
    import ctypes
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    save()
    driver = CheckpointedIntegrator(ocean.prepared, terminal_objective=lambda carry: jnp.asarray(0.0))

    def visible_reverse(c, p, cotangent):
        final, pullback = jax.vjp(step, c, p)
        return (final, pullback(cotangent))
    for mode in ('checkpoint',):
        report['phase'] = mode
        save()
        if mode == 'checkpoint':
            gradient, parameter_gradient, _ = driver._reverse(initial, parameters, {}, seed)
            final = None
        elif mode == 'visible_primal':
            final, (gradient, parameter_gradient) = jax.jit(visible_reverse)(initial, parameters, seed)
        else:
            final, pullback = jax.vjp(step, initial, parameters)
            gradient, parameter_gradient = pullback(seed)
            del pullback
        jax.block_until_ready(gradient)
        contraction = dot(gradient, tangent)
        row = dict(mode=mode, contraction=contraction, difference=contraction - expected, transpose_matches=bool(np.isclose(contraction, expected, rtol=1e-05, atol=1e-09)))
        cell_path=root/'geometry-native-step-salt-localization-unique-gpu/result.json'
        cell=json.loads(cell_path.read_text())['selected']
        cell_contraction=float(np.longdouble(np.asarray(gradient.variables.salt)[tuple(cell['index'])])*np.longdouble(cell['input_tangent']))
        row.update(cell_contraction=cell_contraction,cell_expected_jvp=jvp_report['cell_jvp_contraction'],cell_transpose_matches=bool(np.isclose(cell_contraction,jvp_report['cell_jvp_contraction'],rtol=1e-5,atol=1e-9)))
        if final is not None:
            row['primal_comparisons'] = compare(final, ordinary)
        path = directory / (mode + '-gradient.npz')
        save_gradient(path, gradient)
        row['gradient'] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        report['modes'].append(row)
        save()
        del gradient, parameter_gradient, final
        jax.clear_caches()
        gc.collect()
    report.update(status='measured', phase='complete')
    save()
except Exception:
    report.update(status='error', error=traceback.format_exc())
    save()
    raise
