"""Contract the pressure-accuracy checkpoint reverse inside compilation."""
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
directory = root / 'geometry-native-step-pressure-accuracy-reverse-contracted-gpu'
assert not directory.exists()
directory.mkdir()
output = directory / 'result.json'
config = dict(parent['config'], artifact_directory=str(directory), pressure_relative_residual_admission='100_eps')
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
from pressure_accuracy_override import install
report['pressure_accuracy_override'] = install(directory)
report['scope'] = 'Process-local tighter pressure residual admission on the saved failing one-step geometry. Compare the native checkpoint pullback against the matching candidate JVP at original rtol=1e-5 and atol=1e-9. The physical residual gate is unchanged. No production change or complete trajectory case is accepted.'
assert jax.default_backend() == 'gpu'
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
    jvp_path = root / 'geometry-native-step-pressure-accuracy-jvp-split-gpu/result.json'
    jvp_report = json.loads(jvp_path.read_text())
    assert jvp_report['status'] == 'measured' and jvp_report['jvp_primal_bitwise_equal']
    assert jvp_report['parent']['sha256'] == hashlib.sha256(parent_path.read_bytes()).hexdigest()
    assert all((jvp_report['config'][key] == value for key, value in config.items() if key != 'artifact_directory'))
    assert jvp_report['pressure_accuracy_override']['original_method_ast_sha256'] == report['pressure_accuracy_override']['original_method_ast_sha256']
    assert jvp_report['pressure_accuracy_override']['experimental_source']['sha256'] == report['pressure_accuracy_override']['experimental_source']['sha256']
    expected = jvp_report['jvp_contraction']
    report['jvp_contraction'] = expected
    report['native_jvp'] = dict(path=str(jvp_path), sha256=hashlib.sha256(jvp_path.read_bytes()).hexdigest())
    import ctypes
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    save()
    driver = CheckpointedIntegrator(ocean.prepared, terminal_objective=lambda carry: jnp.asarray(0.0))

    report['scope'] = 'The same one-step checkpoint reverse with process-local tighter pressure admission, returning per-field input contractions instead of full carry and parameter gradients. Compare to the source-bound matching physical JVP at unchanged tolerance. Compilation/output structure differs from the original full reverse; no complete trajectory or production change is accepted.'
    report['phase'] = 'checkpoint_contracted_output'
    save()

    def reverse_contractions(carry, parameters, direction, cotangent):
        gradient, _, status = driver._reverse(carry, parameters, {}, cotangent)
        products = {name: jnp.vdot(value, getattr(direction.variables, name)) for name, value in gradient.variables.items() if value.dtype != jax.dtypes.float0}
        return products, status

    products, status = jax.jit(reverse_contractions)(initial, parameters, tangent, seed)
    jax.block_until_ready((products, status))
    host_products = {name: np.asarray(value) for name, value in products.items()}
    contraction = float(np.sum(np.asarray(list(host_products.values()), dtype=np.longdouble), dtype=np.longdouble))
    path = directory / 'checkpoint-contractions.npz'
    np.savez_compressed(path, **host_products)
    report.update(status='measured', phase='complete', field_contractions=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()), contraction=contraction, difference=contraction-expected, transpose_matches=bool(np.isclose(contraction, expected, rtol=1e-5, atol=1e-9)), reverse_status=[np.asarray(value).tolist() for value in status])
    save()
except Exception:
    report.update(status='error', error=traceback.format_exc())
    save()
    raise
