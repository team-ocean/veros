"""Test a native Redi directional-sum barrier without backend optimization changes."""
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
    if name == 'benchmarks/ad_demos/provenance.py':
        proof = json.loads((root / 'geometry-history-probe-verification.json').read_text())
        assert proof['status'] == 'passed' and proof['metadata_compatibility']['before_sha256'] == digest
        assert proof['metadata_compatibility']['after_sha256'] == hashlib.sha256(Path(name).read_bytes()).hexdigest()
        assert proof['metadata_compatibility']['matches_controlled_function_ast']
    elif not name.endswith('/triage.py'):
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
directory = root / 'geometry-native-step-redi-sum-barrier-gpu'
assert not directory.exists()
directory.mkdir()
output = directory / 'result.json'
config = dict(parent['config'], artifact_directory=str(directory), xla_flags=os.environ['XLA_FLAGS'], execution_variant=parent['config']['execution_variant'] + '_redi_sum_barrier')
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
report['scope'] = 'Original numerical pressure policy with XLA backend optimization level zero. Compare its one-step ordinary/JVP fields and tangent against the original native products before considering a matching reverse diagnostic. Record compilation and resource costs. No original trajectory gate or production setting is accepted.'
assert jax.default_backend() == 'gpu'
save()
try:
    import ast, copy, importlib
    neutral_module = importlib.import_module('veros.core.isoneutral.isoneutral')
    neutral_package = importlib.import_module('veros.core.isoneutral')
    source = Path(neutral_module.__file__)
    kernel = copy.deepcopy(next(node for node in ast.parse(source.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == 'isoneutral_diffusion_pre'))
    index = next(i for i, node in enumerate(kernel.body) if isinstance(node, ast.Assign) and any(isinstance(target, ast.Attribute) and target.attr == 'K_33' for target in node.targets))
    kernel.body.insert(index, ast.parse('sumx, sumy = jax.lax.optimization_barrier((sumx, sumy))').body[0])
    modified = ast.fix_missing_locations(ast.Module(body=[kernel], type_ignores=[]))
    generated = directory / 'redi_directional_sum_barrier.py'
    generated.write_text(ast.unparse(modified) + '\n')
    namespace = dict(vars(neutral_module), jax=jax)
    exec(compile(modified, str(generated), 'exec'), namespace)
    neutral_module.isoneutral_diffusion_pre = neutral_package.isoneutral_diffusion_pre = namespace['isoneutral_diffusion_pre']
    report['controlled_override'] = dict(original_source=dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest()), generated_source=dict(path=str(generated),sha256=hashlib.sha256(generated.read_bytes()).hexdigest()), change='One identity barrier on the directional sumx and sumy arrays immediately before combining K33. No debug observer, equation or compiler flag changes.', production_change_adopted=False)
    report['scope'] = 'Test the process-local Redi directional-sum identity barrier with the original native ordinary/JVP, all 124 saved primal/tangent fields and full checkpoint reverse. This is a candidate numerical execution remedy and does not accept the full geometry program.'
    save()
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
    report['phase'] = 'ordinary_step'
    save()
    ordinary = step(initial, parameters)
    jax.block_until_ready(ordinary)
    ocean.prepared.check_status(ordinary)
    import ctypes
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    jvp = jax.jit(lambda c, p, dc, dp: jax.jvp(step, (c, p), (dc, dp)))
    report['phase'] = 'jvp'
    save()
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
    save()
    path = directory / 'step-jvp.npz'
    save_gradient(path, propagated)
    report.update(status='measured', phase='complete', tangent=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()), new_ocean_steps=2, jvp_primal_bitwise_equal=all((row['bitwise_equal'] for row in report['jvp_primal_comparisons'])))
    save()
    report.update(status='running', phase='native_reverse')
    del ordinary, primal, propagated
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    driver = CheckpointedIntegrator(ocean.prepared, terminal_objective=lambda carry: jnp.asarray(0.0))
    gradient, parameter_gradient, status = driver._reverse(initial, parameters, {}, seed)
    jax.block_until_ready(gradient)
    assert int(status[0]) == 0
    path = directory / 'checkpoint-gradient.npz'
    save_gradient(path, gradient)
    contraction = dot(gradient, tangent)
    report['native_reverse'] = dict(contraction=contraction, jvp=expected, transpose_matches=bool(np.isclose(contraction,expected,rtol=1e-5,atol=1e-9)), gradient=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    report.update(status='measured', phase='complete')
    save()
except Exception:
    report.update(status='error', error=traceback.format_exc())
    save()
    raise
