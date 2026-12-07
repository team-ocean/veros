"""Observe native Redi coefficient replay and TDMA transpose operands."""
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
        assert proof['status'] == 'passed'
        assert proof['metadata_compatibility']['before_sha256'] == digest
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
directory = root / 'geometry-native-step-redi-observer-gpu'
assert not directory.exists()
directory.mkdir()
output = directory / 'result.json'
config = dict(parent['config'], artifact_directory=str(directory))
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
save()
try:
    import ast, copy, inspect
    from veros.core.special import tdma_ as tdma_module
    original_ast = ast.parse(inspect.getsource(tdma_module.tdma))
    modified_ast = copy.deepcopy(original_ast)
    function = modified_ast.body[0]
    transpose = next(node for node in function.body if isinstance(node, ast.FunctionDef) and node.name == 'transpose_solve')
    index = next(i for i, node in enumerate(transpose.body) if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'solution' for target in node.targets))
    transpose.body.insert(index + 1, ast.parse('jax.debug.callback(observe_transpose, lower, b, upper, rhs, solution, ordered=True)').body[0])
    generated = directory / 'tdma_transpose_observer.py'
    generated.write_text(ast.unparse(ast.fix_missing_locations(modified_ast)) + '\n')
    report['transpose_records'] = []
    def observe_transpose(lower, diagonal, upper, rhs, solution):
        path = directory / ('transpose-' + str(len(report['transpose_records'])) + '.npz')
        np.savez_compressed(path, lower=np.asarray(lower), diagonal=np.asarray(diagonal), upper=np.asarray(upper), rhs=np.asarray(rhs), solution=np.asarray(solution))
        report['transpose_records'].append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        save()
    namespace = dict(vars(tdma_module), observe_transpose=observe_transpose)
    exec(compile(modified_ast, str(generated), 'exec'), namespace)
    tdma_module.tdma = namespace['tdma']
    report['controlled_override'] = dict(original_source=dict(path=tdma_module.__file__, sha256=hashlib.sha256(Path(tdma_module.__file__).read_bytes()).hexdigest()), generated_source=dict(path=str(generated),sha256=hashlib.sha256(generated.read_bytes()).hexdigest()), change='Insert a single ordered debug observer after the transpose solve. It records the four operands and returned solution. Primal solve, matvec and transpose numerical expressions are unchanged.', production_change_adopted=False)
    report['scope'] = 'Original full-state checkpoint reverse with only a process-local observer after the TDMA transpose primitive. Require the complete gradient to match the original failing gradient bitwise before interpreting observed coefficients and residuals. No numerical production change or completed case.'
    save()
    import importlib
    neutral_module = importlib.import_module('veros.core.isoneutral.isoneutral')
    neutral_package = importlib.import_module('veros.core.isoneutral')
    neutral_source = Path(neutral_module.__file__)
    kernel = copy.deepcopy(next(node for node in ast.parse(neutral_source.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == 'isoneutral_diffusion_pre'))
    last = next(i for i, node in enumerate(kernel.body) if isinstance(node, ast.Return))
    kernel.body.insert(last, ast.parse('jax.debug.callback(observe_redi, vs.K_33, sumx, sumy, ordered=True)').body[0])
    modified_kernel = ast.fix_missing_locations(ast.Module(body=[kernel], type_ignores=[]))
    generated_kernel = directory / 'redi_coefficient_observer.py'
    generated_kernel.write_text(ast.unparse(modified_kernel) + '\n')
    report['redi_records'] = []
    def observe_redi(coefficient, zonal_sum, meridional_sum):
        path = directory / ('redi-' + str(len(report['redi_records'])) + '.npz')
        np.savez_compressed(path, coefficient=np.asarray(coefficient), zonal_sum=np.asarray(zonal_sum), meridional_sum=np.asarray(meridional_sum))
        report['redi_records'].append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), phase=report.get('phase', 'initialization')))
        save()
    namespace = dict(vars(neutral_module), jax=jax, observe_redi=observe_redi)
    exec(compile(modified_kernel, str(generated_kernel), 'exec'), namespace)
    neutral_module.isoneutral_diffusion_pre = neutral_package.isoneutral_diffusion_pre = namespace['isoneutral_diffusion_pre']
    report['redi_override'] = dict(original_source=dict(path=str(neutral_source),sha256=hashlib.sha256(neutral_source.read_bytes()).hexdigest()), generated_source=dict(path=str(generated_kernel),sha256=hashlib.sha256(generated_kernel.read_bytes()).hexdigest()), change='Insert a single ordered debug observer before returning K33; numerical expressions are unchanged.')
    report['scope'] = 'Observe the native Redi coefficient and its two sums alongside TDMA transpose matrices, requiring all 124 gradient fields to reproduce the original failing execution bitwise before attribution. Distinguish coefficient replay from the downstream matrix construction. No numerical production change or complete case.'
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
    jvp_path = root / 'geometry-native-step-jvp-primal-gpu/result.json'
    jvp_report = json.loads(jvp_path.read_text())
    assert jvp_report['status'] == 'measured' and jvp_report['jvp_primal_bitwise_equal']
    assert jvp_report['parent']['sha256'] == hashlib.sha256(parent_path.read_bytes()).hexdigest()
    assert all((jvp_report['config'][key] == value for key, value in config.items() if key != 'artifact_directory'))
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
    reference_path = root / 'geometry-native-step-checkpoint-reverse-reserve-gpu/result.json'
    reference = json.loads(reference_path.read_text())['modes'][0]['gradient']
    assert hashlib.sha256(Path(reference['path']).read_bytes()).hexdigest() == reference['sha256']
    with np.load(reference['path']) as old, np.load(report['modes'][0]['gradient']['path']) as observed:
        report['gradient_replay_comparisons'] = {name: observed[name].tobytes() == old[name].tobytes() for name in old.files}
    report['observation_replay_accepted'] = all(report['gradient_replay_comparisons'].values())
    report.update(status='measured', phase='complete')
    save()
except Exception:
    report.update(status='error', error=traceback.format_exc())
    save()
    raise
