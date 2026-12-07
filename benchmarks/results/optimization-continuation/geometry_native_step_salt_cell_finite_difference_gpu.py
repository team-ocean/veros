"""Discriminate native derivatives on the localized single-salinity-entry ray."""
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
directory = root / 'geometry-native-step-salt-cell-finite-difference-gpu'
assert not directory.exists()
directory.mkdir()
output = directory / 'result.json'
config = dict(parent['config'], artifact_directory=str(directory))
started = time.perf_counter()
report = dict(status='running', config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()), provenance=collect(config, source_directory=directory / 'sources'), modes=[], completed_case=False, scope='Independent ordinary one-step finite differences along the original four geometry controls and direction, with the fixed saved first-window cotangent as a linear observation. Form host extended-precision paired field differences. Compare against the preserved native JVP and checkpoint VJP under their unchanged transpose tolerance. No new AD, trajectory inverse or case acceptance.')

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
    import ctypes
    jvp_path = root / 'geometry-native-step-salt-localization-unique-gpu/result.json'
    reverse_path = root / 'geometry-native-step-checkpoint-reverse-reserve-gpu/result.json'
    jvp_report = json.loads(jvp_path.read_text())
    reverse_report = json.loads(reverse_path.read_text())
    assert jvp_report['status'] == reverse_report['status'] == 'measured'
    assert len(reverse_report['modes']) == 1 and (not reverse_report['modes'][0]['transpose_matches'])
    assert jvp_report['parent']['sha256'] == reverse_report['parent']['sha256'] == hashlib.sha256(parent_path.read_bytes()).hexdigest()
    assert jvp_report['decomposition_admitted'] and jvp_report['all_partitions_additive']
    selected = jvp_report['selected']
    assert not selected['transpose_matches']
    assert hashlib.sha256(Path(selected['tangent']['path']).read_bytes()).hexdigest() == selected['tangent']['sha256']
    index = tuple(selected['index'])
    amplitude = selected['input_tangent']
    assert float(np.asarray(initial.variables.salt)[index]) == selected['initial_salinity']
    assert float(np.asarray(tangent.variables.salt)[index]) == amplitude
    expected_jvp = selected['jvp_contraction']
    expected_vjp = selected['saved_adjoint_contraction']
    gradient_reference = reverse_report['modes'][0]['gradient']
    assert hashlib.sha256(Path(gradient_reference['path']).read_bytes()).hexdigest() == gradient_reference['sha256']
    with np.load(gradient_reference['path']) as arrays:
        assert float(np.longdouble(arrays['salt'][index])*np.longdouble(amplitude)) == expected_vjp
    report.update(selected_index=list(index), input_tangent=amplitude, perturbation_kind='single_initial_salt_entry')
    report['native_products'] = [dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (jvp_path, reverse_path)]
    scales = (0.01, 0.003, 0.001, 0.0003, 0.0001, 3e-05, 1e-05, 3e-06, 1e-06, 3e-07, 1e-07, 3e-08, 1e-08, 3e-09, 1e-09, 3e-10, 1e-10, 3e-11, 1e-11, 3e-12)
    report.update(scales=list(scales), samples=[], new_ad_products=0, new_ocean_steps=0, original_rtol=1e-05, original_atol=1e-09, early_stop='Two consecutive unique strict matches to the same native product, with pair-to-pair change below one quarter of its strict tolerance and identical coarse input topology.')
    weights = {name: np.asarray(value, dtype=np.longdouble) for name, value in seed.variables.items() if value.dtype != jax.dtypes.float0}
    topology_names = ('maskT', 'maskU', 'maskV', 'maskW', 'maskZ', 'kbot')
    topology = {name: np.asarray(getattr(initial.variables, name)) for name in topology_names}
    report['scope'] = 'Ordinary one-step differences on the localized single-entry initial salinity ray, with all other carry fields and parameters held fixed. Use host extended-precision paired field differences and the unchanged strict transpose tolerance. This is a numerical partial-input diagnostic, not a physically reconstructed geometry control, full Jacobian, trajectory or case acceptance.'

    def evaluate(candidate, params):
        ocean.prepared.check_status(candidate)
        ocean.prepared.check_configuration()
        final, _ = ocean.prepared.step(candidate, parameters=params)
        ocean.prepared.check_status(final)
        fields = {name: np.asarray(value) for name, value in final.variables.items() if np.issubdtype(value.dtype, np.floating)}
        assert all((np.isfinite(value).all() for value in fields.values()))
        report['new_ocean_steps'] += 1
        return fields
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    report['phase'] = 'canonical_primal'
    save()
    baseline = evaluate(initial, parameters)
    reference_path = root / 'geometry-native-pressure-capture-gpu/result.json'
    reference = json.loads(reference_path.read_text())
    assert reference['status'] == 'measured'
    hashes = {row['field']: row['ordinary_sha256'] for row in reference['endpoint_comparisons']}
    assert all((hashlib.sha256(value.tobytes()).hexdigest() == hashes[name] for name, value in baseline.items()))
    report['canonical_primal_bitwise_equal'] = True
    report['primal_reference'] = dict(path=str(reference_path), sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest())
    for scale in scales:
        outputs = []
        topology_matches = []
        actual_input_deltas = []
        for sign in (1, -1):
            report['phase'] = str(scale) + ('_plus' if sign == 1 else '_minus')
            save()
            candidate = ocean.prepared.replace_variables(initial, salt=initial.variables.salt.at[index].add(sign*scale*amplitude))
            params = parameters
            actual_input_deltas.append(float(np.asarray(candidate.variables.salt)[index])-float(np.asarray(initial.variables.salt)[index]))
            assert all((np.array_equal(value, parameters[name]) for name, value in params.items()))
            topology_matches.append(all((np.array_equal(getattr(candidate.variables, name), value) for name, value in topology.items())))
            outputs.append(evaluate(candidate, params))
        delta = [np.sum(np.array([np.sum(weights[name] * (fields[name].astype(np.longdouble) - baseline[name].astype(np.longdouble)), dtype=np.longdouble) for name in weights], dtype=np.longdouble), dtype=np.longdouble) for fields in outputs]
        finite_difference = float((delta[0] - delta[1]) / (2 * np.longdouble(scale)))
        unique_jvp = bool(np.isclose(finite_difference, expected_jvp, rtol=1e-05, atol=1e-09))
        unique_vjp = bool(np.isclose(finite_difference, expected_vjp, rtol=1e-05, atol=1e-09))
        row = dict(scale=scale, finite_difference=finite_difference, plus_difference=float(delta[0]), minus_difference=float(delta[1]), original_rtol=1e-05, original_atol=1e-09, matches_jvp=unique_jvp, matches_vjp=unique_vjp, jvp_error=finite_difference - expected_jvp, vjp_error=finite_difference - expected_vjp, topology_bitwise_equal=all(topology_matches), jvp_remainder_plus=float(abs(delta[0] - np.longdouble(scale) * expected_jvp)), vjp_remainder_plus=float(abs(delta[0] - np.longdouble(scale) * expected_vjp)))
        row.update(actual_plus_input_delta=actual_input_deltas[0], actual_minus_input_delta=actual_input_deltas[1], nominal_input_delta=scale*amplitude)
        report['samples'].append(row)
        save()
        if len(report['samples']) >= 2:
            previous = report['samples'][-2]
            stable = abs(row['finite_difference'] - previous['finite_difference'])
            for name, product in (('jvp', expected_jvp), ('vjp', expected_vjp)):
                other = 'vjp' if name == 'jvp' else 'jvp'
                if row['matches_' + name] and previous['matches_' + name] and (not row['matches_' + other]) and (not previous['matches_' + other]) and row['topology_bitwise_equal'] and previous['topology_bitwise_equal'] and (stable < (1e-09 + 1e-05 * abs(product)) / 4):
                    report['resolved_product'] = name
                    break
            if report.get('resolved_product'):
                break
        del outputs
        gc.collect()
    report.update(status='measured', phase='complete', jvp_contraction=expected_jvp, adjoint_contraction=expected_vjp, strict_plateau_resolved=bool(report.get('resolved_product')))
    save()
except Exception:
    report.update(status='error', error=traceback.format_exc())
    save()
    raise
