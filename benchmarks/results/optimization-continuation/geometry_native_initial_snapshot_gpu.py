"""Measure control-construction memory and freeze the complete native initial carry."""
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
directory = root / 'geometry-native-initial-snapshot-gpu'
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
    import ctypes
    import pickle
    import psutil
    process = psutil.Process()

    def release():
        jax.clear_caches()
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
        return process.memory_info().rss / 2**20

    report['scope'] = 'Freeze the complete source-bound native zero-control geometry carry, parameters, tree metadata and leaf signatures. Measure retained setup/control memory after cache release. This performs no ocean step or derivative and accepts no matrix case.'
    ocean = ResearchOcean(config, CASES['geometry_trajectory'])
    jax.block_until_ready(ocean.initial)
    report['memory_mib'] = dict(setup_released=release())
    template_tree = jax.tree.structure(ocean.initial)
    report['phase'] = 'controls'
    save()
    initial, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    jax.block_until_ready((initial, parameters))
    report['memory_mib']['controls_released'] = release()
    frame = next(row['arrays'] for row in parent['tangents'] if row['boundary'] == 0)
    assert hashlib.sha256(Path(frame['path']).read_bytes()).hexdigest() == frame['sha256']
    with np.load(frame['path']) as data:
        assert all(np.array_equal(value, data['value_'+name]) for name, value in initial.variables.items() if np.issubdtype(value.dtype, np.floating))
    assert not initial.diagnostics
    leaves, tree = jax.tree.flatten(initial)
    host = {str(index): np.asarray(value) for index, value in enumerate(leaves)}
    host.update({'parameter_'+name: np.asarray(value) for name, value in parameters.items()})
    path = directory / 'initial.npz'
    np.savez_compressed(path, **host)
    tree_path = directory / 'tree.pkl'
    tree_path.write_bytes(pickle.dumps(tree, protocol=5))
    signatures = [dict(shape=list(value.shape), dtype=str(value.dtype), weak_type=bool(getattr(jax.core.get_aval(value), 'weak_type', False))) for value in leaves]
    with np.load(path) as arrays:
        restored_leaves = [jnp.asarray(arrays[str(index)].item()) if signature['weak_type'] else jnp.asarray(arrays[str(index)]) for index, signature in enumerate(signatures)]
    restored = jax.tree.unflatten(pickle.loads(tree_path.read_bytes()), restored_leaves)
    assert jax.tree.structure(restored) == tree
    for old, new, signature in zip(leaves, jax.tree.leaves(restored), signatures):
        assert old.shape == new.shape and old.dtype == new.dtype
        assert np.asarray(old).tobytes() == np.asarray(new).tobytes()
        assert bool(getattr(jax.core.get_aval(new), 'weak_type', False)) == signature['weak_type']
    report.update(status='measured', phase='complete', snapshot=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()), tree=dict(path=str(tree_path), sha256=hashlib.sha256(tree_path.read_bytes()).hexdigest()), leaf_signatures=signatures, leaf_count=len(leaves), initial_tree_matches_setup=tree == template_tree, complete_snapshot_roundtrip_bitwise=True, parameter_names=list(parameters), new_ocean_steps=0, new_ad_products=0)
    report['memory_mib']['retained_control_increment'] = report['memory_mib']['controls_released'] - report['memory_mib']['setup_released']
    save()
except Exception:
    report.update(status='error', error=traceback.format_exc())
    save()
    raise
