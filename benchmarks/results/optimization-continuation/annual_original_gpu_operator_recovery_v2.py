"""Recover fixed original GPU operator coefficients without a model timestep."""

import hashlib
import json
import os
from pathlib import Path
import time
import traceback

os.environ.update(JAX_PLATFORMS='cuda,cpu', XLA_PYTHON_CLIENT_PREALLOCATE='false',
                  XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1')
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax
import numpy as np
from annual_extended_native_reference_v2 import restore_model

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
SPEC_PATH = ROOT / 'annual-original-gpu-operator-recovery-v2-specification.json'
SPEC = json.loads(SPEC_PATH.read_text())
OUT = ROOT / 'annual-original-gpu-operator-recovery-v2-gpu'
OUT.mkdir(exist_ok=False)
STARTED = time.perf_counter()
report = dict(status='running', model_steps=0, AD_calls=0, pressure_solves=0, assets_read=0)


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])['sha256'] == item['sha256'], item['path']
    return Path(item['path'])


def save():
    report['seconds'] = time.perf_counter() - STARTED
    (OUT / 'result.json').write_text(json.dumps(report, indent=2) + '\n')


save()
try:
    checked(SPEC['helper'])
    report.update(producer=ref(__file__), specification=ref(SPEC_PATH), helper=SPEC['helper'])
    parent = json.loads(checked(SPEC['annual_parent']).read_text())
    local = json.loads(checked(SPEC['localization']).read_text())
    for name, digest in parent['provenance']['source_sha256'].items():
        if name.startswith('veros/'):
            assert ref(REPO / name)['sha256'] == digest, name
    frame = next(row for row in local['snapshots'] if row['input_step'] == 250)
    started = time.perf_counter()
    model, observation, callback_source = restore_model(checked(frame['arrays']), 'baseline', frame,
        parent['settings'], parent['config'], None, np.float64)
    report['state_factory_seconds'] = time.perf_counter() - started
    report['input'] = frame['arrays']
    report['settings'] = dict(model.state.settings.items())
    assert model.state.settings.enable_streamfunction and not model.state.settings.enable_partial_cells
    # Constructor evaluates only fixed coefficients; no linear solve is invoked.
    from veros.core.external.solvers.scipy_jax import JAXSciPySolver
    started = time.perf_counter()
    solver = JAXSciPySolver(model.state)
    jax.block_until_ready(solver._coefficients)
    report['coefficient_constructor_seconds'] = time.perf_counter() - started
    diagonals, offsets, mask, scale = solver._coefficients
    payload = dict(offsets=np.asarray(offsets, dtype=np.int32), boundary_mask=np.asarray(mask), rhs_scale=np.asarray(scale),
        **{'diagonal_' + str(index): np.asarray(value) for index, value in enumerate(diagonals)})
    path = OUT / 'complete-original-GPU-operator.npz'
    np.savez_compressed(path, **payload)
    report['complete_operator'] = ref(path)
    with np.load(checked(SPEC['GPU_diagonal_oracle']), allow_pickle=False) as old:
        matches = {name: bool(np.array_equal(value, old[name])) for name, value in payload.items()
                   if name.startswith('diagonal_') or name == 'offsets'}
        assert len(matches) == len(diagonals) + 1 and all(matches.values()), matches
    assert np.array_equal(payload['boundary_mask'], np.asarray(model.state.variables.isle_boundary_mask))
    assert all(np.isfinite(value).all() for value in payload.values())
    report.update(status='verified', bitwise_diagonal_offset_matches=matches,
        decision='Original native GPU fixed coefficient constructor replay matches all archivedGPU-LUdiagonals/offsets bitwise. Fullmask/rhs_scale recovered without model/AD/pressure solve or asset reads. This validates only fixedoperatorlineage; ordinary extendedreference feasibility remains separate.')
except Exception as error:
    report.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc(),
                  decision='Preserve constructor/input/source/bitwise failure and retain the explicitly qualified CPUoperator route. No model or AD rerun follows automatically.')
finally:
    save()
print(json.dumps({name: report.get(name) for name in ('status', 'seconds', 'error', 'model_steps')}), flush=True)
