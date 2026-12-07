"""Verify the completed saved GPU operator after its JSON driver failed."""

import ast
import hashlib
from importlib import metadata
import json
from pathlib import Path
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
SPEC_PATH = ROOT / 'annual-original-gpu-operator-saved-v3-specification.json'
SPEC = json.loads(SPEC_PATH.read_text())
STARTED = time.perf_counter()
report = dict(status='running', model_steps=0, AD_calls=0, pressure_solves=0,
              constructor_replays=0, new_GPU_calls=0, checks=[])


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])['sha256'] == item['sha256'], item['path']
    return Path(item['path'])


def scalar(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(type(value).__name__)


def check(name, condition, detail):
    report['checks'].append(dict(name=name, passed=bool(condition), detail=detail))
    assert condition, name


try:
    report.update(producer=ref(__file__), specification=ref(SPEC_PATH),
        failed_driver=SPEC['failed_driver'], failed_guard=SPEC['failed_guard'], failed_log=SPEC['failed_log'],
        complete_original_GPU_operator=SPEC['complete_operator'])
    primary_spec = json.loads(checked(SPEC['primary_specification']).read_text())
    primary = json.loads(checked(SPEC['failed_driver']).read_text())
    guard = json.loads(checked(SPEC['failed_guard']).read_text())
    log = checked(SPEC['failed_log']).read_text()
    producer_path, helper_path = (checked(primary_spec[name]) for name in ('producer', 'helper'))
    parent = json.loads(checked(primary_spec['annual_parent']).read_text())
    local = json.loads(checked(primary_spec['localization']).read_text())
    frame = next(row for row in local['snapshots'] if row['input_step'] == 250)
    check('original JSON failure retained', primary['status'] == 'running' and guard['status'] == 'error'
        and guard['returncode'] == 1 and 'Object of type ndarray is not JSON serializable' in log
        and "when serializing dict item 'kappaH_0'" in log, dict(primary_status=primary['status'], guard=guard))
    check('original zero-model failure counters', all(primary[name] == 0 for name in
        ('model_steps', 'AD_calls', 'pressure_solves', 'assets_read')), True)
    production = {}
    for name, expected in parent['provenance']['source_sha256'].items():
        if name.startswith('veros/'):
            production[name] = ref(REPO / name)['sha256'] == expected
    check('all production sources identical to original annual', all(production.values()), production)
    producer_tree = ast.parse(producer_path.read_text())
    calls = [ast.unparse(node.func) for node in ast.walk(producer_tree) if isinstance(node, ast.Call)]
    prohibited = [name for name in calls if name.split('.')[-1] in ('step', 'advance', 'setup', 'solve', 'jvp', 'vjp')]
    check('constructor-only producer call graph', not prohibited and calls.count('JAXSciPySolver') == 1
        and calls.count('restore_model') == 1 and calls.count('np.savez_compressed') == 1,
        dict(prohibited_calls=prohibited, native_constructor_calls=calls.count('JAXSciPySolver'),
             source=primary_spec['producer'], helper=primary_spec['helper']))
    text = producer_path.read_text()
    check('constructor result is source of saved tuple', "jax.block_until_ready(solver._coefficients)" in text
        and "diagonals, offsets, mask, scale = solver._coefficients" in text
        and "rhs_scale=np.asarray(scale)" in text, True)
    check('reported GPU dispatch', 'Using computational backend jax on gpu' in log
        and "configure('gpu')" in text, True)
    versions = {name: metadata.version(name) for name in ('jax', 'jaxlib', 'numpy', 'scipy')}
    check('current installed numerical versions match original annual', all(value == parent['provenance']['versions'][name]
        for name, value in versions.items()), versions)
    with np.load(checked(SPEC['complete_operator']), allow_pickle=False) as a, np.load(checked(primary_spec['GPU_diagonal_oracle']), allow_pickle=False) as old:
        count = len(a['offsets'])
        expected = {'offsets', 'boundary_mask', 'rhs_scale'} | {'diagonal_' + str(index) for index in range(count)}
        check('complete fixed coefficient tuple', set(a.files) == expected, sorted(a.files))
        matches = {name: bool(np.array_equal(a[name], old[name])) for name in expected
                   if name == 'offsets' or name.startswith('diagonal_')}
        check('all original GPU diagonals and offsets bitwise', all(matches.values()), matches)
        shape = a['boundary_mask'].shape
        check('mask/scale/diagonal shape and precision', a['boundary_mask'].dtype == np.dtype(bool)
            and a['offsets'].dtype == np.dtype('int32') and all(a[name].shape == shape and a[name].dtype == np.dtype('float64')
            for name in expected if name not in ('boundary_mask', 'offsets')), dict(shape=shape, diagonal_count=count))
        check('all coefficient arrays finite', all(np.isfinite(a[name]).all() for name in a.files), True)
        with np.load(checked(frame['arrays']), allow_pickle=False) as input_arrays:
            check('boundary mask equals original complete input bitwise', np.array_equal(a['boundary_mask'],
                input_arrays['baseline_isle_boundary_mask']), frame['arrays'])
        scale, diagonal = (a[name].astype(np.longdouble) for name in ('rhs_scale', 'diagonal_0'))
        # Native Jacobi S=1/(D+eps), so SD+eps*S=1 up to binary64 arithmetic.
        identity_residual = np.max(abs(diagonal + np.longdouble(float(1e-20)) * scale - 1))
        identity_bound = 8 * np.finfo(float).eps * max(np.max(abs(diagonal)), np.max(abs(np.longdouble(float(1e-20)) * scale)), 1)
        check('native Jacobi row-scale consistency', np.all(scale != 0) and identity_residual <= identity_bound,
            dict(maximum_residual=float(identity_residual), bound=float(identity_bound), minimum_scale=float(np.min(scale)), maximum_scale=float(np.max(scale))))
        check('fixed boundary row scale', np.all(a['rhs_scale'][~a['boundary_mask']] == 1), True)
    report.update(status='verified_saved_operator', runtime_lineage=dict(original_GPU_log=SPEC['failed_log'],
        original_source_constructor=primary_spec['producer'], factory=primary_spec['helper'], numerical_versions=versions),
        decision='The completed raw full originalGPUoperator is verified from saved evidence. V2 driver JSON serialization failure remains preserved; no constructor/model/AD/solver was rerun. Bind this exact artifact in a new ordinary-reference preflight specification. No annual derivative or public extendedprecision support follows.')
except Exception as error:
    report.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
report['seconds'] = time.perf_counter() - STARTED
destination = ROOT / 'annual-original-gpu-operator-saved-v3.json'
assert not destination.exists()
destination.write_text(json.dumps(report, indent=2, default=scalar) + '\n')
print(json.dumps({name: report.get(name) for name in ('status', 'seconds', 'error')}, default=scalar), flush=True)
