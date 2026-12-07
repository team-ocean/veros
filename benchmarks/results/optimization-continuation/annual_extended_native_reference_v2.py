"""Isolated ordinary native reference using wider NumPy array arithmetic."""

import ast
import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[3]
LD = np.longdouble


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm(value):
    return np.sqrt(np.sum(np.asarray(value, dtype=LD)**2, dtype=LD))


def dense_solve(matrix, rhs):
    """Pivoted small-system elimination without a binary64 LAPACK call."""
    a, b = np.asarray(matrix, dtype=LD).copy(), np.asarray(rhs, dtype=LD).copy()
    for index in range(len(b)):
        pivot = index + int(np.argmax(abs(a[index:, index])))
        assert np.isfinite(a[pivot, index]) and a[pivot, index] != 0
        a[[index, pivot]], b[[index, pivot]] = a[[pivot, index]], b[[pivot, index]]
        for row in range(index + 1, len(b)):
            scale = a[row, index] / a[index, index]
            a[row, index:] -= scale * a[index, index:]
            b[row] -= scale * b[index]
    value = np.zeros_like(b)
    for index in range(len(b) - 1, -1, -1):
        value[index] = (b[index] - np.sum(a[index, index + 1:] * value[index + 1:], dtype=LD)) / a[index, index]
    residual = np.asarray(matrix, dtype=LD) @ value - np.asarray(rhs, dtype=LD)
    scale = abs(np.asarray(matrix, dtype=LD)) @ abs(value) + abs(np.asarray(rhs, dtype=LD))
    error = np.max(abs(residual) / np.maximum(scale, np.finfo(LD).tiny)) if len(b) else LD(0)
    assert np.isfinite(value).all() and error <= 128 * np.finfo(LD).eps
    return value


class ReferenceSolvers:
    def __init__(self, operator_arrays):
        self.records = []
        self.samples = []
        self.timings = dict(TDMA_seconds=0., island_seconds=0., pressure_seconds=0., factorization_seconds=0.)
        with np.load(operator_arrays, allow_pickle=False) as a:
            self.diags = tuple(a['diagonal_' + str(index)].copy() for index in range(len(a['offsets'])))
            self.offsets = tuple(tuple(int(value) for value in pair) for pair in a['offsets'])
            self.mask, self.scale = a['boundary_mask'].copy(), a['rhs_scale'].copy()
        self.shape = self.mask.shape
        rows, cols, data = [], [], []
        flat = np.arange(self.mask.size).reshape(self.shape)
        for diagonal, (di, dj) in zip(self.diags, self.offsets):
            nx, ny = self.shape
            si, ei = min(max(di, 0), nx - 1), min(max(nx + di, 1), nx)
            sj, ej = min(max(dj, 0), ny - 1), min(max(ny + dj, 1), ny)
            target = (slice(nx - ei, nx - si), slice(ny - ej, ny - sj))
            source = (slice(si, ei), slice(sj, ej))
            rows.extend(flat[target].ravel())
            cols.extend(flat[source].ravel())
            data.extend(diagonal[target].ravel())
        self.matrix64 = sparse.coo_matrix((np.asarray(data, dtype=np.float64), (rows, cols)), shape=(flat.size, flat.size)).tocsc()
        started = time.perf_counter()
        self.lu = splu(self.matrix64)
        self.timings['factorization_seconds'] = time.perf_counter() - started
        # Compare two independently arranged actions before any solver use.
        probe = (flat % 17 - 8).astype(LD)
        np.testing.assert_allclose(self.action(probe), np.asarray(self.matrix64.astype(LD) @ probe.ravel()).reshape(self.shape),
                                   rtol=0, atol=128 * np.finfo(LD).eps * max(norm(self.action(probe)), LD(1)))

    def action(self, value, absolute=False):
        result = np.zeros(self.shape, dtype=LD)
        nx, ny = self.shape
        for diagonal, (di, dj) in zip(self.diags, self.offsets):
            si, ei = min(max(di, 0), nx - 1), min(max(nx + di, 1), nx)
            sj, ej = min(max(dj, 0), ny - 1), min(max(ny + dj, 1), ny)
            target = (slice(nx - ei, nx - si), slice(ny - ej, ny - sj))
            source = (slice(si, ei), slice(sj, ej))
            coefficient = diagonal[target].astype(LD)
            result[target] += (abs(coefficient) if absolute else coefficient) * value[source]
        return result

    def solve(self, state, rhs, x0, boundary_val=None):
        started = time.perf_counter()
        boundary = x0 if boundary_val is None else boundary_val
        value = np.where(self.mask, rhs, boundary).astype(LD) * self.scale.astype(LD)
        magnitude = max(np.max(abs(value)), np.finfo(LD).tiny)
        normalized = value / magnitude
        solution = self.lu.solve(np.asarray(normalized.ravel(), dtype=np.float64)).reshape(self.shape).astype(LD)
        wider = rhs.dtype == np.dtype(LD)
        corrections = 0
        target = (128 * np.finfo(LD).eps) if wider else (128 * np.finfo(float).eps)
        for corrections in range(7):
            residual = normalized - self.action(solution)
            component_scale = self.action(abs(solution), absolute=True) + abs(normalized)
            backward = np.max(abs(residual) / np.maximum(component_scale, np.finfo(LD).tiny))
            if backward <= target:
                break
            assert corrections < 6, 'extended barotropic refinement exhausted'
            correction_scale = max(np.max(abs(residual)), np.finfo(LD).tiny)
            correction = self.lu.solve(np.asarray((residual / correction_scale).ravel(), dtype=np.float64))
            solution += correction_scale * correction.reshape(self.shape).astype(LD)
        solution *= magnitude
        residual = self.action(solution) - value
        physical_tolerance = max(LD('1e-8'), 100 * np.finfo(float).eps * norm(value))
        assert np.isfinite(solution).all() and norm(residual) <= physical_tolerance
        self.samples.append(dict(kind='pressure', rhs=value, solution=solution, residual=residual))
        self.records.append(dict(kind='pressure', corrections=corrections, componentwise_backward_error=float(backward),
            relative_residual=float(norm(residual) / max(norm(value), np.finfo(LD).tiny)), wider=wider))
        self.timings['pressure_seconds'] += time.perf_counter() - started
        state._solver_residual_ok = True
        return solution.astype(rhs.dtype)

    def tdma(self, a, b, c, d, water_mask, edge_mask):
        started = time.perf_counter()
        assert all(value.dtype == np.dtype(LD) for value in (a, b, c, d))
        assert np.all(~water_mask[..., :-1] | water_mask[..., 1:])
        aa, bb, cc, dd = (np.where(water_mask, value, default).astype(LD)
                          for value, default in ((a, 0), (b, 1), (c, 0), (d, 0)))
        aa[edge_mask] = 0
        cc[..., -1] = 0
        cp, dp, pivots = np.zeros_like(cc), np.zeros_like(dd), np.zeros_like(bb)
        for index in range(bb.shape[-1]):
            pivot = bb[..., index] - (aa[..., index] * cp[..., index - 1] if index else 0)
            assert np.isfinite(pivot).all() and np.all(pivot > 0)
            pivots[..., index] = pivot
            cp[..., index] = cc[..., index] / pivot
            dp[..., index] = (dd[..., index] - (aa[..., index] * dp[..., index - 1] if index else 0)) / pivot
        value = np.zeros_like(dd)
        for index in range(bb.shape[-1] - 1, -1, -1):
            value[..., index] = dp[..., index] - (cp[..., index] * value[..., index + 1] if index + 1 < bb.shape[-1] else 0)
        value = np.where(water_mask, value, 0)
        residual, scale = bb * value - dd, abs(bb * value) + abs(dd)
        residual[..., 1:] += aa[..., 1:] * value[..., :-1]
        residual[..., :-1] += cc[..., :-1] * value[..., 1:]
        scale[..., 1:] += abs(aa[..., 1:] * value[..., :-1])
        scale[..., :-1] += abs(cc[..., :-1] * value[..., 1:])
        backward = np.max(abs(residual) / np.maximum(scale, np.finfo(LD).tiny))
        assert np.isfinite(value).all() and backward <= 128 * np.finfo(LD).eps
        columns = np.argwhere(np.any(water_mask, axis=-1))
        for x, y in columns[[0, len(columns) // 2, -1]] if len(columns) else []:
            start = int(np.argmax(water_mask[x, y]))
            matrix = np.diag(bb[x, y, start:]) + np.diag(aa[x, y, start + 1:], -1) + np.diag(cc[x, y, start:-1], 1)
            expected = dense_solve(matrix, dd[x, y, start:])
            np.testing.assert_allclose(value[x, y, start:], expected, rtol=1024 * np.finfo(LD).eps, atol=1e-28)
            self.samples.append(dict(kind='TDMA', matrix=matrix, rhs=dd[x, y, start:], solution=value[x, y, start:]))
        self.records.append(dict(kind='TDMA', componentwise_backward_error=float(backward), minimum_pivot=float(np.min(pivots))))
        self.timings['TDMA_seconds'] += time.perf_counter() - started
        return value

    def island(self, matrix, rhs):
        started = time.perf_counter()
        assert matrix.dtype == rhs.dtype == np.dtype(LD)
        value = dense_solve(matrix, rhs)
        self.samples.append(dict(kind='island', matrix=matrix.copy(), rhs=rhs.copy(), solution=value.copy()))
        self.records.append(dict(kind='island', size=len(rhs)))
        self.timings['island_seconds'] += time.perf_counter() - started
        return value


def callbacks(config):
    """Compile only audited ordinary callback/observation declarations."""
    from veros import veros_routine
    from veros.core.operators import at, update, safe_sqrt
    from veros.setups.global_4deg.global_4deg import GlobalFourDegreeSetup
    source = ROOT / 'benchmarks/ad_demos/research_ocean.py'
    tree = ast.parse(source.read_text())
    research = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ResearchOcean')
    constructor = next(node for node in research.body if isinstance(node, ast.FunctionDef) and node.name == '__init__')
    fields = ast.literal_eval(next(node.value for node in constructor.body if isinstance(node, ast.Assign)
                                  and any(isinstance(target, ast.Name) and target.id == 'fields' for target in node.targets)))
    simulation = next(node for node in constructor.body if isinstance(node, ast.ClassDef) and node.name == 'Simulation')
    forcing = copy.deepcopy(next(node for node in simulation.body if isinstance(node, ast.FunctionDef) and node.name == 'set_forcing'))
    balanced = copy.deepcopy(next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'balanced_surface_flux'))
    weight = next(node for node in balanced.body if isinstance(node, ast.Assign))
    assert ast.unparse(weight.value) == '(area * eligible).at[:2].set(0).at[-2:].set(0).at[:, :2].set(0).at[:, -2:].set(0)'
    weight.value = ast.parse('update(update(update(update(area * eligible, at[:2], 0), at[-2:], 0), at[:, :2], 0), at[:, -2:], 0)', mode='eval').body
    methods = [copy.deepcopy(node) for node in research.body if isinstance(node, ast.FunctionDef)
               and node.name in ('fraction', 'volume', 'upper_fraction', 'observe')]
    class Ordinary(ast.NodeTransformer):
        def visit_Import(self, node):
            if any(alias.name == 'jax.numpy' for alias in node.names):
                return None
            return node
    nodes = [Ordinary().visit(balanced), ast.ClassDef(name='ReferenceSimulation', bases=[ast.Name(id='Setup', ctx=ast.Load())],
        keywords=[], body=[forcing], decorator_list=[]), ast.ClassDef(name='ReferenceObservation', bases=[], keywords=[],
        body=[Ordinary().visit(node) for node in methods], decorator_list=[])]
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    scope = dict(__name__=__name__, Setup=GlobalFourDegreeSetup, veros_routine=veros_routine, jnp=np, at=at, update=update,
                 safe_sqrt=safe_sqrt, YEAR=360 * 86400., CP=3991.86795711963,
                 case=SimpleNamespace(response='trajectory'), config=config)
    exec(compile(module, str(source), 'exec'), scope)
    scope['ResearchOcean'] = scope['ReferenceObservation']
    return scope['ReferenceSimulation'], scope['ReferenceObservation'], fields, ast.unparse(module)


def install_extended_solvers(solvers):
    from veros import veros_kernel
    from veros.core import operators, utilities
    from veros.core.external import solve_stream
    source = ROOT / 'veros/core/external/solve_stream.py'
    tree = ast.parse(source.read_text())
    node = copy.deepcopy(next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'barotropic_velocity_update'))
    original = copy.deepcopy(node)
    changes = []
    class Replace(ast.NodeTransformer):
        def visit_Call(self, call):
            if ast.unparse(call.func) == 'npx.linalg.solve':
                changes.append(ast.unparse(call))
                call.func = ast.Name(id='reference_dense_solve', ctx=ast.Load())
            return self.generic_visit(call)
    node = Replace().visit(node)
    assert changes == ['npx.linalg.solve(vs.line_psin[1:, 1:], line_forc[1:])']
    restored = copy.deepcopy(node)
    class Restore(ast.NodeTransformer):
        def visit_Name(self, name):
            if name.id == 'reference_dense_solve':
                return ast.parse('npx.linalg.solve', mode='eval').body
            return name
    assert ast.dump(Restore().visit(restored), include_attributes=False) == ast.dump(original, include_attributes=False)
    scope = dict(solve_stream.__dict__, reference_dense_solve=solvers.island)
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(module, str(source), 'exec'), scope)
    solve_stream.barotropic_velocity_update = scope['barotropic_velocity_update']
    operators.solve_tridiagonal = utilities.solve_tridiagonal = solvers.tdma
    return ast.unparse(module)


def restore_model(snapshot, label, frame, settings, config, solvers, dtype):
    from veros import runtime_settings
    from veros.variables import Variable, manifest_metadata
    from veros import diagnostics
    object.__setattr__(runtime_settings, 'float_type', np.dtype(dtype).name)
    Simulation, Observation, fields, source = callbacks(config)
    model = Simulation()
    state = model.state
    with state.settings.unlock():
        model.set_parameter(state)
        state.settings.update(settings)
    with np.load(snapshot, allow_pickle=False) as saved:
        assert state._variables is None
        state._dimensions['isle'] = saved[label + '_isle'].shape[0]
        for name, (units, dims) in fields.items():
            state.var_meta[name] = Variable(name, dims, units)
        state.initialize_variables()
        expected = {key[len(label) + 1:] for key in saved.files if key.startswith(label + '_')
                    and not key.startswith(label + '_diagnostic_') and not key.startswith(label + '_parameter_')
                    and not key.startswith(label + '_carry_')}
        assert set(state.variables.fields()) == expected
        with state.variables.unlock():
            for name in state.variables.fields():
                original = saved[label + '_' + name]
                setattr(state.variables, name, original.astype(dtype) if original.dtype.kind == 'f' else original.copy())
                assert np.array_equal(np.asarray(getattr(state.variables, name)).astype(original.dtype), original), name
        state._diagnostics = diagnostics.create_default_diagnostics(state)
        for diagnostic, schema in frame['diagnostic_fields'][label].items():
            item = state.diagnostics[diagnostic]
            item.sampling_frequency = item.output_frequency = None
            if diagnostic == 'overturning':
                item.extra_dimensions = dict(sigma=saved[label + '_diagnostic_overturning_sigma'].size)
            item.var_meta = manifest_metadata(copy.deepcopy(item.var_meta), state.settings)
            item.initialize_variables(state)
            assert set(item.variables.fields()) == set(schema)
            for name in schema:
                original = saved[label + '_diagnostic_' + diagnostic + '_' + name]
                setattr(item.variables, name, original.astype(dtype) if original.dtype.kind == 'f' else original.copy())
                assert np.array_equal(np.asarray(getattr(item.variables, name)).astype(original.dtype), original)
        for diagnostic in state.diagnostics.values():
            diagnostic.sampling_frequency = diagnostic.output_frequency = None
        for name in ('failure_code', 'failed_iteration'):
            setattr(state, '_reference_' + name, saved[label + '_carry_' + name].copy())
        parameters = {key[len(label + '_parameter_'):]: saved[key].astype(dtype)
                      for key in saved.files if key.startswith(label + '_parameter_')}
    state._settings = state.settings._with_parameters(parameters)
    state._linear_solver = solvers
    state._forcing_inputs = {}
    state._solver_residual_ok = True
    model._setup_done = True
    observation = Observation()
    observation.sim = model
    variables = state.variables
    longitude = (variables.xt[2:-2] + 180) % 360 - 180
    latitude = variables.yt[2:-2]
    observation.north = ((longitude[:, None] > -80) & (longitude[:, None] < 20)
                         & (latitude[None, :] > 15) & (latitude[None, :] < 65))
    observation.south = np.broadcast_to((latitude[None, :] > -65) & (latitude[None, :] < -30), observation.north.shape)
    observation.section = int(np.argmin(abs(variables.yu - 26)))
    observation.drake = int(np.argmin(abs((variables.xu + 180) % 360 - 180 + 68)))
    observation.atlantic = (longitude > -80) & (longitude < 20)
    observation.drake_latitudes = (latitude > -63) & (latitude < -53)
    observation.observation_scales = np.concatenate((np.tile(np.concatenate((np.full(settings['nz'], .05, dtype=dtype),
        np.full(settings['nz'], .02, dtype=dtype))), 2), np.array([1e21, 1e14, 1e6, 1e6], dtype=dtype)))
    return model, observation, source
