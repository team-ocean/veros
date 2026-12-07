"""Bounded physical-front-width intervention for passage adjustment."""

import ast
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.65",
                  XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos import passage_response
from benchmarks.ad_demos.provenance import collect
from passage_pressure_override import install

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "passage-smooth-front-specification.json"
SPEC = json.loads(SPEC_PATH.read_text())
DIRECTORY = ROOT / "passage-smooth-front-gpu"
DIRECTORY.mkdir(exist_ok=False)
STARTED = time.perf_counter()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


REPORT = dict(status="running", producer=ref(__file__), specification=ref(SPEC_PATH),
              provenance=collect(dict(setup="passage_smooth_front_v1"), source_directory=DIRECTORY / "sources"),
              runs=[], checks=[], ordinary_steps=0, AD_calls=0, optimized=False, completed_matrix_case=False)


def save():
    REPORT["seconds"] = time.perf_counter() - STARTED
    (DIRECTORY / "result.json").write_text(json.dumps(REPORT, indent=2) + "\n")


def check(name, passed, detail):
    REPORT["checks"].append(dict(name=name, passed=bool(passed), detail=detail))
    save()
    assert passed, name


def snapshot(label, variables):
    path = DIRECTORY / (label + ".npz")
    np.savez_compressed(path, **{name: np.asarray(value) for name, value in variables.items()})
    return ref(path)


ORIGINAL_INITIAL_TRACERS = passage_response.initial_tracers


def smooth_initial_tracers(variables, *, contrast_k=1.0, vertical_gradient=0.002):
    """Use exact averages of the specified compact C2 horizontal front."""
    vs = variables

    def primitive(x):
        t = (x - 45_000.0) / 40_000.0
        q = jnp.clip(t, 0, 1)
        return 40_000.0 * (q**6 - 3 * q**5 + 2.5 * q**4 + jnp.maximum(t - 1, 0)) - x / 2

    anomaly = (primitive(vs.xt + vs.dxt / 2) - primitive(vs.xt - vs.dxt / 2)) / vs.dxt
    values = ORIGINAL_INITIAL_TRACERS(vs, contrast_k=0, vertical_gradient=vertical_gradient)
    values["temp"] = values["temp"] + contrast_k * anomaly[:, None, None, None] * vs.maskT[..., None]
    return values


def factory():
    tree = ast.parse(Path(passage_response.__file__).read_text())
    original = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "simulation")
    candidate = copy.deepcopy(original)
    candidate.args.kwonlyargs.append(ast.arg(arg="vertical_refinement"))
    candidate.args.kw_defaults.append(ast.Constant(value=None))
    index = next(i for i, node in enumerate(candidate.body) if isinstance(node, ast.Assign)
                 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "layer")
    candidate.body[index:index] = ast.parse("""
if vertical_refinement is None:
    vertical_refinement = refinement
if vertical_refinement not in (1, 2, 4):
    raise ValueError('Use vertical refinement 1, 2 or 4')
""").body
    replacements = {"LAYER_M / refinement": "LAYER_M / vertical_refinement", "NZ * r": "NZ * vertical_refinement"}

    class Replace(ast.NodeTransformer):
        def __init__(self, mapping):
            self.mapping = {ast.dump(ast.parse(a, mode="eval").body): ast.parse(b, mode="eval").body
                            for a, b in mapping.items()}
            self.count = 0

        def visit_BinOp(self, node):
            key = ast.dump(node)
            if key in self.mapping:
                self.count += 1
                return copy.deepcopy(self.mapping[key])
            return self.generic_visit(node)

    transform = Replace(replacements)
    candidate = transform.visit(candidate)
    assert transform.count == 3
    restored = Replace({b: a for a, b in replacements.items()}).visit(copy.deepcopy(candidate))
    restored.args.kwonlyargs.pop()
    restored.args.kw_defaults.pop()
    del restored.body[index:index + 2]
    assert ast.dump(restored) == ast.dump(original)
    source = ast.fix_missing_locations(ast.Module(body=[candidate], type_ignores=[]))
    path = DIRECTORY / "independent_resolution_setup.py"
    path.write_text(ast.unparse(source) + "\n")
    prior_source = checked(SPEC["axis_factory"])
    assert ast.dump(ast.parse(prior_source.read_text())) == ast.dump(source)
    namespace = dict(vars(passage_response), initial_tracers=smooth_initial_tracers)
    exec(compile(source, str(path), "exec"), namespace)
    REPORT["setup_transform"] = dict(original=ref(passage_response.__file__), variant=ref(path),
        restored_AST_identical=True, prior_axis_factory_AST_identical=True,
        initialization_override="Process-local initial_tracers binding only; producer archives its exact compact-front primitive.")
    return namespace["simulation"]


def independent_initial_check(vs):
    # Gauss quadrature integrates the degree-five physical field independently
    # of the producer's antiderivative and JAX arithmetic.
    nodes, weights = (value.astype(np.longdouble) for value in np.polynomial.legendre.leggauss(4))
    x = np.asarray(vs.xt, dtype=np.longdouble)
    dx = np.asarray(vs.dxt, dtype=np.longdouble)
    anomaly = []
    for center, width in zip(x, dx):
        left, right = center - width / 2, center + width / 2
        boundaries = sorted([left, right] + [np.longdouble(edge) for edge in (45_000, 85_000) if left < edge < right])
        integral = np.longdouble(0)
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            points = (lo + hi) / 2 + nodes * (hi - lo) / 2
            t = np.clip((points - 45_000) / 40_000, 0, 1)
            values = 6 * t**5 - 15 * t**4 + 10 * t**3 - np.longdouble("0.5")
            integral += (hi - lo) / 2 * np.sum(weights * values)
        anomaly.append(integral / width)
    anomaly = np.asarray(anomaly, dtype=np.longdouble)
    thickness = np.asarray(vs.dzt, dtype=np.longdouble) * np.asarray(vs.hfacT, dtype=np.longdouble)
    top = -np.asarray(vs.ht, dtype=np.longdouble)[..., None] + np.cumsum(thickness, axis=2)
    center = top - thickness / 2
    mask = np.asarray(vs.maskT)
    expected = (10 + anomaly[:, None, None] + np.longdouble("0.002") * center) * mask
    actual = np.asarray(vs.temp)
    maximum = float(np.max(abs(actual[2:-2, 2:-2] - expected[2:-2, 2:-2, :, None])))
    check("independent physical cell averages", maximum <= 5e-14, dict(maximum_absolute_k=maximum))
    volume = np.asarray(vs.area_t, dtype=np.longdouble)[..., None] * thickness
    inventory = [float(np.sum((np.asarray(getattr(vs, name)[..., vs.tau], dtype=np.longdouble)
                               * volume)[2:-2, 2:-2])) for name in ("temp", "salt")]
    return inventory, anomaly


save()
try:
    parent = json.loads(checked(SPEC["axis_report"]).read_text())
    assert parent["status"] == "measured"
    for name, digest in parent["provenance"]["source_sha256"].items():
        if name.startswith("veros/") or name in ("benchmarks/ad_demos/passage_response.py", "benchmarks/ad_demos/passage_pressure.py"):
            assert ref(name)["sha256"] == digest, name
    REPORT["pressure_override"] = install(DIRECTORY)
    assert REPORT["pressure_override"]["helper"] == SPEC["pressure_helper"]
    assert REPORT["pressure_override"]["installer"] == SPEC["pressure_installer"]
    simulation = factory()
    for horizontal in (2, 4):
        reference = next(row for row in parent["runs"] if row["horizontal_refinement"] == horizontal
                         and row["vertical_refinement"] == 2)
        checked(reference["initial"])
        checked(reference["endpoint"])
        model = simulation(refinement=horizontal, vertical_refinement=2, time_refinement=4)
        state, vs = model.state, model.state.variables
        check("declared linear-EOS physical scope", state.settings.eq_of_state_type == 1
              and state.settings.enable_partial_cells and not state.settings.enable_conserve_energy
              and state.settings.dt_tracer == 75, dict(horizontal_refinement=horizontal))
        inventory, independent_anomaly = independent_initial_check(vs)
        discrepancy = np.max(abs(np.asarray(inventory) / np.asarray(reference["initial_inventory"]) - 1))
        check("matched original physical inventories", discrepancy <= 1e-13,
              dict(inventory=inventory, original=reference["initial_inventory"], relative_discrepancy=float(discrepancy)))
        with np.load(checked(reference["initial"]), allow_pickle=False) as original:
            unchanged = {name: bool(np.array_equal(np.asarray(getattr(vs, name)), original[name]))
                         for name in ("maskT", "maskU", "maskV", "hfacT", "hfacU", "hfacV", "ht", "hu", "hv",
                                      "dxt", "dyt", "dzt", "xt", "yt", "zt", "zw", "salt", "u", "v", "w", "psi")}
        check("matched physical geometry and unchanged initial momentum", all(unchanged.values()), unchanged)
        row = dict(horizontal_refinement=horizontal, vertical_refinement=2, dt_seconds=75,
                   settings=dict(state.settings.items()), initial=snapshot(f"h{horizontal}-initial", vs),
                   initial_inventory=inventory, sharp_control=reference, samples=[])
        REPORT["runs"].append(row)
        import importlib
        pressure_module = importlib.import_module("veros.core.external.solve_pressure")
        forcing_update, forcing = pressure_module.prepare_forcing(state)
        path = DIRECTORY / f"h{horizontal}-hydrostatic.npz"
        np.savez_compressed(path, p_hydro=np.asarray(forcing_update.p_hydro), du=np.asarray(forcing_update.du),
                            dv=np.asarray(forcing_update.dv), forcing=np.asarray(forcing))
        row["hydrostatic"] = ref(path)
        shared_height = np.asarray(vs.dzt, dtype=np.longdouble) * np.asarray(vs.hfacU, dtype=np.longdouble)
        mean_depth = shared_height[2:-2, 2:-2] / 2 - np.asarray(vs.zw, dtype=np.longdouble)
        expected_force = np.zeros_like(np.asarray(forcing_update.du), dtype=np.longdouble)
        expected_force[2:-2, 2:-2, :, int(vs.tau)] = (
            np.longdouble(str(state.settings.grav)) * np.longdouble("0.000167")
            * (independent_anomaly[3:-1] - independent_anomaly[2:-2])[:, None, None] * mean_depth
            / np.asarray(vs.dxu[2:-2, None, None], dtype=np.longdouble) * np.asarray(vs.maskU[2:-2, 2:-2]))
        force_pass = np.allclose(np.asarray(forcing_update.du), expected_force, rtol=1e-12, atol=1e-12)
        force_pass = force_pass and np.allclose(np.asarray(forcing_update.dv), 0, rtol=0, atol=1e-12)
        check("independent initial hydrostatic pressure force", force_pass,
              dict(maximum_absolute_u_acceleration_error_m_s2=float(np.max(abs(np.asarray(forcing_update.du) - expected_force)))))
        prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
        carry = prepared.pack(state)
        volume = vs.area_t[2:-2, 2:-2, None] * vs.dzt * vs.hfacT[2:-2, 2:-2]

        @jax.jit
        def metrics(carry):
            vs = carry.variables
            inventories = jnp.stack([jnp.sum(getattr(vs, name)[2:-2, 2:-2, :, vs.tau] * volume)
                                     for name in ("temp", "salt")])
            u = jnp.max(abs(vs.u[2:-2, 2:-2, :, vs.tau]) / vs.dxt[2:-2, None, None])
            v = jnp.max(abs(vs.v[2:-2, 2:-2, :, vs.tau]) / vs.dyt[None, 2:-2, None])
            wet = vs.maskW[2:-2, 2:-2]
            dz = vs.dzt * jnp.where(wet, vs.hfacT[2:-2, 2:-2], 1)
            w = jnp.max(abs(vs.w[2:-2, 2:-2, :, vs.tau]) * wet / dz)
            return jnp.concatenate((inventories, jnp.array([jnp.maximum(jnp.maximum(u, v), w) * 75])))

        for index in range(192):
            previous = carry.variables.psi[..., carry.variables.tau]
            carry, _ = prepared.step(carry)
            prepared.check_status(carry)
            REPORT["ordinary_steps"] += 1
            assert REPORT["ordinary_steps"] <= 384
            numbers = np.asarray(metrics(carry))
            drift = abs(numbers[:2] / np.asarray(inventory) - 1)
            assert np.isfinite(numbers).all() and numbers[2] <= .5 and np.max(drift) <= 1e-12
            flow = np.asarray(passage_response.diagnostics(carry.variables, refinement=horizontal,
                              dt_seconds=75, previous_pressure=previous))
            balance = abs(flow[2] + flow[4])
            assert np.isfinite(flow).all() and balance <= 1e-5 * max(flow[0], flow[1], abs(flow[4]), 1e-6)
            row["samples"].append(dict(step=index + 1, flow_sv=flow.tolist(), CFL=float(numbers[2]),
                                       inventory_relative_drift=drift.tolist(), storage_residual_sv=float(balance)))
            if (index + 1) % 16 == 0:
                save()
        row.update(endpoint=snapshot(f"h{horizontal}-endpoint", carry.variables), flow_sv=row["samples"][-1]["flow_sv"])
        row["device_memory"] = jax.devices("gpu")[0].memory_stats()
        assert row["device_memory"]["peak_bytes_in_use"] <= SPEC["budget"]["maximum_active_gpu_bytes"]
        save()
        del model, state, vs, prepared, carry, metrics, volume, forcing_update, forcing
        jax.clear_caches()
        gc.collect()
    left, right = (np.asarray(row["flow_sv"])[[0, 1, 3]] for row in REPORT["runs"])
    error = abs((left - right) / right)
    REPORT.update(status="measured", smooth_front_relative_errors=error.tolist(),
                  smooth_front_ten_percent_screen=bool(np.all(error <= .1)),
                  decision="Evaluate the new fixed physical front separately from retained sharp-front failures. No optimizer, original matrix promotion or continuum-convergence claim.")
except Exception as error:
    REPORT.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
finally:
    save()
print(json.dumps(dict(status=REPORT["status"], seconds=REPORT["seconds"])), flush=True)
