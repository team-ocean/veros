"""Split the saved day15 profile error into observer and state contributions."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import traceback

os.environ.update(JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.ad_demos import fixed_grid

jax.config.update("jax_enable_x64", True)


ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "fixed-grid-observer-secant-split-specification.json"
OUTPUT = ROOT / "fixed-grid-observer-secant-split.json"
PARTIAL = {}
OWNS_OUTPUT = False


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def save_partial(stage, **values):
    PARTIAL.update(stage=stage, **values)
    OUTPUT.write_text(json.dumps(PARTIAL, indent=2) + "\n")


def clipped_unit(value):
    """Complex extension on the selected real clip branch, half weight at ties."""
    real = value.real
    return np.where(real < 0, 0, np.where(real > 1, 1,
                    np.where(real == 0, 0.5 * value,
                             np.where(real == 1, 1 + 0.5 * (value - 1), value))))


def directional_observer(base, direction, areas, edges, amplitude):
    """Differentiate independent cellwise quadrature on frozen real branches."""
    state = {name: value.astype(complex) + 1j * amplitude * direction[name] for name, value in base.items()}
    width = (state["dzt"] * state["hfacT"])[2:-2, 2:-2]
    depth = width.sum(axis=2)
    lower = -depth[..., None] + np.cumsum(width, axis=2) - width
    wet = width.real > 0
    outputs = []
    for tracer in ("temp", "salt"):
        average = state[tracer][2:-2, 2:-2]
        left, right = average[..., :-1], average[..., 1:]
        sign_left, sign_right = np.sign(left.real), np.sign(right.real)
        absolute_left, absolute_right = sign_left * left, sign_right * right
        smaller = np.where(abs(left.real) < abs(right.real), absolute_left,
                           np.where(abs(left.real) > abs(right.real), absolute_right,
                                    0.5 * (absolute_left + absolute_right)))
        mean = 0.5 * (absolute_left + absolute_right)
        cap = 1.5 * smaller
        selected = np.where(mean.real < cap.real, mean,
                            np.where(mean.real > cap.real, cap, 0.5 * (mean + cap)))
        face = np.where(left.real * right.real > 0, sign_left * selected, 0)
        face = np.where(wet[..., :-1], np.where(wet[..., 1:], face, left), right)
        q0 = np.concatenate((average[..., :1], face), axis=2)
        q1 = np.concatenate((face, average[..., -1:]), axis=2)
        middle = 3 * average - q0 - q1
        bins = []
        for top, bottom in zip(edges[:-1], edges[1:]):
            denominator = np.where(wet, width, 1)
            a = clipped_unit((-bottom - lower) / denominator)
            b = clipped_unit((-top - lower) / denominator)
            inventory = width * (q0 * (b - a) + (middle - q0) * (b*b - a*a)
                                 + (q0 - 2*middle + q1) * (b*b*b - a*a*a) / 3)
            occupied = clipped_unit((depth - top) / (bottom - top)) * (bottom - top)
            volume = np.sum(areas * occupied[None, ...], axis=(1, 2))
            total = np.sum(areas * np.sum(inventory, axis=2)[None, ...], axis=(1, 2))
            bins.append((total / volume).imag / amplitude)
        outputs.append(np.stack(bins, axis=-1))
    return np.stack(outputs)


def group_summary(value, scale):
    return dict(values=value.tolist(), scaled_group_norms=np.linalg.norm(value / scale, axis=2).tolist(),
                scaled_total_norm=float(np.linalg.norm(value / scale)))


def raw_support(base, difference, geometry, spec):
    width = (base["dzt"] * base["hfacT"])[2:-2, 2:-2]
    top = width.sum(axis=2)[..., None] - np.cumsum(width, axis=2)
    bottom = top + width
    area = geometry["regions"][1]
    rows = []
    for tracer in ("temp", "salt"):
        error = difference[tracer][2:-2, 2:-2]
        intervals = []
        for low, high in zip(spec["depth_edges_m"][:-1], spec["depth_edges_m"][1:]):
            occupied = np.maximum(np.minimum(bottom, high) - np.maximum(top, low), 0)
            volume = area[..., None] * occupied
            terms = volume * error**2
            total = float(terms.sum())
            weights = float(volume.sum())
            order = np.argsort(terms.ravel())[::-1]
            useful = order[terms.ravel()[order] > 0]
            examples = []
            for flat in useful[:spec["maximum_examples"]]:
                x, y, k = np.unravel_index(flat, terms.shape)
                examples.append(dict(halo_inclusive_index=[int(x + 2), int(y + 2), int(k)],
                                     longitude_degrees=float(geometry["xt"][x + 2]),
                                     latitude_degrees=float(geometry["yt"][y + 2]),
                                     discrepancy=float(error[x, y, k]),
                                     weighted_squared_fraction=float(terms[x, y, k] / total)))
            count99 = 0 if total == 0 else int(np.searchsorted(np.cumsum(terms.ravel()[order]), 0.99 * total) + 1)
            intervals.append(dict(depth_interval_m=[low, high], volume_weighted_RMS=float(np.sqrt(total / weights)),
                                   cells_accounting_for_99_percent=count99, examples=examples))
        rows.append(dict(tracer=tracer, intervals=intervals))
    return rows


def run():
    global OWNS_OUTPUT
    assert not OUTPUT.exists(), "Preserve earlier evidence"
    OWNS_OUTPUT = True
    started = time.perf_counter()
    spec = json.loads(SPEC_PATH.read_text())
    parent = json.loads(checked(spec["parent"]).read_text())
    PARTIAL.update(status="running", producer=ref(__file__), specification=ref(SPEC_PATH), parent=spec["parent"])
    assert parent["status"] == "measured" and parent["diagnostic_interpretation_admitted"]
    for item in spec["numerical_sources"]:
        checked(item)
    state, geometry = {}, {}
    tau = None
    for label in ("baseline", "plus", "minus"):
        record = parent["first_provisional_discrepancy"]["full_carries"][label]
        with np.load(checked(record)) as archive:
            slot = int(archive["tau"])
            if tau is None:
                tau = slot
            assert slot == tau
            state[label] = dict(temp=archive["temp"][..., slot], salt=archive["salt"][..., slot],
                                dzt=archive["dzt"], hfacT=archive["hfacT"])
        with np.load(checked(parent["geometry"][label])) as archive:
            geometry[label] = {name: archive[name] for name in ("regions", "depth_edges", "xt", "yt")}
    with np.load(checked(parent["first_provisional_discrepancy"]["full_carries"]["baseline_tangent"])) as archive:
        tangent = dict(temp=archive["temp"][..., tau], salt=archive["salt"][..., tau],
                       dzt=archive["dzt"], hfacT=archive["hfacT"])
    areas, edges = geometry["baseline"]["regions"], geometry["baseline"]["depth_edges"]
    assert all(np.array_equal(geometry[label]["regions"], areas)
               and np.array_equal(geometry[label]["depth_edges"], edges) for label in geometry)
    epsilon = spec["epsilon"]
    secant = {name: (state["plus"][name] - state["minus"][name]) / (2 * epsilon) for name in tangent}
    difference = {name: secant[name] - tangent[name] for name in tangent}
    assert all(np.isfinite(value).all() for values in (*state.values(), tangent, secant) for value in values.values())
    branch_loader = importlib.util.spec_from_file_location("saved_observer_branch_helper", checked(spec["branch_helper"]))
    branch_helper = importlib.util.module_from_spec(branch_loader)
    branch_loader.loader.exec_module(branch_helper)
    branch_data = dict(dzt=state["baseline"]["dzt"], hfacT=state["baseline"]["hfacT"],
                       temp=state["baseline"]["temp"][..., None], salt=state["baseline"]["salt"][..., None],
                       tau=np.asarray(0))
    branches = branch_helper.observer_branches(branch_data, areas, edges, spec["branch_margin_thresholds"])
    save_partial("observer_values_and_products", baseline_observer_branches=branches)
    areas_jax, edges_jax = jnp.asarray(areas), jnp.asarray(edges)

    @jax.jit
    def observe(fields):
        variables = SimpleNamespace(temp=fields["temp"][..., None], salt=fields["salt"][..., None],
                                    dzt=fields["dzt"], hfacT=fields["hfacT"], tau=0)
        return fixed_grid.observe(SimpleNamespace(variables=variables), areas_jax, edges_jax)

    arrays = {name: jnp.asarray(value) for name, value in state["baseline"].items()}
    base_value, S = jax.jvp(observe, (arrays,), ({name: jnp.asarray(value) for name, value in secant.items()},))
    second_base, T = jax.jvp(observe, (arrays,), ({name: jnp.asarray(value) for name, value in tangent.items()},))
    base_value, second_base, S, T = map(np.asarray, (base_value, second_base, S, T))
    save_partial("CPU_products_measured", CPU_S=S.tolist(), CPU_T=T.tolist(), CPU_baseline=base_value.tolist())
    assert np.array_equal(base_value, second_base)
    values = {label: np.asarray(observe({name: jnp.asarray(value) for name, value in state[label].items()}))
              for label in ("plus", "minus")}
    values["baseline"] = base_value
    recorded = parent["daily"][14]
    primal_checks = []
    for label in values:
        expected = np.asarray(recorded["profiles"][label])
        passed = bool(np.allclose(values[label], expected, rtol=spec["primal_rtol"], atol=spec["primal_atol"]))
        primal_checks.append(dict(label=label, passed=passed, maximum_absolute_error=float(np.max(abs(values[label] - expected)))))
        save_partial("CPU_GPU_primal_gates", primal_checks=primal_checks)
        assert passed, primal_checks[-1]
    GPU_tangent = np.asarray(recorded["tangent"])
    product_pass = bool(np.allclose(T, GPU_tangent, rtol=spec["product_rtol"], atol=spec["product_atol"]))
    save_partial("CPU_GPU_tangent_gate", CPU_GPU_tangent=dict(passed=product_pass,
                 maximum_absolute_error=float(np.max(abs(T - GPU_tangent)))))
    assert product_pass, np.max(abs(T - GPU_tangent))
    C = (values["plus"] - values["minus"]) / (2 * epsilon)
    C_GPU = (np.asarray(recorded["profiles"]["plus"]) - np.asarray(recorded["profiles"]["minus"])) / (2 * epsilon)
    residual = (C - T) - ((C - S) + (S - T))
    save_partial("split_identity_gate", CPU_C=C.tolist(), split_identity_maximum_absolute_error=float(np.max(abs(residual))))
    assert np.max(abs(residual)) <= spec["split_identity_atol"]
    oracle_S = directional_observer(state["baseline"], secant, areas, edges, spec["complex_amplitude"])
    oracle_T = directional_observer(state["baseline"], tangent, areas, edges, spec["complex_amplitude"])
    oracle_checks = []
    for label, actual, expected in (("S", oracle_S, S), ("T", oracle_T, T)):
        passed = bool(np.allclose(actual, expected, rtol=spec["product_rtol"], atol=spec["product_atol"]))
        oracle_checks.append(dict(label=label, passed=passed, maximum_absolute_error=float(np.max(abs(actual - expected)))))
        save_partial("independent_directional_oracle_gates", independent_frozen_branch_oracle=oracle_checks)
        assert passed, oracle_checks[-1]
    partitions = {}
    for label, active in (("tracer_fields", ("temp", "salt")), ("dzt", ("dzt",)), ("hfacT", ("hfacT",))):
        direction = {name: difference[name] if name in active else np.zeros_like(value)
                     for name, value in difference.items()}
        partitions[label] = directional_observer(state["baseline"], direction, areas, edges, spec["complex_amplitude"])
    partition_residual = sum(partitions.values()) - (S - T)
    save_partial("independent_partition_gate", partitions={label: value.tolist() for label, value in partitions.items()},
                 partition_identity_maximum_absolute_error=float(np.max(abs(partition_residual))))
    assert np.max(abs(partition_residual)) <= spec["partition_identity_atol"]
    scale = np.asarray([0.05, 0.02])[:, None, None]
    result = dict(status="measured", producer=ref(__file__), specification=ref(SPEC_PATH), parent=spec["parent"],
                  day=15, captured_slot=tau, primal_checks=primal_checks,
                  CPU_GPU_tangent=dict(passed=product_pass, maximum_absolute_error=float(np.max(abs(T - GPU_tangent)))),
                  CPU_GPU_profile_secant_maximum_error=float(np.max(abs(C - C_GPU))),
                  values={label: value.tolist() for label, value in values.items()},
                  decomposition={label: group_summary(value, scale) for label, value in
                                 (("C", C), ("S", S), ("T", T), ("C_minus_T", C - T),
                                  ("observer_nonlinearity_C_minus_S", C - S), ("state_evolution_S_minus_T", S - T))},
                  split_identity_maximum_absolute_error=float(np.max(abs(residual))),
                  independent_frozen_branch_oracle=oracle_checks,
                  baseline_observer_branches=branches,
                  state_difference_partitions={label: group_summary(value, scale) for label, value in partitions.items()},
                  partition_identity_maximum_absolute_error=float(np.max(abs(partition_residual))),
                  raw_Southern_field_support=raw_support(state["baseline"], difference, geometry["baseline"], spec),
                  raw_geometry_discrepancy={name: dict(maximum_absolute=float(np.max(abs(difference[name]))),
                                                      norm=float(np.linalg.norm(difference[name]))) for name in ("dzt", "hfacT")},
                  observer_JVP_products=2, complex_directional_observer_evaluations=5,
                  runtime=dict(python=sys.version, numpy=np.__version__, jax=jax.__version__,
                               devices=[str(device) for device in jax.devices()]),
                  new_model_steps=0, ocean_AD_calls=0, original_admission_promoted=False,
                  scope=spec["scope"], seconds=time.perf_counter() - started)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status=result["status"], output=str(OUTPUT), seconds=result["seconds"])))


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        if OWNS_OUTPUT:
            PARTIAL.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
            OUTPUT.write_text(json.dumps(PARTIAL, indent=2) + "\n")
        raise
