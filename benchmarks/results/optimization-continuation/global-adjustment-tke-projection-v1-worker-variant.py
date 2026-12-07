"""Observe the native implicit TKE solve at two archived phase-zero columns."""

import ast
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import traceback
from types import FunctionType

import numpy as np

from global_adjustment_phase_zero_v2 import ROOT, launch, references
from passage_prescribed_density_runtime_v1 import checked, ref
from published_directional_ordinary_v1 import write

PREFIX = "global-adjustment-tke-projection-v1"
SPECIFICATION = ROOT / (PREFIX + "-specification.json")


def install_observer(spec, directory, source_hash, columns, receive):
    import jax
    import jax.numpy as jnp

    module = importlib.import_module("veros.core.tke")
    source = Path(module.__file__).resolve()
    assert ref(source)["sha256"] == source_hash
    original = next(node for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "integrate_tke_kernel")
    candidate = copy.deepcopy(original)
    update_index = next(i for i, statement in enumerate(candidate.body) if isinstance(statement, ast.Assign)
        and ast.unparse(statement.value).startswith("update(vs.tke, at[2:-2, 2:-2, :, vs.taup1], npx.where(water_mask, sol,"))
    assert "solve_implicit" in ast.unparse(candidate.body[update_index - 1])
    observer = ast.parse("""
jax.debug.callback(record_column, dict(
    a=a_tri[rows_x, rows_y], b=b_tri[rows_x, rows_y], c=c_tri[rows_x, rows_y],
    rhs=d_tri[rows_x, rows_y], b_edge=b_tri_edge[rows_x, rows_y],
    water=water_mask[rows_x, rows_y], edge=edge_mask[rows_x, rows_y], solution=sol[rows_x, rows_y],
    nominal_width=nominal_width[rows_x + 2, rows_y + 2], width=interior_width[rows_x, rows_y], dzt=vs.dzt,
    input_tke=vs.tke[rows_x + 2, rows_y + 2, :, vs.tau], forcing=forc[rows_x + 2, rows_y + 2],
    kappaM=vs.kappaM[rows_x + 2, rows_y + 2], sqrttke=vs.sqrttke[rows_x + 2, rows_y + 2],
    mxl=vs.mxl[rows_x + 2, rows_y + 2], surface_forcing=vs.forc_tke_surface[rows_x + 2, rows_y + 2],
    K_diss_v=vs.K_diss_v[rows_x + 2, rows_y + 2], P_diss_v=vs.P_diss_v[rows_x + 2, rows_y + 2],
    P_diss_adv=vs.P_diss_adv[rows_x + 2, rows_y + 2], P_diss_nonlin=vs.P_diss_nonlin[rows_x + 2, rows_y + 2],
    eke_diss_tke=vs.eke_diss_tke[rows_x + 2, rows_y + 2], eke_diss_iw=vs.eke_diss_iw[rows_x + 2, rows_y + 2],
    K_diss_bot=vs.K_diss_bot[rows_x + 2, rows_y + 2], iteration=vs.itt, tau=vs.tau))
""").body[0]
    candidate.body.insert(update_index, observer)
    restored = copy.deepcopy(candidate)
    del restored.body[update_index]
    assert ast.dump(restored) == ast.dump(original)
    code = ast.fix_missing_locations(ast.Module(body=[candidate], type_ignores=[]))
    path = directory / "observed_integrate_tke.py"
    path.write_text(ast.unparse(code) + "\n")
    selected = np.asarray(columns)
    namespace = {**vars(module), "jax": jax, "record_column": receive,
        "rows_x": jnp.asarray(selected[:, 0]), "rows_y": jnp.asarray(selected[:, 1])}
    exec(compile(code, str(path), "exec"), namespace)
    module.integrate_tke_kernel = namespace["integrate_tke_kernel"]
    return dict(original=ref(source), observer=ref(path), restored_AST_identical=True, observed_payload_limit=spec["budget"]["payload_bytes"])


def select_columns(spec):
    sealed = json.loads(checked(spec["phase_decision"]).read_text())
    path = checked(spec["phase_arrays"])
    assert spec["phase_arrays"]["sha256"] == sealed["sources"][str(path.relative_to(ROOT))]
    with np.load(path, allow_pickle=False) as arrays:
        tke = arrays["constructed_tke"][2:-2, 2:-2, :, 0]
        wet = arrays["mask_tke"][2:-2, 2:-2]
    i, j, k = (int(value) for value in np.unravel_index(np.argmin(np.where(wet, tke, np.inf)), tke.shape))
    same = np.all(wet == wet[i, j], axis=-1)
    fully_nonnegative = np.all(np.where(wet, tke >= 0, True), axis=-1)
    eligible = np.argwhere(same & fully_nonnegative & (tke[..., k] > 0))
    dx = abs(eligible[:, 0] - i)
    squared = np.minimum(dx, tke.shape[0] - dx)**2 + (eligible[:, 1] - j)**2
    selected = eligible[np.lexsort((eligible[:, 1], eligible[:, 0], squared))[0]]
    assert [i, j, k] == spec["expected_focal_interface"]
    return [(i, j), tuple(map(int, selected))], k


def worker(spec, output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros.ocean_response import OceanMap

    started = time.monotonic()
    report = dict(status="running", phase="setup", specification=ref(SPECIFICATION), producer=ref(__file__),
        ordinary_steps=0, AD_calls=0, original_root_accepted=False, physical_gate_passed=False)
    write(output, report)
    try:
        parent, _, restart = references(spec)
        prov = parent["provenance"]
        assert jax.default_backend() == "gpu" and jax.__version__ == prov["versions"]["jax"]
        assert np.__version__ == prov["versions"]["numpy"] and sys.version == prov["python"]
        columns, focal_level = select_columns(spec)
        report.update(columns=columns, focal_level=focal_level)

        received = []
        def record(arrays):
            assert not received
            received.append({name: np.array(value, copy=True) for name, value in arrays.items()})

        config = {**parent["config"], "artifact_directory": str(output.parent)}
        ocean = ResearchOcean(config, CASES["geometry_equilibrium"])
        settings = ocean.prepared._template.settings
        report["settings"] = {name: getattr(settings, name) for name in (
            "dt_mom", "dt_tracer", "AB_eps", "grav", "alpha_tke", "c_eps", "enable_partial_cells",
            "enable_eke", "enable_idemix", "enable_store_cabbeling_heat", "enable_tke_positive_diffusion",
            "enable_tke_superbee_advection", "enable_tke_hor_diffusion")}
        assert settings.enable_eke and not settings.enable_idemix and settings.enable_partial_cells
        assert not settings.enable_tke_positive_diffusion and not settings.enable_tke_hor_diffusion
        report["override"] = install_observer(spec, output.parent, prov["source_sha256"]["veros/core/tke.py"], columns, record)
        _, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
        native = OceanMap(ocean.prepared, parameters, ocean.observe, period_steps=1, phases=(), ram_checkpoints=4)
        with np.load(restart, allow_pickle=False) as saved:
            state, inputs, expected = [saved[name] for name in ("state", "inputs", "value")]
        state = project(parent, state, report)
        constructed, _ = native.construct(state, inputs)
        input_clock = [int(getattr(constructed.variables, name)) for name in ("itt", "tau", "taum1", "taup1")]
        assert input_clock == [3, 0, 1, 2]
        with np.load(checked(spec["phase_arrays"]), allow_pickle=False) as prior:
            np.testing.assert_array_equal(np.asarray(constructed.variables.tke), np.maximum(0, prior["constructed_tke"]))
        report.update(phase="observed_map", input_clock=input_clock)
        write(output, report)
        mapped = np.asarray(native.mapping(state, inputs))
        report["ordinary_steps"] = 1
        jax.effects_barrier()
        assert len(received) == 1
        sample = received[0]
        assert int(sample["iteration"]) == 3 and int(sample["tau"]) == 0
        path = output.with_name("implicit-columns.npz")
        with path.open("xb") as stream:
            np.savez_compressed(stream, **sample)
        assert path.stat().st_size <= spec["budget"]["payload_bytes"]
        report.update(phase="packed_replay_check", payload=ref(path),
            packed_map_bitwise=mapped.tobytes() == expected.tobytes(),
            packed_map_maximum_absolute_difference=float(np.max(np.abs(mapped - expected))))
        write(output, report)
        mapped_payload(output.parent, expected, mapped, parent, spec, report)
        assert not report["packed_map_bitwise"]
        assert set(report["changed_packed_map_fields"]) == {"tke", "dtke"}
        report.update(status="measured", phase="complete", seconds=time.monotonic() - started)
        write(output, report)
    except Exception as error:
        report.update(status="failed", error=str(error), traceback=traceback.format_exc(), seconds=time.monotonic() - started)
        write(output, report)
        raise


def main():
    spec = json.loads(SPECIFICATION.read_text())
    checked(spec["producer"])
    checked(spec["phase_decision"])
    checked(spec["prior_transport"])
    if sys.argv[1:] == []:
        bound = FunctionType(launch.__code__, {**launch.__globals__, "PREFIX": PREFIX, "__file__": __file__})
        bound(spec)
    else:
        assert sys.argv[1] == "--worker"
        worker(spec, Path(sys.argv[2]))


if __name__ == "__main__":
    main()
