"""Save two native steps from each 155 m realization for term attribution."""

import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from passage_anisotropic_native_v1 import scaled_factory, snapshot
from passage_prescribed_density_runtime_v1 import checked, pressure_variants, ref
from passage_whole_cell_cpu_v1 import adapt

GEOMETRY = ("dzt", "dzw", "zw", "dxt", "dxu", "dyt", "cost", "cosu", "area_u", "area_t",
    "maskU", "maskV", "maskW", "hfacT", "hfacU", "hfacV", "kappaM")
HISTORY = ("u", "v", "w", "rho", "psi", "du", "du_adv", "du_mix", "du_cor", "tau", "taum1", "taup1",
    "surface_taux", "surface_tauy")


def capture(directory, factory, parent_spec, expected, spec, lane, save):
    from benchmarks.ad_demos import passage_response

    directory.mkdir()
    simulation, lane["setup_transform"] = factory(directory, parent_spec)
    _, _, _, lane["pressure_transform"] = pressure_variants(directory, parent_spec)
    model = simulation(depth_m=155, refinement=4, vertical_refinement=2, time_refinement=4)
    lane["settings"] = {name: getattr(model.state.settings, name) for name in ("AB_eps", "grav", "rho_0", "dt_mom")}
    prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
    carry = prepared.pack(model.state)
    initial = {name: np.asarray(getattr(carry.variables, name)) for name in (*GEOMETRY, *HISTORY)}
    lane["initial"] = snapshot(directory, "initial", initial)
    lane["steps"], lane["outputs"], lane["transport_error_sv"] = 0, [], []
    for index in range(spec["steps_per_realization"]):
        before = carry.variables
        previous = before.psi[..., before.tau]
        carry, _ = prepared.step(carry)
        lane["steps"] += 1
        prepared.check_status(carry)
        cv = carry.variables
        action = passage_response.diagnostics(cv, refinement=4, dt_seconds=75, previous_pressure=previous)
        discrepancy = float(np.max(np.abs(np.asarray(action) - expected["west_flow_sv"][index])))
        lane["transport_error_sv"].append(discrepancy)
        assert discrepancy <= spec["replay_tolerance_sv"]
        lane["outputs"].append(snapshot(directory, f"step-{index + 1}", {name: np.asarray(getattr(cv, name))
            for name in (*HISTORY, "kappaM")}))
        save()


def run(sources, output, spec, report, save):
    import gc
    import jax
    from benchmarks.ad_demos.baseline import configure

    configure("cpu")
    import veros
    assert Path(veros.__file__).is_relative_to(sources)
    assert jax.config.x64_enabled and all(device.platform == "cpu" for device in jax.devices())
    parent = json.loads(checked(spec["parent"]).read_text())
    fixed = json.loads(checked(spec["fixed_density_report"]).read_text())
    assert parent["provenance"]["source_sha256"] == fixed["provenance"]["source_sha256"]
    assert jax.__version__ == parent["provenance"]["versions"]["jax"]
    assert np.__version__ == parent["provenance"]["versions"]["numpy"]
    parent_spec = json.loads(checked(fixed["specification"]).read_text())
    old_helper = checked(parent_spec["pressure_helper"])
    parent_spec["pressure_helper"] = ref(sources / "benchmarks/ad_demos" / old_helper.name)
    assert parent_spec["pressure_helper"]["sha256"] == ref(old_helper)["sha256"]

    partial = json.loads(checked(spec["finite_report"]).read_text())["depths"]["155"]["along"]
    whole = json.loads(checked(spec["whole_report"]).read_text())["whole"]
    checked(spec["whole_change"])
    report["stage"] = "partial_cell"
    save()
    capture(output / "partial", scaled_factory, parent_spec, partial, spec, report["partial"], save)
    jax.clear_caches()
    gc.collect()
    report["stage"] = "whole_cell"
    save()
    factory, report["whole_cell_factory"] = adapt(partial, output, np.asarray(spec["layer_thickness_m"]))
    capture(output / "whole", factory, parent_spec, whole, spec, report["whole"], save)
    report.update(status="measured", stage="complete")


def main():
    source_root, path, output = (Path(value).resolve() for value in sys.argv[1:])
    spec = json.loads(path.read_text())
    output.mkdir()
    report = dict(status="running", stage="source_verified_by_guard", specification=ref(path), producer=ref(__file__),
        whole={}, partial={}, AD_calls=0, optimization_calls=0, original_coupled_gate_passes=False)
    began = time.monotonic()

    def save():
        report["seconds"] = time.monotonic() - began
        pending = output / "result.tmp"
        pending.write_text(json.dumps(report, indent=2) + "\n")
        pending.replace(output / "result.json")

    try:
        run(source_root, output, spec, report, save)
    except Exception as error:
        report.update(status="failed", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
