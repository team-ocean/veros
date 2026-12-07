"""Measure the shared whole-cell baseline and the deeper 195 m opening."""

import ast
import gc
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from passage_anisotropic_finite_cpu_v1 import oracle as partial_oracle
from passage_anisotropic_native_v1 import snapshot
from passage_prescribed_density_runtime_v1 import checked, ref, setup_factory
from passage_uniform_whole_cell_cpu_v1 import validate_grid
from passage_whole_cell_cpu_v1 import equivalent, measure


def bind_initializer(path, spec):
    text = checked(spec["split_worker"]).read_text()
    function = next(node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == "whole_initial")
    body = ast.get_source_segment(text, function)
    for before, after in (("def whole_initial(dzt):", "def whole_initial(dzt, depth):"), ("155 * gap", "depth * gap")):
        assert body.count(before) == 1, before
        body = body.replace(before, after)
    path.write_text(body + "\n")
    namespace = {"np": np, "LD": np.longdouble}
    exec(compile(body, str(path), "exec"), namespace)
    return namespace["whole_initial"]


def grid_factory(prior, output, depth, layers):
    text = checked(prior["setup_transform"]["prior_factory"]).read_text()
    old = """    layer = LAYER_M / vertical_refinement
    layers = math.ceil(depth_m / layer)
    if depth_m - (layers - 1) * layer < 0.1 * layer:
        raise ValueError('Opening requires at least a ten-percent bottom fraction')"""
    changes = (
        (old, f"    assert depth_m == {depth} and vertical_refinement == 2\n    layers = {depth // 5}", 1),
        ("NZ * vertical_refinement", "160", 2),
        ("npx.full_like(vs.dzt, layer)", "npx.full_like(vs.dzt, 5)", 1),
    )
    assert np.array_equal(layers, np.full(160, 5))
    for before, after, count in changes:
        assert text.count(before) == count, before
        text = text.replace(before, after)
    path = output / "uniform_setup.py"
    path.write_text(text)
    factory_ref = ref(path)

    def factory(directory, parent_spec):
        simulation, evidence = setup_factory(directory, {**parent_spec, "factory_source": factory_ref})

        def checked_simulation(*args, **kwargs):
            model = simulation(*args, **kwargs)
            validate_grid(model.state, directory)
            return model

        return checked_simulation, evidence

    return factory


def restored_binder(spec):
    path = checked(spec["uniform_worker_variant"])
    module_spec = importlib.util.spec_from_file_location("_uniform_grid_worker", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.bind_trajectory


def run(sources, output, spec, report, save):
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
    helper = checked(parent_spec["pressure_helper"])
    parent_spec["pressure_helper"] = ref(sources / "benchmarks/ad_demos" / helper.name)
    assert parent_spec["pressure_helper"]["sha256"] == ref(helper)["sha256"]

    initial = bind_initializer(output / "uniform_analytic_initial.py", spec)
    binder = restored_binder(spec)
    saved = json.loads(checked(spec["finite_report"]).read_text())
    baseline = json.loads(checked(spec["baseline_report"]).read_text())["along"]
    archived = {175: baseline, 195: saved["depths"]["195"]["along"]}
    layers = np.asarray(spec["layer_thickness_m"])
    for depth in spec["native_depths_m"]:
        report["stage"] = f"uniform_{depth}m"
        lane = report["depths"][str(depth)] = {}
        folder = output / report["stage"]
        folder.mkdir()
        oracle = initial(layers, depth)
        equivalent(oracle, partial_oracle(depth, 5000), lane)
        lane["analytic_initial"] = snapshot(folder, "analytic-initial", oracle)
        if depth == 175:
            # Its 25 m counterpart is already a whole-cell aperture.
            original = archived[depth]
            expected_volume = 110000 * 120000 * 800 + 10000 * 40000 * depth
        else:
            original = archived[depth]
            expected_volume = original["water_volume_m3"]
        factory = grid_factory(original, folder, depth, layers)
        trajectory, lane["trajectory_source"] = binder(saved["transformed_trajectory"], folder, factory)
        save()
        trajectory(folder / "native", parent_spec, oracle, spec, lane, save, along=True, depth=depth)
        lane["native_metric_evidence"] = ref(folder / "native" / "native-vertical-metrics.json")
        assert lane["water_volume_m3"] == expected_volume
        with np.load(checked(lane["endpoint"])) as data:
            assert measure(data, spec["cuts_m"], spec["storage_relative_tolerance"], depth) == lane["sections"]
        directions = ("eastward", "westward", "paired")
        lane["maximum_archived_endpoint_relative_error"] = max(abs(lane["sections"][str(c)][name] /
            original["sections"][str(c)][name] - 1) for c in spec["cuts_m"] for name in directions)
        save()
        if depth == 175 and lane["maximum_archived_endpoint_relative_error"] > spec["comparison_fraction"]:
            report.update(status="baseline_screen_failed", stage="complete")
            return
        jax.clear_caches()
        gc.collect()
    report.update(status="measured", stage="complete")


def main():
    source_root, path, output = (Path(value).resolve() for value in sys.argv[1:])
    spec = json.loads(path.read_text())
    output.mkdir()
    report = dict(status="running", stage="source_verified_by_guard", specification=ref(path), producer=ref(__file__),
        depths={}, AD_calls=0, optimization_calls=0, original_coupled_gate_passes=False)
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
