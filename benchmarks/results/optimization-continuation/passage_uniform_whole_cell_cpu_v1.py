"""Run the 155 m whole-cell comparison with an admitted uniform vertical grid."""

import json
from pathlib import Path
import sys

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref


def validate_grid(state, directory):
    vs = state.variables
    dzt, dzw, zt, zw = [np.asarray(getattr(vs, name)) for name in ("dzt", "dzw", "zt", "zw")]
    np.testing.assert_array_equal(dzt, 5)
    np.testing.assert_array_equal(dzw, dzt)
    np.testing.assert_array_equal(np.diff(zt), dzw[:-1])
    assert np.all((zt > zw - dzt) & (zt < zw))
    edges = np.r_[zw[0] - dzt[0], zw]
    assert np.array_equal(edges, np.arange(-800, 1, 5))
    assert np.any(edges == -155)
    hfac = np.asarray(vs.hfacT[2:-2, 2:-2])
    assert np.all((hfac == 0) | (hfac == 1))
    audit = dict(validated_before_step=True, widths_m=dzt.tolist(), spacing_m=dzw.tolist(),
        tracer_centres_m=zt.tolist(), face_depths_m=zw.tolist(),
        minimum_center_to_face_m=float(np.min(np.minimum(zt - (zw - dzt), zw - zt))))
    (directory / "native-vertical-metrics.json").write_text(json.dumps(audit, indent=2) + "\n")


def main():
    source_root, path, output = (Path(value).resolve() for value in sys.argv[1:])
    spec = json.loads(path.read_text())
    reference = checked(spec["split_worker"])
    source = reference.read_text()
    changes = (
        ('\\n    layers = 7\\n', '\\n    layers = 31\\n'),
        ('"(48, 24, 33, 75)"', '"(48, 24, 160, 75)"'),
        ('len(layers) == 33', 'len(layers) == 160'),
        ('    return setup_factory(directory, {**parent_spec, "factory_source": factory_ref})',
         '''    simulation, audit = setup_factory(directory, {**parent_spec, "factory_source": factory_ref})
        def checked_simulation(*args, **kwargs):
            model = simulation(*args, **kwargs)
            validate_grid(model.state, directory)
            return model
        return checked_simulation, audit'''),
        ('    assert lane["water_volume_m3"] == prior["water_volume_m3"]',
         '''    report["native_metric_evidence"] = ref(output / "whole" / "native-vertical-metrics.json")
    assert lane["water_volume_m3"] == prior["water_volume_m3"]'''),
    )
    for before, after in changes:
        assert source.count(before) == 1, before
        source = source.replace(before, after)
    destination = output.with_name(output.name + "-worker-variant.py")
    with destination.open("x") as stream:
        stream.write(source)
    namespace = {"__file__": __file__, "__name__": "_uniform_whole_cell_worker", "validate_grid": validate_grid}
    exec(compile(source, str(destination), "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()
