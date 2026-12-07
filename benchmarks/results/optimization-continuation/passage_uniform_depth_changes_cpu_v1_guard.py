"""Stage the frozen sources for the common-grid depth comparisons."""

import json
from pathlib import Path

from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-uniform-depth-changes-cpu-v1"


def main():
    spec = json.loads((ROOT / (PREFIX + "-specification.json")).read_text())
    for name in ("finite_report", "finite_decision", "finite_worker", "previous_worker", "baseline_report",
                 "section_helper", "fixed_density_report", "split_worker", "uniform_worker", "uniform_worker_variant",
                 "verified_uniform_155"):
        checked(spec[name])
    assert len(spec["native_depths_m"]) * spec["steps_per_grid"] == spec["budget"]["maximum_ordinary_steps"]
    assert spec["layer_thickness_m"] == [5] * 160
    original = checked(spec["staging_guard"])
    text = original.read_text()
    old = "passage-anisotropic-native-cpu-v2"
    assert text.count(old) == 2
    namespace = {"__file__": __file__, "__name__": "_uniform_depths_guard"}
    exec(compile(text.replace(old, PREFIX), str(original), "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()
