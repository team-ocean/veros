"""Stage the frozen sources for the four-step momentum budget comparison."""

import json
from pathlib import Path

from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-whole-cell-step2-v1"


def main():
    spec = json.loads((ROOT / (PREFIX + "-specification.json")).read_text())
    for name in ("finite_report", "whole_report", "whole_change", "whole_worker", "numerical_budget_helper", "fixed_density_report"):
        checked(spec[name])
    assert 2 * spec["steps_per_realization"] == spec["budget"]["maximum_ordinary_steps"]
    original = checked(spec["staging_guard"])
    text = original.read_text()
    old = "passage-anisotropic-native-cpu-v2"
    assert text.count(old) == 2
    namespace = {"__file__": __file__, "__name__": "_whole_aperture_step2_guard"}
    exec(compile(text.replace(old, PREFIX), str(original), "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()
