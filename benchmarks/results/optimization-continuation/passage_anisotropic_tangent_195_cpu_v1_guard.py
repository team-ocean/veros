"""Run the frozen CPU staging guard with the distinct 195 m specification."""

import json
from pathlib import Path

from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-anisotropic-tangent-195-cpu-v1"


def main():
    spec = json.loads((ROOT / (PREFIX + "-specification.json")).read_text())
    for name in ("finite_report", "finite_decision", "finite_worker", "previous_worker", "section_helper",
                 "fixed_density_report", "previous_tangent_worker", "previous_tangent_verifier",
                 "independent_deepening"):
        checked(spec[name])
    assert len(spec["FD_scales_m"]) * 2 * spec["steps_per_grid"] == spec["budget"]["maximum_ordinary_steps"]
    assert spec["steps_per_grid"] == spec["budget"]["maximum_tangent_steps"]
    original = checked(spec["staging_guard"])
    text = original.read_text()
    old = "passage-anisotropic-native-cpu-v2"
    assert text.count(old) == 2
    namespace = {"__file__": __file__, "__name__": "_aperture_195_guard"}
    exec(compile(text.replace(old, PREFIX), str(original), "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()
