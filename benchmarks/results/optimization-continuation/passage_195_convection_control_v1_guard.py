"""Guard the bounded native counterfactual for the failed 0.1 m pair."""

import json
from pathlib import Path

from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-195-convection-control-v1"


def main():
    spec = json.loads((ROOT / (PREFIX + "-specification.json")).read_text())
    for name in ("finite_report", "finite_worker", "previous_worker", "section_helper", "fixed_density_report",
                 "tangent_report", "tangent_decision", "endpoint_residual", "activity_decision", "activity_worker"):
        checked(spec[name])
    assert len(spec["native_depths_m"]) * spec["steps_per_grid"] == spec["budget"]["maximum_ordinary_steps"]
    original = checked(spec["staging_guard"])
    text = original.read_text()
    old = "passage-anisotropic-native-cpu-v2"
    assert text.count(old) == 2
    namespace = {"__file__": __file__, "__name__": "_aperture_convection_control_guard"}
    exec(compile(text.replace(old, PREFIX), str(original), "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()
