"""Run the frozen source and resource guard with the finite-aperture inputs."""

import json
from pathlib import Path

from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-anisotropic-finite-cpu-v1"


def main():
    spec = json.loads((ROOT / (PREFIX + "-specification.json")).read_text())
    for name in ("baseline_decision", "baseline_report", "previous_worker", "fixed_density_report", "square_initial", "section_helper"):
        checked(spec[name])
    assert len(spec["depths_m"]) * 2 * spec["steps_per_grid"] == spec["budget"]["maximum_ordinary_steps"]
    original = checked(spec["staging_guard"])
    text = original.read_text()
    old = "passage-anisotropic-native-cpu-v2"
    assert text.count(old) == 2
    namespace = {"__file__": __file__, "__name__": "_finite_aperture_guard"}
    exec(compile(text.replace(old, PREFIX), str(original), "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()
