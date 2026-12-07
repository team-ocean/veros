"""Reuse the frozen CPU worker guard with the coupled specification and output."""

import ast
import json
from pathlib import Path

from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-anisotropic-coupled-cpu-v1"


def main():
    spec = json.loads((ROOT / (PREFIX + "-specification.json")).read_text())
    for name in ("fixed_density_report", "square_initial", "archived_three_sections", "positive_fixed_density_decision"):
        checked(spec[name])
    original = checked(spec["staging_guard"])
    text = original.read_text()
    old = "passage-anisotropic-native-cpu-v2"
    assert text.count(old) == 2
    changed = text.replace(old, PREFIX)
    assert ast.dump(ast.parse(changed.replace(PREFIX, old))) == ast.dump(ast.parse(text))
    namespace = {"__file__": __file__, "__name__": "_coupled_guard"}
    exec(compile(changed, str(original), "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()
