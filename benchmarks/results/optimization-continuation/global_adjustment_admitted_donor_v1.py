"""Run the frozen withheld comparison on the earliest EKE-admissible state."""

import ast
import json
from pathlib import Path

from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-admitted-donor-v1"


def main():
    spec = json.loads((ROOT / (PREFIX + "-specification.json")).read_text())
    checked(spec["producer"])
    screen = json.loads(checked(spec["admission_screen"]).read_text())
    assert spec["lanes"][1]["iteration"] == screen["earliest_nonnegative_eke_iteration"]
    source = checked(spec["frozen_worker"])
    original = 'PREFIX = "global-adjustment-withheld-donor-v1"'
    text = source.read_text()
    assert text.count(original) == 1
    derived = text.replace(original, f"PREFIX = {PREFIX!r}")
    # The output prefix is the sole source change. The input state lives in the specification.
    tree = ast.parse(derived)
    exec(compile(tree, str(source), "exec"), {"__file__": str(Path(__file__).resolve()), "__name__": "__main__"})


if __name__ == "__main__":
    main()
