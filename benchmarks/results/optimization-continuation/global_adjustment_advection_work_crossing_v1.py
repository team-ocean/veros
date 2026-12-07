"""Extend the frozen native work experiment through a possible sign crossing."""

import json
from pathlib import Path

from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-advection-work-crossing-v1"


def main():
    spec = json.loads((ROOT / (PREFIX + "-specification.json")).read_text())
    checked(spec["producer"])
    prior = json.loads(checked(spec["short_rollout"]).read_text())
    source = checked(spec["frozen_worker"])
    assert prior["status"] == "completed_advection_work_rollout" and prior["ordinary_steps"] == 8
    assert spec["lanes"][0]["maximum_steps"] == spec["budget"]["ordinary_steps"] == 16
    original = 'PREFIX = "global-adjustment-native-advection-work-v1"'
    text = source.read_text()
    assert text.count(original) == 1
    derived = text.replace(original, f"PREFIX = {PREFIX!r}")
    exec(compile(derived, str(source), "exec"), {"__file__": str(Path(__file__).resolve()), "__name__": "__main__"})


if __name__ == "__main__":
    main()
