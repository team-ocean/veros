"""Repeat the seasonal transfer with a salinity-cancellation roundoff bound."""

import json
from pathlib import Path

from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-seasonal-transfer-v2"


def main():
    spec = json.loads((ROOT / (PREFIX + "-specification.json")).read_text())
    checked(spec["producer"])
    checked(spec["oracle_failure_log"])
    previous = json.loads(checked(spec["oracle_failure_result"]).read_text())
    assert previous["status"] == "error" and previous["ordinary_steps"] == 1
    source = checked(spec["frozen_worker"])
    swaps = {
        'PREFIX = "global-adjustment-seasonal-transfer-v1"': f"PREFIX = {PREFIX!r}",
        "from global_adjustment_seasonal_forcing_v1 import": "from global_adjustment_seasonal_forcing_v2 import",
    }
    derived = source.read_text()
    for old, new in swaps.items():
        assert derived.count(old) == 1
        derived = derived.replace(old, new)
    exec(compile(derived, str(source), "exec"), {"__file__": str(Path(__file__).resolve()), "__name__": "__main__"})


if __name__ == "__main__":
    main()
