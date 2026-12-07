"""Compare source/transport order with the same donor-cell stencil."""

import json
import time
from pathlib import Path

import numpy as np
from global_adjustment_donor_transport_v1 import oracle
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-donor-order-v1"


def load(item):
    return json.loads(checked(item).read_text())


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    checked(spec["transport_producer"])
    run = load(spec["donor_rollout"])
    rollout = load(run["specification"])
    assert run["status"] == "completed_bounded_donor_rollout"
    measured = run["steps"][1]
    assert measured["step"] == 2 and measured["maximum_difference_from_matched_euler_m2_s2"] == 0
    assert measured["donor_inventory"]["passes"]
    dt = run["clocks_seconds"]["tracer"]
    count = rollout["transport_substeps"]
    margin = rollout["sign_margin_m2_s2"]
    with np.load(checked(measured["arrays"]), allow_pickle=False) as stage:
        volume = stage["volume"]
        wet = stage["water"]
        np.testing.assert_array_equal(wet, volume > 0)
        raw, old = stage["sol"], stage["input_tke"]
        assert np.all(raw[wet] >= 0) and np.all(old[wet] >= 0)
        transport_old, _, cfl = oracle(stage, old, volume, dt, count)
        transport_raw, _, _ = oracle(stage, raw, volume, dt, count)
        np.testing.assert_allclose(transport_raw[wet], stage["donor"][wet], rtol=2e-13, atol=1e-15)
        assert cfl <= 1
        stale = raw + (transport_old - old)
        cases = dict(old_superbee=stage["old_euler"], old_donor=stale, post_solve_donor=transport_raw)
        focused = {tuple(measured["matched_witness"]["owned_index"])}
        for field in cases.values():
            focused.update(tuple(int(i) for i in index) for index in np.argwhere(wet & (field < -margin)))
        rows = [
            dict(
                owned_index=list(index),
                incoming_m2_s2=float(old[index]),
                solved_m2_s2=float(raw[index]),
                old_donor_on_own_stock_m2_s2=float(transport_old[index]),
                **{f"{name}_m2_s2": float(field[index]) for name, field in cases.items()},
            )
            for index in sorted(focused)
        ]
        counts = {name: int(np.count_nonzero(wet & (field < -margin))) for name, field in cases.items()}
    report = dict(
        status="verified_donor_order_comparison",
        negative_levels=counts,
        witnesses=rows,
        host_seconds=time.monotonic() - started,
        ordinary_steps=0,
        AD_calls=0,
        specification=specification,
        producer=ref(__file__),
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
