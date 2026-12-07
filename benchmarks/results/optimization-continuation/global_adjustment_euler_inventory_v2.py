"""Check the occupied-volume conservation of the saved forward Euler comparison."""

import json
from pathlib import Path
import time

import numpy as np

from global_adjustment_finite_tracer_budget_v2 import load, unpack
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-euler-inventory-v2"


def inventory(increment, volume, rho, roundoff_scale, roundoff_ulps):
    terms = rho * volume * increment
    net = float(np.sum(terms, dtype=np.longdouble))
    gross = float(np.sum(np.abs(terms), dtype=np.longdouble))
    tolerance = roundoff_ulps * np.finfo(float).eps * roundoff_scale
    return dict(net_j=net, gross_j=gross, roundoff_limit_j=tolerance, passes=bool(abs(net) <= tolerance))


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    check = load(spec["tracer_budget"])
    upstream = load(check["specification"])
    checked(upstream["producer"])
    run = load(upstream["candidate"])
    prep = load(upstream["preparation"])
    settings = prep["model_settings"]
    assert settings["enable_cyclic_x"] and settings["enable_partial_cells"]
    nx, ny, nz = (settings[k] for k in ("nx", "ny", "nz"))
    layout_ref = next(
        item for item in prep["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json"
    )
    layout = load(layout_ref)["fields"]
    with (
        np.load(checked(run["mapped"]), allow_pickle=False) as mapped,
        np.load(checked(run["tke"]), allow_pickle=False) as native,
        np.load(checked(upstream["phase_arrays"]), allow_pickle=False) as phase,
        np.load(checked(prep["samples"][-1]["packed_state"]), allow_pickle=False) as saved,
    ):
        final = unpack(mapped["value"], layout, (nx, ny, nz))
        previous = unpack(saved["state"], layout, (nx, ny, nz))
        wet = native["water"]
        np.testing.assert_array_equal(wet, phase["maskW"][2:-2, 2:-2])
        volume = np.where(wet, phase["area_t"][2:-2, 2:-2, None] * native["occupied_width"], 0)
        np.testing.assert_array_equal(volume > 0, wet)
        initial = native["sol"].copy()
    initial[..., -1] = np.maximum(0, initial[..., -1])
    rho = settings["rho_0"]
    dt = settings["dt_tracer"]
    current = dt * final["dtke"][..., 1]
    saved = dt * previous["dtke"][..., 1]
    history = (0.5 + settings["AB_eps"]) * (current - saved)
    euler = initial + current
    ab = final["tke"][..., 0]
    np.testing.assert_allclose((euler + history)[wet], ab[wet], rtol=2e-13, atol=1e-15)
    rounding = spec["roundoff_ulps"]

    def gross(field):
        return float(np.sum(rho * volume * np.abs(field), dtype=np.longdouble))

    inventory_checks = {
        "current_tendency": inventory(current, volume, rho, gross(current), rounding),
        "saved_tendency": inventory(saved, volume, rho, gross(saved), rounding),
        "euler_endpoints": inventory(euler - initial, volume, rho, gross(euler) + gross(initial), rounding),
        "adams_bashforth_endpoints": inventory(ab - initial, volume, rho, gross(ab) + gross(initial), rounding),
    }
    margin = upstream["sign_margin_m2_s2"]
    ab_negative = wet & (ab < -margin)
    euler_negative = wet & (euler < -margin)
    assert ab_negative.sum() == check["tke_sign_counts"]["final_negative"]["negative_levels"]
    assert euler_negative.sum() == check["tke_sign_counts"]["euler_negative"]["negative_levels"]
    assert (history[ab_negative & ~euler_negative] < 0).all()
    report = dict(
        status="measured_euler_and_history_inventories",
        inventory_checks=inventory_checks,
        minimum_euler_wet_m2_s2=float(euler[wet].min()),
        minimum_adams_bashforth_wet_m2_s2=float(ab[wet].min()),
        euler_negative_levels=int(euler_negative.sum()),
        adams_bashforth_negative_levels=int(ab_negative.sum()),
        ordinary_steps=0,
        AD_calls=0,
        host_seconds=time.monotonic() - started,
        specification=specification,
        producer=ref(__file__),
    )
    payload = json.dumps(report, indent=2)
    with (ROOT / (PREFIX + "-decision.json")).open("x") as out:
        out.write(payload)
        out.write("\n")


if __name__ == "__main__":
    main()
