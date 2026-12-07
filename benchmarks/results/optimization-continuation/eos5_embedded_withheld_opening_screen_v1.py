"""Screen one prespecified native state for transfer of the verified short rollout."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-withheld-opening-screen-v1"
CELLS = ((29, 5), (30, 5))


def reference(path):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def checked(item):
    path = Path(item["path"])
    assert item == reference(path), path
    return path


def read(item):
    return json.loads(checked(item).read_text())


def examine(item, settings, controls):
    checks = {}
    with np.load(checked(item), allow_pickle=False) as state:
        assert int(state["failure_code"]) == 0
        tau = int(state["tau"])
        for i, (x, y) in enumerate(CELLS):
            wet = state["maskW"][x, y]
            assert wet.any() and np.all(wet[np.flatnonzero(wet)[0]:])
            thickness = state["dzt"][wet]
            N = state["Nsqr"][x, y, wet, tau]
            initial_energy = state["tke"][x, y, wet, tau]
            rows = {}
            for beta in controls:
                E = initial_energy * np.exp(beta) if i == 0 else initial_energy
                positive = bool(np.all(E > 0))
                stable = bool(np.all(6.6 * N > 1e-11))
                if positive and stable:
                    length = (2 * E / N) ** 0.5
                    viscosity = settings["c_k"] * length * E**0.5
                    active = (
                        bool(np.all(length > settings["mxl_min"]))
                        and float(length.max()) < float(thickness.min())
                        and float(viscosity.max()) < settings["kappaM_max"]
                    )
                else:
                    active = False
                rows[str(beta)] = dict(positive=positive, stable=stable, free_length_uncapped=active)
            checks[("west", "east")[i]] = rows
        assert state["maskU"][29, 5].any()
        topology = {
            f"{axis}-{a}-{b}": state[f"mask{axis.upper()}"][a, b].tolist()
            for axis, a, b in sorted({(axis, a, b) for x, y in CELLS
                                     for axis, a, b in (("u", x - 1, y), ("u", x, y),
                                                        ("v", x, y - 1), ("v", x, y))})
        }
        return dict(checks=checks, stored_model_time_s=float(state["time"]), topology=topology,
                    passed=all(all(flags.values()) for rows in checks.values() for flags in rows.values()))


def main():
    begin = perf_counter()
    spec_path = B / f"{STEM}-specification.json"
    spec = json.loads(spec_path.read_text())
    assert spec["producer"] == reference(__file__)
    checked(spec["branch_implementation"])
    rollout = read(spec["completed_rollout"])
    assert rollout["two_step_mixing_tangent_accepted"]
    meta = read(spec["inventory"])
    released = {row["step"]: row["production_state"] for row in meta["comparisons"]}
    original, holdout = spec["original_step"], spec["withheld_step"]
    assert holdout == max(step for step in released if step < original)
    assert released[holdout] == spec["withheld"] and released[original] == spec["original"]
    settings = meta["response_settings"]
    assert settings["eq_of_state_type"] == 5 and settings["tke_mxl_choice"] == 2
    known, external = (examine(spec[name], settings, spec["controls"]) for name in ("original", "withheld"))
    assert known["stored_model_time_s"] != external["stored_model_time_s"]
    same_topology = known.pop("topology") == external.pop("topology")
    result = dict(
        verified=True,
        specification=reference(spec_path),
        withheld_step=holdout,
        same_wet_velocity_faces=same_topology,
        original=known,
        withheld=external,
        archived_state_preflight_passed=external["passed"] and same_topology,
        withheld_native_opening_verified=False,
        transfer_rollout_verified=False,
        scope="The archived starting state only. The unchanged active-branch checks must also "
              "hold after the actual native prevertical tracer, forcing and energy opening.",
        seconds=perf_counter() - begin,
    )
    with (B / f"{STEM}.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: result[key] for key in (
        "archived_state_preflight_passed", "withheld_step", "same_wet_velocity_faces"
    )}))


if __name__ == "__main__":
    main()
