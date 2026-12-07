"""Continue the verified revised annual map from its saved endpoint."""

import json
from pathlib import Path

import numpy as np
from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-second-seasonal-cycle-v1"


def focus_inputs(variables, coordinates):
    current, previous = int(variables.tau), int(variables.taum1)
    stock = {}
    for field, cell in coordinates.items():
        owned = cell[0] + 2, cell[1] + 2, cell[2]
        state = float(np.asarray(getattr(variables, field)[(*owned, current)]))
        tendency = float(np.asarray(getattr(variables, f"d{field}")[(*owned, previous)]))
        stock[field] = owned, state, tendency
    return stock


def focus_budget(before, after, settings):
    result = {}
    dt, eps = settings["dt_tracer"], settings["AB_eps"]
    current, previous = int(after.tau), int(after.taum1)
    assert settings["enable_neutral_diffusion"]
    assert not any(
        settings[name] for name in ("enable_hor_diffusion", "enable_biharmonic_mixing", "enable_tempsalt_sources")
    )
    for field, (owned, value, saved) in before.items():
        ending = float(np.asarray(getattr(after, field)[(*owned, current)]))
        tendency = float(np.asarray(getattr(after, f"d{field}")[(*owned, previous)]))
        adv = dt * ((1.5 + eps) * tendency - (0.5 + eps) * saved)
        neutral = dt * float(np.asarray(getattr(after, f"d{field}_iso")[owned]))
        vertical = dt * float(np.asarray(getattr(after, f"d{field}_vmix")[owned]))
        defect = ending - value - (adv + neutral + vertical)
        assert abs(defect) < 1e-12, (field, defect)
        result[field] = dict(
            incoming=value,
            ending=ending,
            advection=adv,
            isoneutral_and_skew=neutral,
            vertical_mixing=vertical,
            tracer_budget_defect=defect,
        )
    return result


def patch_cycle_worker(source):
    replacements = {
        '        projected = project(prep, archive["state"], report)': '        projected = project(prep, archive["state"], report)\n'
        '        np.testing.assert_array_equal(projected, archive["state"])\n'
        '        assert report["input_projection"]["negative_coordinates_replaced"] == 0',
        "        carry = model.advance(carry, parameters, 1)": '        focal_tracers = focus_inputs(carry.variables, spec["diagnostic_owned_indices"])\n'
        "        carry = model.advance(carry, parameters, 1)",
        '        report["steps"].append(row)': '        row["focal_tracer_budget"] = focus_budget(focal_tracers, vs, settings)\n'
        '        report["steps"].append(row)',
        '    assert checkpoint["packed_state"] == spec["seasonal_state"]': '    assert checkpoint["packed_state"] == spec["original_seasonal_state"]\n'
        '    prior_cycle = load(spec["first_revised_cycle"])\n'
        '    assert prior_cycle["ordinary_steps"] == 360 and prior_cycle["steps"][-1]["time_seconds"] == 360 * settings["dt_tracer"]\n'
        '    assert prior_cycle["annual_endpoint"] == spec["seasonal_state"]\n'
        '    report["revised_cycle"] = 2',
    }
    for old, new in replacements.items():
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


def main():
    spec = json.loads((ROOT / (PREFIX + "-specification.json")).read_text())
    for key in ("producer", "first_revised_cycle", "first_revised_support"):
        checked(spec[key])
    driver = checked(spec["surface_driver"])
    source = driver.read_text()
    replacements = {
        '    "from-start": "global-adjustment-surface-work-native-annual-v2",': f'    "from-start": {PREFIX!r},',
        "    return source\n": "    return patch_cycle_worker(source)\n",
        "select_surface_work=select_surface_work, all_cell_work=all_cell_work,',": "select_surface_work=select_surface_work, all_cell_work=all_cell_work, focus_inputs=focus_inputs, focus_budget=focus_budget,',",
        "        all_cell_work=all_cell_work,\n": "        all_cell_work=all_cell_work, focus_inputs=focus_inputs, focus_budget=focus_budget,\n",
    }
    for old, new in replacements.items():
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    namespace = dict(
        __file__=str(Path(__file__).resolve()),
        __name__="__main__",
        patch_cycle_worker=patch_cycle_worker,
        focus_inputs=focus_inputs,
        focus_budget=focus_budget,
    )
    exec(compile(source, str(driver), "exec"), namespace)


if __name__ == "__main__":
    main()
