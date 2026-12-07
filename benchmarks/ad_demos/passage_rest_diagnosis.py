"""Distinguish mixing-driven adjustment from a defective resting passage."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .passage import RIDGE, exchange_components
from .passage_forward import simulation
from .provenance import collect, file_hash


def control(*, diffusivity, uniform):
    from veros.core.numerics import calc_initial_conditions

    model = simulation(300, 0)
    with model.state.settings.unlock():
        model.state.settings.kappaH_0 = diffusivity
    if uniform:
        with model.state.variables.unlock():
            vs = model.state.variables
            vs.temp = 10 * np.broadcast_to(vs.maskT[..., None], vs.temp.shape)
            calc_initial_conditions(model.state)
    return model


def run(directory):
    directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    report = dict(status="running", cases=[], checks=[], dynamics_steps=0,
                  provenance=collect(dict(setup="passage_rest_diagnosis_v1"), source_directory=directory / "sources"),
                  producer=dict(path=str(Path(__file__).resolve()), sha256=file_hash(__file__)),
                  scope="Three ordinary whole-cell controls distinguish zero-flux resting states from a stratified column undergoing prescribed mixing at variable-depth boundaries. No tolerance or physical change is applied to the retained failed forward pilot.")
    for diffusivity, uniform, steps in ((1e-4, False, 16), (0, False, 48), (1e-4, True, 48)):
        model = control(diffusivity=diffusivity, uniform=uniform)
        state, vs = model.state, model.state.variables
        initial = np.asarray(vs.temp[..., int(vs.tau)]).copy()
        row = dict(diffusivity_m2_s=diffusivity, uniform_temperature=uniform, samples=[])
        report["cases"].append(row)
        for step in range(1, steps + 1):
            model.step(state)
            report["dynamics_steps"] += 1
            if step not in (1, 2, 16, 48):
                continue
            area = vs.dyt[2:-2, None] * vs.dzt[None, :] * vs.maskU[RIDGE + 1, 2:-2]
            flow = exchange_components(vs.u[RIDGE + 1, 2:-2, :, int(vs.tau)], area)
            row["samples"].append(dict(step=step,
                maximum_velocity_m_s=max(float(np.max(abs(getattr(vs, name)))) for name in ("u", "v", "w")),
                maximum_temperature_change_k=float(np.max(abs(vs.temp[..., int(vs.tau)] - initial))),
                flow_m3_s={name:float(value) for name,value in flow.items()}))
        path = directory / f"endpoint-{diffusivity}-{uniform}.npz"
        np.savez_compressed(path, **{name: np.asarray(value) for name, value in vs.items()})
        row["endpoint"] = dict(path=str(path), sha256=file_hash(path))
    mixed, unmixed, uniform = report["cases"]
    report["checks"] = [
        dict(name="mixed stratification first changes temperature at zero initial velocity", passed=mixed["samples"][0]["maximum_temperature_change_k"] > 1e-8 and mixed["samples"][0]["maximum_velocity_m_s"] < 1e-12),
        dict(name="mixed stratification develops velocity on the next step", passed=mixed["samples"][1]["maximum_velocity_m_s"] > 1e-12),
        dict(name="zero diffusivity stratification stays at rest", passed=all(row["maximum_velocity_m_s"] < 1e-12 and row["maximum_temperature_change_k"] < 1e-12 for row in unmixed["samples"])),
        dict(name="uniform tracer stays at rest with original diffusivity", passed=all(row["maximum_velocity_m_s"] < 1e-12 and row["maximum_temperature_change_k"] < 1e-12 for row in uniform["samples"])),
    ]
    report.update(status="passed" if all(row["passed"] for row in report["checks"]) else "failed",
                  seconds=time.perf_counter()-started, derivative_products=0, completed_case=False,
                  decision="A stratified no-flux column with finite prescribed mixing is not an exact resting solution over variable bathymetry. Use the uniform-tracer control for the exact-rest prerequisite, retain the stratified mixing response as a separate control, and preserve the original failed gate.")
    (directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    from veros import runtime_settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runtime_settings.diskless_mode = True
    runtime_settings.mpi_comm = None
    runtime_settings.linear_solver = "scipy"
    report = run(args.output)
    print(json.dumps(dict(status=report["status"], checks=len(report["checks"]), seconds=report["seconds"])))


if __name__ == "__main__":
    main()
