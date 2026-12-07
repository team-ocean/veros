"""Record the native geometry prerequisite for a two-reservoir passage study."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .passage import GAP, NZ, RIDGE, WIDTH_M, exchange_components, geometry, section_area, surface_components
from .provenance import collect, file_hash


def run(directory):
    from veros import runtime_settings

    if runtime_settings.backend != "numpy":
        raise ValueError("This geometry preflight uses the native NumPy kernels")
    directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    config = dict(setup="two_reservoir_passage_v1", backend="numpy", device="cpu", depths_m=[0, 100, 175, 225, 300])
    provenance = collect(config, source_directory=directory / "sources")
    checks, samples = [], []

    def require(name, condition, detail):
        checks.append(dict(name=name, passed=bool(condition), detail=detail))

    for depth in config["depths_m"]:
        for realized in (False, True):
            state = geometry(depth, realized=realized)
            vs = state.variables
            nominal_depth = float(vs.ht[RIDGE + 2, GAP.start + 2])
            area = float(np.sum(section_area(state)))
            expected_area = (GAP.stop - GAP.start) * WIDTH_M * nominal_depth
            volume = float(np.sum(vs.area_t[2:-2, 2:-2, None] * vs.hfacT[2:-2, 2:-2] * vs.dzt))
            components = surface_components(state)
            require(f"depth={depth} realized={realized} native face area", np.isclose(area, expected_area, rtol=1e-12, atol=1e-8), [area, expected_area])
            require(f"depth={depth} realized={realized} connectivity", components == (1 if nominal_depth else 2), components)
            require(f"depth={depth} realized={realized} stable column", np.all(vs.Nsqr[..., int(vs.tau)][vs.maskW] > 0), float(np.min(vs.Nsqr[..., int(vs.tau)][vs.maskW])))
            path = directory / f"geometry-{depth}-{'whole' if realized else 'partial'}.npz"
            np.savez_compressed(path, **{name: np.asarray(getattr(vs, name)) for name in (
                "kbot", "maskT", "maskU", "maskV", "hfacT", "hfacU", "hfacV", "ht", "hu", "hv", "area_t", "dzt", "dyt", "zt", "zw", "temp", "salt", "rho", "Nsqr",
            )})
            samples.append(dict(requested_depth_m=depth, realized=realized, native_depth_m=nominal_depth,
                                native_section_area_m2=area, total_volume_m3=volume, wet_components=components,
                                opening_volume_difference_from_requested_m3=(nominal_depth-depth)*(GAP.stop-GAP.start)*WIDTH_M**2,
                                equal_requested_volume=nominal_depth == depth,
                                arrays=dict(path=str(path), sha256=file_hash(path))))
    state = geometry(300)
    area = np.asarray(section_area(state))
    velocity = np.zeros_like(area)
    velocity[:, -6:-3] = -0.1
    velocity[:, -3:] = 0.1
    flow = {name: float(value) for name, value in exchange_components(velocity, area).items()}
    require("manufactured counterflow net is zero", flow["net"] == 0, flow)
    require("manufactured counterflow is resolved by paired exchange", np.isclose(flow["paired_exchange"], 600_000, rtol=1e-12, atol=1e-8), flow)
    report = dict(status="passed" if all(row["passed"] for row in checks) else "failed", config=config,
                  producer=dict(path=str(Path(__file__).resolve()), sha256=file_hash(__file__)),
                  provenance=provenance, checks=checks, samples=samples, manufactured_counterflow_m3_s=flow,
                  dynamics_steps=0, derivative_products=0, completed_case=False,
                  hypothesis="A transverse ridge with four dry aperture columns and 50-meter upper layers can realize an opening within 300 meters and a diagnostic can distinguish paired exchange from zero net transport.",
                  decision="Continue with a separately budgeted finite-response and derivative pilot. Whole-cell rounding at 175 and 225 meters changes excavated volume, so those realizations are not volume-equivalent designs.",
                  scope="Native geometry, equation-of-state initialization and manufactured diagnostic preflight only. No pressure solve, moving-geometry remap, dynamically generated exchange, derivative, adjusted response or optimization is established.",
                  seconds=time.perf_counter()-started)
    (directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    from veros import runtime_settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runtime_settings.diskless_mode = True
    runtime_settings.mpi_comm = None
    report = run(args.output)
    print(json.dumps(dict(status=report["status"], checks=len(report["checks"]), seconds=report["seconds"])))


if __name__ == "__main__":
    main()
