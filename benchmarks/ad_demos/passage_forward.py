"""Ordinary whole-cell forward pilot for the two-reservoir passage."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .passage import GAP, LAYER_M, NX, NY, NZ, RIDGE, WIDTH_M, exchange_components
from .provenance import collect, file_hash


def simulation(depth_m, contrast_k):
    from veros import VerosSetup, veros_routine
    from veros.core.operators import numpy as npx, update, at

    if depth_m not in (100, 200, 300):
        raise ValueError("The forward pilot uses exact whole-cell depths 100, 200 and 300 meters")
    layers = int(depth_m / LAYER_M)

    class Passage(VerosSetup):
        @veros_routine
        def set_parameter(self, state):
            settings = state.settings
            settings.identifier = "two_reservoir_passage_v1"
            settings.nx, settings.ny, settings.nz = NX, NY, NZ
            settings.dt_mom = settings.dt_tracer = 300.0
            settings.runlen = 48 * settings.dt_tracer
            settings.coord_degree = settings.enable_cyclic_x = False
            settings.enable_streamfunction = settings.enable_partial_cells = False
            settings.enable_conserve_energy = False
            settings.enable_tke = settings.enable_eke = settings.enable_idemix = False
            settings.enable_implicit_vert_friction = True
            settings.eq_of_state_type = 1
            settings.kappaH_0, settings.kappaM_0 = 1e-4, 1e-3

        @veros_routine
        def set_grid(self, state):
            vs = state.variables
            vs.dxt = npx.full_like(vs.dxt, WIDTH_M)
            vs.dyt = npx.full_like(vs.dyt, WIDTH_M)
            vs.dzt = npx.full_like(vs.dzt, LAYER_M)

        @veros_routine
        def set_coriolis(self, state):
            pass

        @veros_routine
        def set_topography(self, state):
            vs = state.variables
            vs.kbot = update(vs.kbot, at[2:-2, 2:-2], 1)
            vs.kbot = update(vs.kbot, at[RIDGE + 2, 2:-2], 0)
            vs.kbot = update(vs.kbot, at[RIDGE + 2, GAP.start + 2 : GAP.stop + 2], NZ - layers + 1)

        @veros_routine
        def set_initial_conditions(self, state):
            vs = state.variables
            x = npx.arange(NX + 4) - 2
            contrast = npx.where(x < RIDGE, -0.5, npx.where(x > RIDGE, 0.5, 0))
            temperature = 10 + 0.002 * vs.zt[None, None, :, None] + contrast_k * contrast[:, None, None, None]
            vs.temp = temperature * npx.broadcast_to(vs.maskT[..., None], vs.temp.shape)
            vs.salt = 35 * npx.broadcast_to(vs.maskT[..., None], vs.salt.shape)

        @veros_routine(supports_compilation=True)
        def set_forcing(self, state):
            pass

        @veros_routine
        def set_diagnostics(self, state):
            for diagnostic in state.diagnostics.values():
                diagnostic.output_frequency = diagnostic.sampling_frequency = None

        @veros_routine(supports_compilation=True)
        def after_timestep(self, state):
            pass

    model = Passage()
    model.setup()
    return model


def run(directory):
    from veros import runtime_settings

    if runtime_settings.backend != "numpy":
        raise ValueError("The ordinary forward pilot uses NumPy and the SciPy pressure solver")
    directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    config = dict(setup="two_reservoir_passage_whole_v1", backend="numpy", device="cpu", steps=48, dt_seconds=300)
    report = dict(status="running", config=config, checks=[], cases=[], completed_case=False,
                  provenance=collect(config, source_directory=directory / "sources"),
                  producer=dict(path=str(Path(__file__).resolve()), sha256=file_hash(__file__)),
                  scope="Four-hour ordinary whole-cell response to a one-Kelvin initial reservoir contrast at three prescribed sill depths, plus a horizontally uniform resting control. Fixed mixing, linear equation of state and no external forcing. No geometry remap, derivative, energy-adequacy, adjusted response, optimum or original global matrix completion is claimed.")

    def save():
        report["seconds"] = time.perf_counter() - started
        (directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")

    def require(name, condition, detail):
        report["checks"].append(dict(name=name, passed=bool(condition), detail=detail))

    save()
    for depth, contrast in ((100, 1), (200, 1), (300, 1), (300, 0)):
        model = simulation(depth, contrast)
        state, vs = model.state, model.state.variables
        volume = vs.area_t[2:-2, 2:-2, None] * vs.dzt * vs.maskT[2:-2, 2:-2]

        def inventory(name):
            return float(np.sum(getattr(vs, name)[2:-2, 2:-2, :, int(vs.tau)] * volume))

        initial_inventory = {name: inventory(name) for name in ("temp", "salt")}
        row = dict(depth_m=depth, initial_contrast_k=contrast, samples=[], initial_inventory=initial_inventory)
        report["cases"].append(row)
        for step in range(1, config["steps"] + 1):
            previous_pressure = np.asarray(vs.psi[..., int(vs.tau)]).copy()
            model.step(state)
            if step % 16:
                continue
            i = RIDGE + 1
            area = vs.dyt[2:-2, None] * vs.dzt[None, :] * vs.maskU[i, 2:-2]
            velocity = vs.u[i, 2:-2, :, int(vs.tau)]
            flow = {name: float(value) for name, value in exchange_components(velocity, area).items()}
            west = np.s_[2 : RIDGE + 2, 2:-2]
            surface_rate = float(np.sum(
                vs.area_t[west] * vs.maskT[west + (NZ - 1,)]
                * (vs.psi[west + (int(vs.tau),)] - previous_pressure[west])
                / state.settings.grav / config["dt_seconds"]
            ))
            drift = {name: (inventory(name) - initial_inventory[name]) / abs(initial_inventory[name]) for name in initial_inventory}
            horizontal_cfl = max(float(np.max(abs(vs.u))), float(np.max(abs(vs.v)))) * 300 / WIDTH_M
            vertical_cfl = float(np.max(abs(vs.w))) * 300 / LAYER_M
            sample = dict(step=step, flow_m3_s=flow, relative_inventory_drift=drift,
                          west_surface_volume_rate_m3_s=surface_rate,
                          section_storage_balance_residual_m3_s=surface_rate + flow["net"],
                          maximum_horizontal_cfl=horizontal_cfl, maximum_vertical_cfl=vertical_cfl)
            row["samples"].append(sample)
            label = f"depth={depth} contrast={contrast} step={step}"
            require(label + " tracer inventories", max(abs(value) for value in drift.values()) < 1e-12, drift)
            require(label + " CFL", max(horizontal_cfl, vertical_cfl) < 0.5, [horizontal_cfl, vertical_cfl])
            require(label + " section/storage volume balance", abs(surface_rate + flow["net"]) <= 1e-5 * max(flow["eastward"], flow["westward"], abs(surface_rate), 1), [surface_rate, flow["net"]])
            if contrast == 0:
                require(label + " resting velocities", max(float(np.max(abs(getattr(vs, name)))) for name in ("u", "v", "w")) < 1e-12, flow)
            save()
            if not all(check["passed"] for check in report["checks"]):
                report["status"] = "failed"
                save()
                return report
        path = directory / f"endpoint-{depth}-{contrast}.npz"
        np.savez_compressed(path, **{name: np.asarray(value) for name, value in vs.items()})
        row["endpoint"] = dict(path=str(path), sha256=file_hash(path))
        save()
    report["status"] = "passed"
    report["dynamics_steps"] = 4 * config["steps"]
    report["derivative_products"] = 0
    save()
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
