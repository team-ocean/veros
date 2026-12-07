"""Check native global partial-cell preparation before geometry case execution."""

from pathlib import Path
import hashlib
import time

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from veros.diagnostics.cfl_monitor import CFLMonitor

root = Path(__file__).parent
output = root / "global-partial-turbulence-probe.json"
assert not output.exists()
config = dict(setup="global_4deg", physics="default", mode="study", steps=1,
              spinup_steps=12, neutral_policy="default", ram_checkpoints=4, disk_checkpoints=0, device="cpu")
started = time.perf_counter()
report = dict(status="running", config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              provenance=collect(config, source_directory=root / (output.stem + "-sources")),
              scope="Stock global_4deg geometry setup, default physics and neutral policy, 12 native preparation steps and one response step. Partial-cell midpoint bathymetry and surface pressure. No geometry-control optimization, derivative, independent reference or full matrix acceptance is inferred.")


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(config, CASES["geometry_local"])
    ocean.prepared.check_status(ocean.initial)
    final, _ = ocean.prepared.step(ocean.initial)
    ocean.prepared.check_status(final)
    state = ocean.prepared._make_state(final.variables)
    diagnostic = CFLMonitor(state)
    from veros.routines import tracing_context

    with tracing_context():
        cfl = diagnostic.finalize(state)
    cfl = {name: float(value) for name, value in cfl.items()}
    assert all(np.isfinite(value) for value in cfl.values())
    report["cfl"] = cfl
    report["fields"] = {}
    for name in ("temp", "salt", "u", "v", "tke", "eke", "kappaM", "kappaH", "K_gm", "K_diss_v"):
        values = np.asarray(getattr(final.variables, name))
        assert np.all(np.isfinite(values)), name
        report["fields"][name] = dict(minimum=float(values.min()), maximum=float(values.max()))
    settings = state.settings
    assert settings.enable_partial_cells and settings.enable_tke and settings.enable_eke and not settings.enable_streamfunction
    report["dimensions"] = [settings.nx, settings.ny, settings.nz]
    report["physics"] = {name: getattr(settings, name) for name in ("enable_partial_cells", "enable_tke", "enable_eke", "enable_neutral_diffusion", "enable_skew_diffusion", "enable_conserve_energy", "eq_of_state_type", "dt_mom", "dt_tracer")}
    report["iteration"] = int(final.variables.itt)
    report["time_seconds"] = float(final.variables.time)
    report["missing_geometry_interfaces"] = [name for owner, name in ((ocean.prepared, "grid_reference_error"), (ocean.sim, "wet_geometry_channel"), (ocean.sim, "rebuild_wet_forcing")) if not callable(getattr(owner, name, None))]
    report["status"] = "measured"
except Exception as error:
    report.update(status="error", error=dict(type=type(error).__name__, message=str(error)))
    save()
    raise
save()
print({name: report[name] for name in ("status", "seconds", "dimensions", "cfl", "missing_geometry_interfaces")})
