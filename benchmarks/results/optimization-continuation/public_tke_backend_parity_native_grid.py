"""Compare complete ordinary ocean timesteps on NumPy and JAX."""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

root = Path(__file__).resolve().parent
directory = root / "public-tke-backend-parity-native-grid"


def worker(backend):
    import mpi4py

    mpi4py.rc.initialize = False
    from veros import runtime_settings, veros_routine

    runtime_settings.mpi_comm = None
    runtime_settings.backend = backend
    runtime_settings.device = "cpu"
    runtime_settings.diskless_mode = True
    runtime_settings.use_special_tdma = False
    runtime_settings.linear_solver = "scipy_jax" if backend == "jax" else "scipy"
    if backend == "jax":
        import jax

        jax.config.update("jax_enable_x64", True)
    import numpy as np
    from veros.setups.acc_basic import ACCBasicSetup

    class Simulation(ACCBasicSetup):
        @veros_routine
        def set_diagnostics(self, state):
            for diagnostic in state.diagnostics.values():
                diagnostic.sampling_frequency = diagnostic.output_frequency = None

    simulation = Simulation(
        override=dict(
            nx=8,
            ny=8,
            nz=15,
            dt_mom=600,
            dt_tracer=600,
            enable_streamfunction=False,
            enable_tke=True,
            enable_tke_positive_diffusion=True,
            enable_neutral_diffusion=False,
            enable_skew_diffusion=False,
        )
    )
    simulation.setup()
    for _ in range(3):
        simulation.step(simulation.state)
    vs = simulation.state.variables
    assert np.isfinite(vs.temp).all() and np.isfinite(vs.tke).all()
    assert np.min(vs.tke_diss) >= 0
    path = directory / f"{backend}.npz"
    np.savez_compressed(path, **{name: np.asarray(value) for name, value in vs.items()})
    (directory / f"{backend}.json").write_text(
        json.dumps(
            dict(
                backend=backend,
                settings=dict(simulation.state.settings.items()),
                state=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
            ),
            indent=2,
        )
        + "\n"
    )


if len(sys.argv) > 1:
    worker(sys.argv[1])
    raise SystemExit()

assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
from benchmarks.ad_demos.baseline import configure

configure("cpu")
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
import numpy as np

started = time.perf_counter()
report = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    provenance=collect(dict(setup="acc", device="cpu"), source_directory=directory / "sources"),
    workers=[],
    checks=[],
    scope="Three complete ordinary ACC pressure-solver ocean steps with the opt-in policy on NumPy and JAX, nx=ny=8, nz=15. Check all state fields at the existing ordinary/compiled tolerance 2e-7 and nonnegative diagnosed TKE dissipation. This is a small backend-parity fixture, not a global scientific case.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    for backend in ("numpy", "jax"):
        log = directory / f"{backend}.log"
        with log.open("w") as stream:
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), backend],
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=dict(
                    os.environ,
                    JAX_PLATFORMS="cpu",
                    VEROS_BACKEND=backend,
                    OPENBLAS_NUM_THREADS="1",
                    OMP_NUM_THREADS="1",
                ),
                timeout=120,
            )
        report["workers"].append(dict(backend=backend, returncode=process.returncode, log=str(log)))
        save()
        assert process.returncode == 0, log.read_text()[-6000:]
    children = [json.loads((directory / f"{backend}.json").read_text()) for backend in ("numpy", "jax")]
    assert children[0]["settings"] == children[1]["settings"]
    for child in children:
        path = Path(child["state"]["path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == child["state"]["sha256"]
    with np.load(children[0]["state"]["path"]) as before, np.load(children[1]["state"]["path"]) as after:
        assert set(before.files) == set(after.files)
        for name in before.files:
            np.testing.assert_allclose(before[name], after[name], rtol=2e-7, atol=2e-7, err_msg=name)
            error = (
                float(np.max(abs(before[name] - after[name]))) if np.issubdtype(before[name].dtype, np.number) else 0
            )
            report["checks"].append(dict(name=name, passed=True, maximum_absolute_difference=error))
    report.update(status="passed", children=children)
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
