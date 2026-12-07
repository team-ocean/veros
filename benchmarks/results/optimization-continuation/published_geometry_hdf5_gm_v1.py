"""Rebuild the omitted GM observer diagnostic from each saved history."""

import hashlib
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from published_directional_ordinary_v1 import read, write
from published_geometry_hdf5_exact_v1 import PREFIX as RESTART, references
from published_geometry_anchor_v1 import PAYLOAD, ROOT, sha256


PREFIX = "published-geometry-hdf5-gm-v1"
INPUTS = (
    "tau", "taum1", "temp", "salt", "eke", "Nsqr", "coriolis_t", "beta",
    "maskT", "maskU", "maskV", "maskW", "hfacU", "hfacV", "ht",
    "dxt", "dxu", "dyt", "dyu", "dzt", "dzw", "zt", "cost",
)
OUTPUTS = ("K_gm", "Ai_nz", "B1_gm")


def worker(spec, output):
    from benchmarks.ad_demos.baseline import configure

    configure("cpu")
    import jax
    import jax.numpy as jnp
    from veros.core.eke import set_eke_diffusivities_kernel
    from veros.core.isoneutral.isoneutral import isoneutral_diffusion_pre, isoneutral_diag_streamfunction_kernel
    from veros.routines import tracing_context
    from veros.setups.global_4deg import GlobalFourDegreeSetup
    from veros.state import get_default_state

    started = time.monotonic()
    prior = read(spec["observer"]["path"], spec["observer"]["sha256"])
    assert prior["status"] == "verified_immediate_hdf5_observation_difference"
    restart_spec = read(f"{RESTART}-specification.json", spec["restart_spec_sha256"])
    raw = read(f"{RESTART}/native.json", spec["restart_native_sha256"])
    _, _, (anchor, _, capture, (_, source, archived, path)) = references(restart_spec)
    assert source["published_research_head"] == spec["published_head"]
    assert sha256(PAYLOAD) == anchor["payload"]["sha256"]
    assert archived["config"]["physics"] == "default" and archived["config"]["neutral_policy"] == "nonstable"
    assert jax.default_backend() == "cpu" and jax.__version__ == source["runtime"]["jax"]
    indexed = {name: index for index, name in enumerate(capture["variable_names"])}
    with np.load(PAYLOAD, allow_pickle=False) as archive:
        arrays = {name: archive[f"leaf_{indexed[name]}"] for name in (*INPUTS, *OUTPUTS)}
    for name in INPUTS:
        assert hashlib.sha256(np.ascontiguousarray(arrays[name])).hexdigest() == raw["restored_hashes"][name]
    for name in OUTPUTS:
        assert hashlib.sha256(np.ascontiguousarray(arrays[name])).hexdigest() == path["boundaries"][0]["field_digests"][name]

    state = get_default_state()
    setup = GlobalFourDegreeSetup()
    with state.settings.unlock():
        setup.set_parameter(state)
        state.settings.enable_partial_cells = True
        state.settings.enable_streamfunction = False
        state.settings.enable_neutral_nonstable_zero_slope = True
        for name, value in capture["parameters"].items():
            setattr(state.settings, name, value)
    state.initialize_variables()
    with state.variables.unlock():
        state.variables.update({name: jnp.asarray(arrays[name]) for name in INPUTS})

    @jax.jit
    def derive(local, tau):
        with tracing_context(), local.variables.unlock():
            local.variables.tau = tau
            local.variables.update(set_eke_diffusivities_kernel(local))
            local.variables.update(isoneutral_diffusion_pre(local))
            local.variables.update(isoneutral_diag_streamfunction_kernel(local))
            return tuple(local.variables.get(name) for name in OUTPUTS)

    report = dict(status="measured_derived_gm_histories", inputs=list(INPUTS), lanes={}, new_ocean_steps=0,
                  new_ocean_products=0, compiled_diagnostic_calls=2)
    values = {}
    for label, slot in (("current", "tau"), ("previous", "taum1")):
        row = dict(slot=int(arrays[slot]), comparisons={})
        for name, actual in zip(OUTPUTS, derive(state, jnp.asarray(arrays[slot])), strict=True):
            actual = np.asarray(actual)
            expected = arrays[name]
            assert actual.shape == expected.shape and np.isfinite(actual).all()
            error = actual - expected
            row["comparisons"][name] = dict(
                max_absolute=float(abs(error).max()), relative_l2=float(np.linalg.norm(error) / np.linalg.norm(expected)),
                bitwise=hashlib.sha256(np.ascontiguousarray(actual)).hexdigest() ==
                hashlib.sha256(np.ascontiguousarray(expected)).hexdigest(),
            )
            values[f"{label}_{name}"] = actual
        report["lanes"][label] = row
    payload = output.with_name("diagnostics.npz")
    with payload.open("xb") as stream:
        np.savez_compressed(stream, **values)
    report.update(payload_sha256=sha256(payload), specification_sha256=sha256(ROOT / f"{PREFIX}-specification.json"),
                  producer_sha256=sha256(Path(__file__)), seconds=time.monotonic()-started)
    write(output, report)


def main():
    from benchmarks.ad_demos.baseline import guarded

    spec = read(f"{PREFIX}-specification.json")
    assert sha256(Path(__file__)) == spec["producer_sha256"]
    if sys.argv[1:] == ["--worker"]:
        worker(spec, ROOT / PREFIX / "native.json")
        return
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == spec["published_head"]
    assert not subprocess.check_output(["git", "status", "--porcelain"], text=True)
    (ROOT / PREFIX).mkdir()
    result = guarded([sys.executable, str(Path(__file__)), "--worker"], ROOT / f"{PREFIX}-guard.json",
                     timeout=45, memory_mib=1400, reserve_mib=1500)
    print(result, flush=True)


if __name__ == "__main__":
    main()
