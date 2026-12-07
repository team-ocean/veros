"""Recover exact archived boundary inputs and compare surface work with wind work."""

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from zipfile import ZipFile

import numpy as np
from numpy.polynomial.legendre import leggauss

from global_adjustment_boundary_work_v3 import coefficients, document, phase_zero_fields, specific_volume, tracers
from passage_prescribed_density_runtime_v1 import checked, ref


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
PREFIX = "global-adjustment-boundary-coverage-v2"


def write(path, data):
    with path.open("x") as output:
        json.dump(data, output, indent=2)
        output.write("\n")


def launch(spec):
    from benchmarks.ad_demos.baseline import guarded
    import psutil

    prep = document(spec["preparation"])
    proof = prep["provenance"]
    budget = spec["budget"]
    output = ROOT / (PREFIX + "-result.json")
    assert not output.exists() and not output.with_suffix(".log").exists()
    assert psutil.virtual_memory().available / 2**20 >= budget["memory_mib"] + budget["reserve_mib"]
    with tempfile.TemporaryDirectory(prefix="veros-boundary-coverage-") as temporary:
        checkout = Path(temporary)
        with ZipFile(checked(spec["archived_source"])) as archive:
            for name, digest in proof["source_sha256"].items():
                path = checkout / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(name))
                checked(dict(path=str(path), sha256=digest))
        for name, digest in proof["native_extensions"].items():
            shutil.copyfile(checked(dict(path=str(REPO / name), sha256=digest)), checkout / name)
        manifest = Path("veros/setups/global_4deg/assets.json")
        assert json.loads((REPO / manifest).read_text()) == {
            key: {name: item[name] for name in ("url", "md5")} for key, item in proof["assets"].items()
        }
        shutil.copyfile(REPO / manifest, checkout / manifest)
        for key in ("forcing", "atmospheric"):
            asset = checked(spec[key])
            destination = checkout / "assets" / "global_4deg" / asset.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(asset, destination)
        env = dict(
            PYTHONPATH=str(checkout),
            VEROS_ASSET_DIR=str(checkout / "assets"),
            JAX_PLATFORMS="cpu",
            UCX_TLS="self",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            VEROS_USE_SPECIAL_TDMA="0",
            XLA_FLAGS="",
            JAX_ENABLE_COMPILATION_CACHE="false",
        )
        os.environ.update(env)
        os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:6]))
        os.chdir(checkout)
        result = guarded(
            [sys.executable, str(Path(__file__)), str(output)],
            output,
            timeout=budget["timeout_seconds"],
            memory_mib=budget["memory_mib"],
            reserve_mib=budget["reserve_mib"],
        )
    print(result["status"], result["resource_budget"], flush=True)
    if result["status"] != "verified_archived_surface_work_coverage":
        raise SystemExit(1)


def native_boundary(spec, settings, phase, final):
    from benchmarks.ad_demos.baseline import configure

    configure("cpu")
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros.core import thermodynamics
    from veros.core.operators import at, update
    from veros.integration import PreparedIntegrator
    from veros.ocean_response import OceanMap
    from veros.routines import tracing_context

    def reject(*args, **kwargs):
        raise AssertionError("This budget permits no ocean timesteps or products")

    PreparedIntegrator.step = PreparedIntegrator.advance = OceanMap.mapping = reject
    snapshot = document(spec["preparation"])
    assert jax.default_backend() == "cpu" and jax.__version__ == snapshot["provenance"]["versions"]["jax"]
    case = CASES["geometry_equilibrium"]
    assert case.response == "equilibrium" and snapshot["config"]["spinup_steps"] == 0
    ocean = ResearchOcean({**snapshot["config"], "device": "cpu"}, case)
    for key in ("dt_mom", "dt_tracer", "enable_partial_cells", "enable_conserve_energy", "eq_of_state_type", "rho_0"):
        assert getattr(ocean.sim.state.settings, key) == settings[key], key
    _, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    model = OceanMap(ocean.prepared, parameters, ocean.observe, period_steps=1, phases=(), ram_checkpoints=4)
    with np.load(checked(snapshot["samples"][-1]["packed_state"]), allow_pickle=False) as packed:
        carry, parameters = model.construct(packed["state"], packed["inputs"])
    shell = ocean.prepared._make_state(carry.variables, parameters)
    vs = shell.variables
    assert [int(getattr(vs, name)) for name in ("time", "itt", "tau", "taum1", "taup1")] == [0, 3, 0, 1, 2]
    for name in ("temp", "salt", "tke"):
        np.testing.assert_array_equal(np.asarray(getattr(vs, name)), phase[f"constructed_{name}"])
    for name in ("maskT", "maskW", "area_t", "zt", "dzw"):
        np.testing.assert_array_equal(np.asarray(getattr(vs, name)), phase[name])
    with tracing_context(), vs.unlock():
        ocean.sim.set_forcing(shell)
        for name in ("temp", "salt"):
            value = update(getattr(vs, name), at[2:-2, 2:-2, :, 2], jnp.asarray(final[name][..., 0]))
            setattr(vs, name, value)
        vs.update(thermodynamics.calc_eq_of_state(shell, 2))
        term = thermodynamics.diag_P_diss_v(shell).P_diss_v

    fields = (
        "qnet",
        "qnec",
        "sst_clim",
        "sss_clim",
        "geometry_reference_wet",
        "geometry_forcing_x",
        "geometry_forcing_y",
        "forc_temp_surface",
        "forc_salt_surface",
        "forc_tke_surface",
        "surface_taux",
        "surface_tauy",
        "dzt",
        "research_heat_mean",
        "research_heat_seasonal",
        "research_salt_mean",
        "research_salt_seasonal",
    )
    return {name: np.asarray(getattr(vs, name)) for name in fields} | {
        "P_diss_v": np.asarray(term),
        "int_drhodT_surface": np.asarray(vs.int_drhodT[..., -1, 2]),
        "int_drhodS_surface": np.asarray(vs.int_drhodS[..., -1, 2]),
    }


def independent_surface(spec, phase, final, native, eos, rho, grav):
    owned = np.s_[2:-2, 2:-2]
    area = phase["area_t"][owned]
    wet = phase["maskT"][owned][..., -1]
    donor = wet & ~native["geometry_reference_wet"][owned]
    x = native["geometry_forcing_x"][owned][donor] - 2
    y = native["geometry_forcing_y"][owned][donor] - 2
    assert np.all((0 <= x) & (x < wet.shape[0]) & (0 <= y) & (y < wet.shape[1]))
    assert np.all(native["geometry_reference_wet"][owned][x, y])
    baseline = phase_zero_fields(spec["forcing"], spec["atmospheric"], area)
    for name, raw in zip(("qnet", "qnec", "sst_clim", "sss_clim"), baseline, strict=True):
        raw[donor] = raw[x, y]
        np.testing.assert_allclose(raw[wet], native[name][owned][..., 0][wet], rtol=2e-13, atol=1e-12)
    qnet, qnec, sst, sss = baseline
    old_temp = phase["constructed_temp"][owned][..., -1, 0]
    old_salt = phase["constructed_salt"][owned][..., -1, 0]
    cp = 3991.86795711963
    temp_flux = (qnet + qnec * (sst - old_temp)) / (cp * rho)
    salt_flux = (sss - old_salt) * native["dzt"][-1] / (30 * 86400)
    no_ice = ~((old_temp < -1.8) & (temp_flux < 0))
    temp_flux = np.where(wet & no_ice, temp_flux, 0)
    salt_flux = np.where(wet & no_ice, salt_flux, 0)
    eligible = wet & (old_temp >= -1.8)
    weights = area * eligible
    control_maxima = {}
    for kind, flux, conversion in (("heat", temp_flux, 1 / (cp * rho)), ("salt", salt_flux, 1)):
        control = (native[f"research_{kind}_mean"] + native[f"research_{kind}_seasonal"])[owned] * wet
        control_maxima[kind] = float(np.max(np.abs(control)))
        flux += np.where(eligible, control - np.sum(control * weights) / weights.sum(), 0) * conversion
    np.testing.assert_allclose(temp_flux, native["forc_temp_surface"][owned], rtol=2e-13, atol=1e-16)
    np.testing.assert_allclose(salt_flux, native["forc_salt_surface"][owned], rtol=2e-13, atol=1e-16)

    u = 0.5 * (native["surface_taux"][owned] + native["surface_taux"][1:-3, 2:-2])
    v = 0.5 * (native["surface_tauy"][owned] + native["surface_tauy"][2:-2, 1:-3])
    wind = rho * (np.hypot(u, v) / rho) ** 1.5
    np.testing.assert_allclose(wind[wet], rho * native["forc_tke_surface"][owned][wet], rtol=2e-13)

    pressure = abs(phase["zt"][-1])
    temp = final["temp"][..., -1, 0][wet, None]
    salt = final["salt"][..., -1, 0][wet, None]
    assert np.all(temp > -12) and np.all(salt > 0.1)

    def enthalpy_derivatives(order):
        nodes, weights = leggauss(order)
        p = pressure * (nodes + 1) / 2
        step = 1e-24
        values = (specific_volume(salt, temp + 1j * step, p, eos), specific_volume(salt + 1j * step, temp, p, eos))
        return 1e4 * pressure / 2 * np.asarray([value.imag @ weights / step for value in values])

    derivatives = enthalpy_derivatives(12)
    np.testing.assert_allclose(derivatives, enthalpy_derivatives(24), rtol=2e-13, atol=1e-16)
    heat, salt_work = np.zeros_like(area), np.zeros_like(area)
    heat[wet], salt_work[wet] = rho * derivatives * np.asarray([temp_flux[wet], salt_flux[wet]])
    archived = rho * (phase["dzw"][-1] / 2) * native["P_diss_v"][owned][..., -1]
    native_heat = -grav * native["int_drhodT_surface"][owned] * native["forc_temp_surface"][owned]
    native_salt = -grav * native["int_drhodS_surface"][owned] * native["forc_salt_surface"][owned]
    relative = spec["relative_tolerance"]
    absolute = spec["absolute_tolerance_w_m2"]
    np.testing.assert_allclose((native_heat + native_salt)[wet], archived[wet], rtol=2e-13, atol=1e-16)
    np.testing.assert_allclose(heat[wet], native_heat[wet], rtol=relative, atol=absolute)
    np.testing.assert_allclose(salt_work[wet], native_salt[wet], rtol=relative, atol=absolute)
    # Relative error on the signed sum is ill-conditioned when the two terms cancel.
    tolerance = 2 * absolute + relative * (np.abs(native_heat) + np.abs(native_salt)) + 1e-16
    assert np.all(np.abs(heat + salt_work - archived)[wet] <= tolerance[wet])
    return wet, donor, heat, salt_work, wind, tolerance, archived, control_maxima


def worker(spec, output):
    started = time.monotonic()
    prep = document(spec["preparation"])
    proof = document(spec["deficit_support"])
    prior = document(spec["two_column_verification"])
    layout = document(spec["packed_layout"])["fields"]
    settings = prep["model_settings"]
    rho = settings["rho_0"]
    phase = np.load(checked(spec["phase_arrays"]), allow_pickle=False)
    shape = tuple(settings[key] for key in ("nx", "ny", "nz"))
    final = tracers(phase["packed_replay"], layout, shape)
    native = native_boundary(spec, settings, phase, final)
    payload = output.with_name(PREFIX + "-native.npz")
    with payload.open("xb") as archive:
        np.savez_compressed(archive, **native)
    eos = coefficients(spec["archived_source"], prep["provenance"]["source_sha256"])
    wet, donor, heat, salt, wind, tolerance, work, controls = independent_surface(
        spec, phase, final, native, eos, rho, settings["grav"]
    )
    assert int(wet.sum()) == proof["wet_columns"]
    area = phase["area_t"][2:-2, 2:-2]
    empty = wet & np.all(phase["constructed_tke"][2:-2, 2:-2, :, 0] <= 0, axis=-1)
    certified = np.zeros_like(wet)
    x, y = np.asarray(proof["certified_owned_horizontal_indices"]).T
    certified[x, y] = True
    assert np.all(~certified | wet) and int(certified.sum()) == proof["certified_negative_rhs_columns"]
    assert int((empty & certified).sum()) == proof["certified_negative_rhs_all_zero_input_columns"]
    for row in prior["columns"].values():
        location = tuple(row["owned_index"])
        np.testing.assert_allclose(
            work[location],
            row["archived_work_debit_w_m2"],
            rtol=spec["relative_tolerance"],
            atol=spec["absolute_tolerance_w_m2"],
        )
    gap = heat + salt - wind
    unresolved = np.abs(gap) <= tolerance
    surplus = gap > tolerance

    def group(mask):
        return dict(
            columns=int(mask.sum()),
            restored_donor_columns=int((mask & donor).sum()),
            boundary_debit_exceeds_wind=int((mask & surplus).sum()),
            sign_indeterminate=int((mask & unresolved).sum()),
            heating_and_freshening_both_debit=int((mask & (heat > tolerance) & (salt > tolerance)).sum()),
            net_boundary_debit_w=float(np.sum(area[mask] * gap[mask])),
        )

    rows = [
        dict(
            owned_index=[int(i), int(j)],
            zero_incoming_tke=bool(empty[i, j]),
            used_donor=bool(donor[i, j]),
            heat_w_m2=float(heat[i, j]),
            salt_w_m2=float(salt[i, j]),
            wind_w_m2=float(wind[i, j]),
            net_boundary_debit_w_m2=float(gap[i, j]),
        )
        for i, j in zip(x, y, strict=True)
    ]
    report = dict(
        status="verified_archived_surface_work_coverage",
        ordinary_steps=0,
        AD_calls=0,
        scope="The archived 4° phase-zero boundary work and wind input. Coverage measures only the surface terms. Other TKE sources, fluxes, and damping enter the full column balance.",
        diagnosed_columns=dict(
            all_wet=group(wet), certified=group(certified), certified_zero_stock=group(certified & empty)
        ),
        certified_columns=rows,
        heat_and_salt_control_maxima=controls,
        native_forcing_payload=ref(payload),
        maximum_reconstruction_error_w_m2=float(np.max(np.abs((heat + salt - work)[wet]))),
        specification=ref(ROOT / (PREFIX + "-specification.json")),
        producer=ref(__file__),
        host_seconds=time.monotonic() - started,
    )
    write(output, report)


if __name__ == "__main__":
    specification = document(ref(ROOT / (PREFIX + "-specification.json")))
    checked(specification["producer"])
    if len(sys.argv) == 1:
        launch(specification)
    else:
        worker(specification, Path(sys.argv[1]))
