"""Reconstruct the archived surface conversion from forcing and tracer data."""

import ast
import hashlib
import json
from pathlib import Path
import re
import time
from zipfile import ZipFile

import h5netcdf
import numpy as np
from numpy.polynomial.legendre import leggauss

from passage_prescribed_density_runtime_v1 import checked, ref


ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-boundary-work-v1"


def document(source):
    return json.loads(checked(source).read_text())


def coefficients(archive, sources):
    with ZipFile(checked(archive)) as files:
        path = "veros/core/density/gsw.py"
        source = files.read(path)
        assert hashlib.sha256(source).hexdigest() == sources[path]
        tree = ast.parse(source)
    result = np.zeros(49)
    found = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and re.fullmatch(r"v\d{2}", target.id):
                index = int(target.id[1:])
                result[index] = ast.literal_eval(node.value)
                found.add(index)
    assert found == set(range(1, 49))
    return result


def specific_volume(s, t, p, v):
    """The unconstrained 48-term EOS evaluated before the reference-density subtraction."""
    sqrt_s = np.sqrt(s)
    denominator = (
        v[1]
        + t * (v[2] + t * (v[3] + t * v[4]))
        + s * (v[5] + t * (v[6] + t * v[7]) + sqrt_s * (v[8] + t * (v[9] + t * (v[10] + t * v[11]))))
        + p
        * (
            v[12]
            + t * (v[13] + t * v[14])
            + s * (v[15] + t * v[16])
            + p * (v[17] + t * (v[18] + t * v[19]) + s * v[20])
        )
    )
    numerator = (
        v[21]
        + t * (v[22] + t * (v[23] + t * (v[24] + t * v[25])))
        + s
        * (
            v[26]
            + t * (v[27] + t * (v[28] + t * (v[29] + t * v[30])))
            + s * v[36]
            + sqrt_s * (v[31] + t * (v[32] + t * (v[33] + t * (v[34] + t * v[35]))))
        )
        + p
        * (
            v[37]
            + t * (v[38] + t * (v[39] + t * v[40]))
            + s * (v[41] + t * v[42])
            + p * (v[43] + t * (v[44] + t * v[45] + s * v[46]) + p * (v[47] + t * v[48]))
        )
    )
    return numerator / denominator


def enthalpy_derivatives(salt, temp, pressure, eos, quadrature_size):
    nodes, weights = leggauss(quadrature_size)
    p = pressure * (nodes + 1) / 2
    step = 1e-24
    return (
        1e4
        * pressure
        / 2
        * np.array(
            [
                weights @ specific_volume(salt, temp + 1j * step, p, eos).imag / step,
                weights @ specific_volume(salt + 1j * step, temp, p, eos).imag / step,
            ]
        )
    )


def tracers(value, layout, shape):
    result = {}
    start = 0
    for field in layout:
        end = start + field["coordinates"]
        if field["field"] in ("temp", "salt"):
            result[field["field"]] = value[start:end].reshape(*shape, 3) * field["physical_scale"]
        start = end
    assert start == value.size
    return result


def phase_zero_fields(forcing, atmospheric, area):
    with h5netcdf.File(checked(forcing)) as main, h5netcdf.File(checked(atmospheric)) as ecmwf:
        qnet = -np.asarray(main.variables["q_net"], dtype=np.float64).T
        qnet[qnet <= -1e10] = 0
        qnet_mean = np.sum(qnet * area[..., None]) / (12 * area.sum())
        qnec = np.asarray(ecmwf.variables["Q3"][0], dtype=np.float64).T
        qnec[qnec <= -1e10] = 0
        return (
            qnet[..., 0] - qnet_mean,
            qnec,
            np.asarray(main.variables["sst"][0]).T,
            np.asarray(main.variables["sss"][0]).T,
        )


def main():
    started = time.monotonic()
    spec_ref = ref(ROOT / (PREFIX + "-specification.json"))
    spec = document(spec_ref)
    checked(spec["producer"])
    prior = document(spec["surface_screen"])
    prep = document(spec["preparation"])
    settings = prep["model_settings"]
    assert settings["eq_of_state_type"] == 5 and settings["enable_conserve_energy"]
    phase = document(spec["phase_native"])
    assert phase["clocks"] == {"time": 0, "itt": 3, "tau": 0, "taum1": 1, "taup1": 2}
    rho = phase["settings"]["rho_0"]
    grav = phase["settings"]["grav"]
    projection = document(document(spec["projected_replay"])["report"])
    layout = document(spec["packed_layout"])["fields"]
    eos = coefficients(spec["archived_source"], prep["provenance"]["source_sha256"])

    with (
        np.load(checked(spec["phase_arrays"]), allow_pickle=False) as data,
        np.load(checked(projection["projected_map"]), allow_pickle=False) as mapped,
        np.load(checked(projection["payload"]), allow_pickle=False) as observed,
    ):
        area = data["area_t"][2:-2, 2:-2]
        shape = data["maskT"][2:-2, 2:-2].shape
        assert shape == tuple(settings[axis] for axis in ("nx", "ny", "nz"))
        final = tracers(mapped["value"], layout, shape)
        baseline = tracers(mapped["expected"], layout, shape)
        for field in final:
            np.testing.assert_array_equal(final[field], baseline[field])
        qnet, qnec, sst, sss = phase_zero_fields(spec["forcing"], spec["atmospheric"], area)
        pressure = abs(data["zt"][-1])
        thickness = 2 * pressure
        assert thickness == observed["nominal_width"][0, -1] * 2
        rows = {}
        for i, (name, data_column) in enumerate(prior["columns"].items()):
            x, y = data_column["owned_index"]
            assert projection["columns"][i] == [x, y]
            assert data["maskT"][x + 2, y + 2, -1]
            temp_in = data["constructed_temp"][x + 2, y + 2, -1, 0]
            salt_in = data["constructed_salt"][x + 2, y + 2, -1, 0]
            temp_out = final["temp"][x, y, -1, 0]
            salt_out = final["salt"][x, y, -1, 0]
            assert temp_out > -12 and salt_out > 0.1
            feedback = qnec[x, y] * (sst[x, y] - temp_in)
            heat = qnet[x, y] + feedback
            temperature_flux = heat / (3991.86795711963 * rho)
            salinity_flux = (sss[x, y] - salt_in) * thickness / (30 * 86400)
            assert not (temp_in < -1.8 and temperature_flux < 0)
            derivatives = enthalpy_derivatives(salt_out, temp_out, pressure, eos, 12)
            np.testing.assert_allclose(
                derivatives, enthalpy_derivatives(salt_out, temp_out, pressure, eos, 24), rtol=2e-13
            )
            heat_work, salt_work = rho * derivatives * np.asarray([temperature_flux, salinity_flux])
            native = observed["P_diss_v"][i, -1] * observed["nominal_width"][i, -1] * rho
            np.testing.assert_allclose(
                heat_work + salt_work, native, rtol=spec["relative_tolerance"], atol=spec["absolute_tolerance_w_m2"]
            )
            rows[name] = dict(
                owned_index=[x, y],
                input_temp=float(temp_in),
                input_salt=float(salt_in),
                final_temp=float(temp_out),
                final_salt=float(salt_out),
                adjusted_prescribed_heat_flux_w_m2=float(qnet[x, y]),
                sst_feedback_heat_flux_w_m2=float(feedback),
                applied_heat_flux_w_m2=float(heat),
                salinity_restoring_flux_psu_m_s=float(salinity_flux),
                heat_work_debit_w_m2=float(heat_work),
                salt_work_debit_w_m2=float(salt_work),
                archived_work_debit_w_m2=float(native),
                reconstructed_work_debit_w_m2=float(heat_work + salt_work),
            )

    report = dict(
        status="verified_saved_surface_heat_and_salt_work",
        columns=rows,
        scope="Two archived phase-zero columns, using the original forcing data and occupied surface W metric. Specific-volume derivatives are reconstructed independently by pressure quadrature. This is the archived signed forcing term and does not change boundary energetics.",
        ordinary_steps=0,
        AD_calls=0,
        optimization_calls=0,
        specification=spec_ref,
        producer=ref(__file__),
        host_seconds=time.monotonic() - started,
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
