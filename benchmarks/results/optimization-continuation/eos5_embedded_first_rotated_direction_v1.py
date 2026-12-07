"""Locate the native updates between the verified first mixing and second opening."""

import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-first-rotated-direction-v1"
L = np.longdouble
SIDES = ((29, 5), (30, 5))
RADII = ("0.001", "0.0003")


def reference(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def checked(item):
    path = Path(item["path"])
    assert item == reference(path), path
    return path


def load(item):
    return json.loads(checked(item).read_text())


def arrays(item):
    with np.load(checked(item), allow_pickle=False) as saved:
        return dict(saved)


def centered(samples, radius, field):
    return (samples[radius][field] - samples["-" + radius][field]) / (2 * L(radius))


def direction_error(measured, analytic):
    magnitude = np.linalg.norm(measured)
    return float(np.linalg.norm(measured - analytic) / magnitude) if magnitude else None


def main():
    begin = perf_counter()
    spec_path = B / f"{STEM}-specification.json"
    spec = json.loads(spec_path.read_text())
    assert spec["producer"] == reference(__file__)
    first = load(spec["first_direction"])
    signed = load(spec["signed_work"])
    settings = load(spec["native_settings"])["response_settings"]
    assert first["first_embedded_mixing_tangent_accepted"] and signed["aligned_native_control_cases"] == 5
    derivative = arrays(first["first_corrected_direction"])
    rho = L(settings["rho_0"])
    alpha = L(settings["AB_eps"])
    tracer_dt = L(settings["dt_tracer"])
    samples = {}
    face_order = []
    for beta, item in spec["native_runs"].items():
        live = load(item)
        assert live["status"] == "verified" and live["first_common_native_correction_verified"]
        definition = load(live["specification"])
        assert definition["control"] == float(beta)
        pair = load(signed["work_pair_results"][beta]["first"])
        assert pair["status"] == "verified"
        endpoints = arrays(pair["embedded_endpoints"])
        work = arrays(pair["owner_work"])
        owners = [tuple(map(int, cell)) for cell in work["cells"]]
        replacement = arrays(pair["momentum_output"])
        check_order = list(replacement)
        if beta == "0":
            face_order = check_order
        assert check_order == face_order and len(face_order) == 5
        boundary = arrays(live["boundaries"])
        values = {}
        with np.load(checked(live["completed_state"]), allow_pickle=False) as final:
            tau = int(final["tau"])
            kbot = final["kbot"]
            widths = final["dzw"].astype(L)
            widths[-1] /= 2
            areas = final["area_t"]
            currents = {key: final[key][..., tau] for key in ("temp", "salt", "temp_low", "salt_low",
                                                              "tke", "eke", "eke_low", "u", "v")}
            for i, (x, y) in enumerate(SIDES):
                side = ("west", "east")[i]
                k = int(kbot[x, y]) - 1
                weight = rho * L(areas[x, y]) * widths[k:]
                high = np.stack([currents[key][x, y, k:] for key in ("temp", "salt")])
                low = np.stack([currents[key][x, y, k:] for key in ("temp_low", "salt_low")])
                assert np.array_equal(high, endpoints[f"column{i}_high"])
                assert np.array_equal(low, endpoints[f"column{i}_low"])
                values[f"{side}_tracers"] = high.astype(L) + low.astype(L)

                eddy = currents["eke"][x, y, k:].astype(L) + currents["eke_low"][x, y, k:].astype(L)
                assert abs(np.dot(weight, eddy - endpoints[f"column{i}_eddies"].astype(L))) <= L(".01")
                values[f"{side}_eddy_stock"] = eddy

                native = currents["tke"][x, y, k:].astype(L)
                col = endpoints[f"column{i}_turbulence"].astype(L)
                j = owners.index((x, y))
                advection = tracer_dt * (
                    (L("1.5") + alpha) * boundary["TKE_close_advection"][j, k:].astype(L)
                    - (L(".5") + alpha) * boundary["TKE_open_prior_advection"][j, k:].astype(L)
                )
                assert abs(np.dot(weight, native - col - advection)) <= L(".01")
                values[f"{side}_native_turbulence"] = native
                values[f"{side}_prepared_turbulence"] = col
                values[f"{side}_turbulence_transport"] = advection
                values[f"{side}_volume_weight"] = weight
            thickness = final["dzt"].astype(L)
            face_areas = {axis: final[f"area_{axis}"] for axis in ("u", "v")}
            masks = {axis: final[f"mask{axis.upper()}"] for axis in ("u", "v")}
            for name in face_order:
                axis, x, y = name.split("-")
                x, y = int(x), int(y)
                wet = masks[axis][x, y]
                values[f"{name}_native"] = currents[axis][x, y, wet].astype(L)
                values[f"{name}_prepared"] = replacement[name].astype(L)
                values[f"{name}_mass"] = rho * L(face_areas[axis][x, y]) * thickness[wet]
        samples[beta] = values
    baseline = samples["0"]
    checks = {}
    for radius in RADII:
        sides = {}
        for side in ("west", "east"):
            weights = baseline[f"{side}_volume_weight"]
            transport = centered(samples, radius, f"{side}_turbulence_transport")
            predicted = {
                "tracers": derivative[f"{side}_high"].astype(L) + derivative[f"{side}_low"].astype(L),
                "eddy_stock": derivative[f"{side}_eddy_energy"].astype(L),
                "prepared_turbulence": derivative[f"{side}_energy"].astype(L),
                "native_turbulence": derivative[f"{side}_energy"].astype(L),
            }
            estimates = {}
            for name, analytic in predicted.items():
                measured = centered(samples, radius, f"{side}_{name}")
                estimates[name] = direction_error(measured, analytic)
            residual = centered(samples, radius, f"{side}_native_turbulence") - predicted["native_turbulence"]
            sides[side] = dict(
                relative_l2_direction_error=estimates,
                omitted_native_turbulence_transport_J=float(L(radius) * np.dot(weights, transport)),
                native_turbulence_residual_after_accounting_for_measured_transport_J=float(
                    L(radius) * np.dot(weights, residual - transport)
                ),
            )
        faces = {}
        for i, name in enumerate(face_order):
            actual = centered(samples, radius, f"{name}_native")
            prepared = centered(samples, radius, f"{name}_prepared")
            analytic = derivative[f"velocity_{i}"].astype(L)
            weight = baseline[f"{name}_mass"] * baseline[f"{name}_native"] * L(radius)
            faces[name] = dict(
                native_minus_prepared_kinetic_work_J=float(np.dot(weight, actual - prepared)),
                actual_minus_analytic_kinetic_work_J=float(np.dot(weight, actual - analytic)),
                prepared_direction_relative_l2_error=direction_error(prepared, analytic),
            )
        checks[radius] = dict(columns=sides, faces=faces)
    result = dict(
        verified=True,
        specification=reference(spec_path),
        native_direction_accepted=False,
        scope="The first live tracer arrays carry both prepared parts exactly. Turbulence includes "
              "the explicit native transport term and the rotated eddy stock meets the original "
              "paired work tolerance. The two original signed scales quantify mismatch of the "
              "analytical prepared directions against native outputs. Measured centered "
              "differences are attribution evidence and not an independent native derivative.",
        comparisons=checks,
        seconds=perf_counter() - begin,
        peak_memory_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    assert result["peak_memory_mib"] <= spec["budget"]["process_memory_mib"]
    with (B / f"{STEM}.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
