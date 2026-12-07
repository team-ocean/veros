"""Allocate measured staggered momentum work to two live tracer columns."""
import os

os.environ["VEROS_BACKEND"] = "numpy"
from pathlib import Path
import hashlib
import json
import time
import sys
import traceback
import numpy as np

from veros.state import get_default_state
from veros.core.friction import implicit_vert_friction
from veros.core.tke import set_tke_diffusivities_kernel

B = Path(__file__).resolve().parent
SP = Path(sys.argv[1])
SPEC = json.loads(SP.read_text())
OUT = Path(SPEC["out"])
OUT.mkdir(exist_ok=False)
L = np.longdouble
EPS = L(np.finfo(float).eps)
START = time.perf_counter()
r = dict(status="running", checks=[], native_friction_stage_calls=0, new_full_steps=0, new_AD=0)


def ref(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(record):
    path = Path(record["path"])
    assert ref(path) == record, path
    return path


def load(record):
    return json.loads(checked(record).read_text())


def save():
    r["seconds"] = time.perf_counter() - START
    (OUT / "result.json").write_text(json.dumps(r, indent=2) + "\n")


def check(value, name):
    r["checks"].append(dict(name=name, passed=bool(value)))
    save()
    assert value, name


def map_to_tracer(u, v, archive):
    dxu, dxt = archive["dxu"].astype(L), archive["dxt"].astype(L)
    area, varea = archive["area_t"].astype(L), archive["area_v"].astype(L)
    zonal = (dxu[2:-2, None, None] * u[2:-2, 2:-2] + dxu[1:-3, None, None] * u[1:-3, 2:-2]) / (
        2 * dxt[2:-2, None, None]
    )
    meridional = (varea[2:-2, 2:-2, None] * v[2:-2, 2:-2] + varea[2:-2, 1:-3, None] * v[2:-2, 1:-3]) / (
        2 * area[2:-2, 2:-2, None]
    )
    return zonal + meridional


try:
    checked(SPEC["producer"])
    for src in SPEC["sources"]:
        checked(src)
    metadata = load(SPEC["archive_result"])
    archived_handoff = load(SPEC["prior_handoff"])
    check(archived_handoff["native_friction_handoff_verified"], "verified preceding work and shear")
    settings = dict(metadata["response_settings"], dt_mom=SPEC["dt_mom"], dt_tracer=SPEC["dt_tracer"])
    check(
        settings["enable_cyclic_x"]
        and not settings["enable_partial_cells"]
        and settings["enable_implicit_vert_friction"]
        and not settings["enable_explicit_vert_friction"]
        and not settings["enable_TEM_friction"],
        "archived implicit vertical diffusion stage",
    )
    with np.load(checked(SPEC["state"]), allow_pickle=False) as z:
        fields = (
            "u",
            "v",
            "du_mix",
            "dv_mix",
            "kappaM",
            "K_diss_v",
            "dzt",
            "dzw",
            "kbot",
            "maskT",
            "maskU",
            "maskV",
            "maskW",
            "dxt",
            "dxu",
            "area_t",
            "area_u",
            "area_v",
            "tau",
            "taum1",
            "taup1",
            "zw",
            "ht",
            "tke",
            "Nsqr",
            "mxl",
            "sqrttke",
            "Prandtlnumber",
            "zt",
            "temp",
            "salt",
            "eke",
            "eke_diss_iw",
        )
        data = {k: z[k] for k in fields}
    previous, current, unused = (int(data[k]) for k in ("tau", "taup1", "taum1"))
    parent = load(SPEC["pair_admission"])
    pair = parent["selection"]["selected"]
    ids = [tuple(pair["seed"]), tuple(pair["neighbor"])]
    past = {}
    prior_stage = SPEC.get("previous_stage")
    if prior_stage is None:
        x, y = ids[0]
        k = int(data["kbot"][x, y]) - 1
        data["tke"][x, y, k:, previous] *= np.exp(SPEC["beta"])
    else:
        old_stage = load(prior_stage)
        old_root = load(SPEC["previous_root"])
        check(
            old_stage["shared_face_work_verified"] and old_root["shared_face_mixing_verified"],
            "verified previous half-step",
        )
        velocities = Path(checked(old_stage["face_endpoints"]))
        with np.load(velocities, allow_pickle=False) as z:
            for face in old_stage["face_ledger"]:
                kind = face["axis"]
                x, y = face["index"]
                mask = data["mask" + kind.upper()][x, y]
                values = z[f"{kind}-{x}-{y}"]
                check(np.array_equal(values[~mask], data[kind][x, y, ~mask, previous]), "dry face values unchanged")
                data[kind][x, y, mask, previous] = values[mask]
        for case in old_root["columns"]:
            x, y = xy = tuple(case["index"])
            k = int(data["kbot"][x, y]) - 1
            with np.load(checked(case["physical"]["endpoint"]), allow_pickle=False) as z:
                past[xy] = {key: z[key] for key in z.files}
            check(
                float(past[xy]["elapsed_source"]) == settings["dt_mom"]
                and float(past[xy]["elapsed_tracer"]) == settings["dt_tracer"],
                "exact previous half-step clocks",
            )
            with np.load(checked(case["physical"]["accepted"]), allow_pickle=False) as z:
                Nnew = z["Nnew"]
            data["tke"][x, y, k:, previous] = past[xy]["energy"]
            data["Nsqr"][x, y, k:, previous] = Nnew
    state = get_default_state()
    relevant = (
        "nx",
        "ny",
        "nz",
        "enable_cyclic_x",
        "enable_partial_cells",
        "dt_mom",
        "dt_tracer",
        "enable_tke",
        "enable_eke",
        "enable_idemix",
        "enable_conserve_energy",
        "tke_mxl_choice",
        "mxl_min",
        "c_k",
        "kappaM_min",
        "kappaM_max",
        "kappaH_min",
        "enable_kappaH_profile",
        "enable_Prandtl_tke",
    )
    with state.settings.unlock():
        for key in relevant:
            setattr(state.settings, key, settings[key])
    state.initialize_variables()
    vs = state.variables
    with vs.unlock():
        for key in (
            "u",
            "v",
            "du_mix",
            "dv_mix",
            "kappaM",
            "dzt",
            "dzw",
            "kbot",
            "maskT",
            "maskU",
            "maskV",
            "dxt",
            "dxu",
            "area_t",
            "area_v",
            "maskW",
            "zw",
            "ht",
            "tke",
            "Nsqr",
            "mxl",
            "sqrttke",
            "Prandtlnumber",
        ):
            setattr(vs, key, data[key].copy())
        vs.K_diss_v = np.zeros_like(data["K_diss_v"])
        vs.tau = previous
        vs.taup1 = current
        vs.taum1 = unused
    viscosity = np.asarray(set_tke_diffusivities_kernel(state).kappaM)
    check(
        np.all(np.isfinite(viscosity)) and np.all(viscosity >= settings["kappaM_min"]),
        "finite native incoming viscosity",
    )
    initial = load(SPEC["predictor_initial"])
    midpoint = load(SPEC["predictor_midpoint"])
    check(
        initial["shared_face_work_verified"] and midpoint["shared_face_work_verified"],
        "causal half-step native viscosities verified",
    )
    viscosity = viscosity.copy()
    r["averaged_columns"] = []
    for before_case, mid_case, ij in zip(initial["columns"], midpoint["columns"], ids):
        check(
            tuple(before_case["index"]) == tuple(mid_case["index"]) == ij,
            "same spatial source for initial and midpoint viscosities",
        )
        x, y = ij
        k = int(data["kbot"][x, y]) - 1
        with np.load(checked(before_case["handoff"]), allow_pickle=False) as a, np.load(
            checked(mid_case["handoff"]), allow_pickle=False
        ) as b:
            left = a["incoming_viscosity"]
            right = b["incoming_viscosity"]
            check(
                np.array_equal(viscosity[x, y, k:], left)
                and np.array_equal(data["tke"][x, y, k:, previous], a["energy"])
                and float(a["elapsed_source"]) == 0
                and float(b["elapsed_source"]) == 450,
                "identical initial state and its causal midpoint only",
            )
            viscosity[x, y, k:] = (left + right) / 2
            r["averaged_columns"].append(dict(index=list(ij), average=viscosity[x, y, k:].tolist()))
    check(
        len(r["averaged_columns"]) == 2 and np.all(viscosity >= settings["kappaM_min"]),
        "average both live columns inside the native viscosity bounds",
    )
    data["kappaM"] = viscosity
    with vs.unlock():
        vs.kappaM = viscosity
    out = implicit_vert_friction(state)
    r["native_friction_stage_calls"] += 1
    interior = (slice(2, -2), slice(2, -2))
    native = np.asarray(out.K_diss_v)[interior]
    work_fields = []
    shear_fields = []
    native_power_fields = []
    resolved = []
    scales = []
    h = data["dzt"].astype(L)
    d = data["dzw"].astype(L)
    dt = L(settings["dt_mom"])
    for component in ("u", "v"):
        original = data[component][..., previous].astype(L)
        updated = np.asarray(getattr(out, component))[..., current].astype(L)
        mask = data["mask" + component.upper()]
        cell_measure = data["area_" + component][interior].astype(L)
        measure = cell_measure[..., None] * mask[interior] * h
        delta = updated - original
        loss = -np.sum(measure * delta[interior] * (updated[interior] + original[interior]) / 2, axis=2)
        scale = np.sum(measure * (original[interior] ** 2 + updated[interior] ** 2) / 2, axis=2)
        resolved.append(loss)
        scales.append(scale)
        before = np.diff(original, axis=2) / d[:-1]
        after = np.diff(updated, axis=2) / d[:-1]
        midpoint = (before + after) / 2
        mu = data["kappaM"].astype(L)
        face_range = (slice(1, -2), slice(1, -2), slice(None, -1))
        neighbor = (
            (slice(2, -1), slice(1, -2), slice(None, -1))
            if component == "u"
            else (slice(1, -2), slice(2, -1), slice(None, -1))
        )
        between_wet = mask[..., 1:] & mask[..., :-1]
        usable = between_wet[1:-2, 1:-2]
        check(
            not np.any(between_wet[2:-2, [1, -3]])
            if component == "v"
            else np.array_equal(between_wet[1, 2:-2], between_wet[-3, 2:-2]),
            "native exterior boundary " + component,
        )
        face_mu = (mu[face_range] + mu[neighbor]) / 2
        stress = face_mu * after[1:-2, 1:-2]
        local_mid = midpoint[1:-2, 1:-2]
        work = np.zeros(original.shape, dtype=L)
        shear = np.zeros_like(work)
        work[face_range] = np.where(usable, stress * local_mid, 0)
        shear[face_range] = np.where(usable, local_mid**2, 0)
        check(np.all(work[..., :-1][~between_wet] == 0), "dry interfaces carry zero work " + component)
        if component == "u":
            seam = np.max(np.abs(work[1, 2:-2] - work[-3, 2:-2]))
            check(seam <= 500 * EPS * np.max(np.abs(work)), "periodic face work is single valued")
        per_face = dt * cell_measure * np.sum(d * work[interior], axis=2)
        check(
            np.all(np.abs(per_face - loss) <= 500 * EPS * scale), "original face kinetic work consistency " + component
        )
        reconstructed_native = np.zeros_like(work)
        reconstructed_native[face_range] = np.where(usable, stress * before[1:-2, 1:-2], 0)
        native_power_fields.append(reconstructed_native)
        work_fields.append(work)
        shear_fields.append(shear)
    mapped = map_to_tracer(*work_fields, data)
    carried = map_to_tracer(*shear_fields, data)
    reconstructed = map_to_tracer(*native_power_fields, data)
    check(
        np.max(np.abs(reconstructed - native)) <= 500 * EPS * np.max(np.abs(native)),
        "native stage work lineage from fixed incoming viscosity",
    )
    measure = data["area_t"][interior].astype(L)[..., None] * d
    check(np.all(mapped[~data["maskW"][interior]] == 0), "no registered work in dry tracer cells")
    mapped_work = dt * np.sum(measure * mapped)
    resolved_work = sum(np.sum(loss) for loss in resolved)
    original_work = dt * np.sum(measure * native.astype(L))
    tolerance = 500 * EPS * sum(np.sum(scale) for scale in scales)
    r.update(
        mapped_minus_resolved_J=float((mapped_work - resolved_work) * L(settings["rho_0"])),
        work_error_bound_J=float(tolerance * L(settings["rho_0"])),
        native_minus_resolved_J=float((original_work - resolved_work) * L(settings["rho_0"])),
        mapped_work_J=float(mapped_work * L(settings["rho_0"])),
        resolved_work_J=float(resolved_work * L(settings["rho_0"])),
    )
    check(abs(mapped_work - resolved_work) <= tolerance, "global mapped friction credit equals resolved kinetic loss")
    parent = load(SPEC["pair_admission"])
    pair = parent["selection"]["selected"]
    ids = [tuple(pair["seed"]), tuple(pair["neighbor"])]
    i, j = ids[0]
    check(ids[1] == (i + 1, j), "frozen east-west neighbor pair")
    with np.load(checked(archived_handoff["handoff"]), allow_pickle=False) as z:
        prior_shear = z["preceding_shear_squared"]
    owners = {}
    r["columns"] = []
    rho = L(settings["rho_0"])
    allocations = []
    for index in ids:
        x, y = index
        k = int(data["kbot"][x, y]) - 1
        local = mapped[x - 2, y - 2, k:]
        carried_column = past.get(index)
        history = prior_shear[x - 2, y - 2, k:] if carried_column is None else carried_column["preceding_shear"]
        new_history = carried[x - 2, y - 2, k:]
        check(
            np.all(data["maskW"][x, y, k:]) and np.all(local >= 0) and local[-1] == 0,
            "wet volumes and nonnegative credit at " + str(index),
        )
        check(np.all(history >= 0) and np.all(new_history >= 0), "finite nonnegative preceding and next shear")
        area = L(data["area_t"][x, y])
        faces = ((0, x - 1, y), (0, x, y), (1, x, y - 1), (1, x, y))
        local_face_loss = L(0)
        roundoff = L(0)
        for direction, fx, fy in faces:
            face = (direction, fx, fy)
            entries = owners.setdefault(face, [])
            loss = rho * resolved[direction][fx - 2, fy - 2]
            face_tolerance = rho * 500 * EPS * scales[direction][fx - 2, fy - 2]
            entries.append(dict(column=list(index), allocated_loss_J=float(loss / 2)))
            local_face_loss += loss / 2
            roundoff += face_tolerance / 2
        actual_credit = dt * rho * area * np.sum(d[k:] * local)
        check(abs(actual_credit - local_face_loss) <= roundoff, "column allocation equals assigned resolved face loss")
        allocations.append((actual_credit, local_face_loss, roundoff))

        E = data["tke"][x, y, k:, previous]
        N = data["Nsqr"][x, y, k:, previous]
        eddy = data["eke"][x, y, k:, previous] if carried_column is None else carried_column["EKE"]
        rate = data["eke_diss_iw"][x, y, k:]
        check(
            np.all(N > 10e-12 / 6.6) and np.all(E > 0) and np.all(eddy >= 0) and np.all(rate >= 0),
            "unchanged stable positive domain and finite eddy donor",
        )
        length = np.sqrt(2 * E / N)
        check(
            np.all(length > settings["mxl_min"])
            and np.max(length) < np.min(h[k:])
            and np.all(settings["c_k"] * length * np.sqrt(E) < settings["kappaM_max"]),
            "unchanged free-length uncapped domain",
        )
        widths = np.asarray(d[k:], dtype=float)
        widths[-1] /= 2
        artifact = OUT / f"column-{x}-{y}.npz"
        np.savez_compressed(
            artifact,
            high=(
                np.stack([data["temp"][x, y, k:, previous], data["salt"][x, y, k:, previous]])
                if carried_column is None
                else carried_column["high"]
            ),
            low=(np.zeros((2, len(E))) if carried_column is None else carried_column["low"]),
            elapsed_source=np.asarray(0.0) if carried_column is None else carried_column["elapsed_source"],
            elapsed_tracer=np.asarray(0.0) if carried_column is None else carried_column["elapsed_tracer"],
            energy=E,
            EKE=eddy,
            raw_eke_rate=rate,
            N=N,
            incoming_viscosity=viscosity[x, y, k:],
            h=np.asarray(h[k:], dtype=float),
            d=np.asarray(d[k:], dtype=float),
            width=widths,
            zt=data["zt"][k:],
            zw=data["zw"][k:],
            friction_rate=np.asarray(local, dtype=float),
            preceding_shear=history,
            outgoing_shear=np.asarray(new_history, dtype=float),
            area=np.asarray(area, dtype=float),
            resolved_face_loss_J=np.asarray(local_face_loss),
            resolved_face_roundoff_J=np.asarray(roundoff),
        )
        r["columns"].append(
            dict(
                index=list(index),
                handoff=ref(artifact),
                resolved_face_loss_J=float(local_face_loss),
                credit_J=float(actual_credit),
            )
        )

    shared = (0, i, j)
    check(
        len(owners) == 7
        and len(owners[shared]) == 2
        and all(len(assigned) == (2 if face == shared else 1) for face, assigned in owners.items()),
        "unique shared face with two owners and six boundary faces",
    )
    shared_mask = data["maskU"][i, j]
    check(
        np.count_nonzero(shared_mask[:-1] & shared_mask[1:]) == pair["common_interfaces"] == 9,
        "unchanged shared wet interfaces",
    )
    ledger = []
    union_loss = L(0)
    outside = L(0)
    whole_bound = L(0)
    for face, assigned in owners.items():
        direction, fx, fy = face
        loss = rho * resolved[direction][fx - 2, fy - 2]
        external_share = loss * (2 - len(assigned)) / 2
        union_loss += loss
        outside += external_share
        whole_bound += rho * 500 * EPS * scales[direction][fx - 2, fy - 2]
        ledger.append(
            dict(
                axis=("u", "v")[direction],
                index=[fx, fy],
                shared=(face == shared),
                loss_J=float(loss),
                outside_patch_J=float(external_share),
                owners=assigned,
            )
        )
    work_total = sum(x[0] for x in allocations)
    actual_inside = sum(x[1] for x in allocations)
    check(
        abs(work_total + outside - union_loss) <= whole_bound
        and abs(work_total - actual_inside) <= sum(x[2] for x in allocations),
        "shared work counted once and exterior shares explicitly booked",
    )
    velocity_file = OUT / "face-endpoints.npz"
    endpoints = {}
    for face in ledger:
        kind = face["axis"]
        x, y = face["index"]
        vel = data[kind][x, y, :, previous].copy()
        wet = data["mask" + kind.upper()][x, y]
        vel[wet] = getattr(out, kind)[x, y, wet, current]
        endpoints[f"{kind}-{x}-{y}"] = vel
    np.savez_compressed(velocity_file, **endpoints)
    r["face_endpoints"] = ref(velocity_file)
    r.update(
        status="verified",
        stage="complete",
        shared_face_work_verified=True,
        face_ledger=ledger,
        patch_work_credit_J=float(work_total),
        inside_resolved_loss_J=float(actual_inside),
        outside_patch_work_J=float(outside),
        union_resolved_loss_J=float(union_loss),
        ownership_bound_J=float(whole_bound),
        previous_water_index=previous,
        scope="One native staggered momentum stage. Two evolving tracer columns share one face; archived exterior tracer states supply prescribed boundary data.",
    )
except Exception:
    r.update(status="failed", error=traceback.format_exc())
finally:
    r.update(producer=ref(Path(__file__)), specification=ref(SP))
    save()
print(
    json.dumps(
        {
            k: r.get(k)
            for k in (
                "status",
                "archived_friction_maximum_error",
                "mapped_minus_resolved_J",
                "work_error_bound_J",
                "native_minus_resolved_J",
                "mapped_work_J",
                "shared_face_work_verified",
                "error",
            )
        }
    )
)
if r["status"] != "verified":
    raise SystemExit(1)
