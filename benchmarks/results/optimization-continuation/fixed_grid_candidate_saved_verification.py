"""Verify the completed fixed-candidate diagnostic, including failed FD gates."""

import ast
import hashlib
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "fixed-grid-candidate-saved-verification-specification.json"
OUTPUT = ROOT / "fixed-grid-candidate-saved-verification.json"
RESULT = dict(status="running", checks=[])


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def read(item):
    with np.load(checked(item)) as archive:
        return {name: archive[name] for name in archive.files}


def check(name, condition, detail=None):
    RESULT["checks"].append(dict(name=name, passed=bool(condition), detail=detail))
    assert condition, name


def run():
    start = time.perf_counter()
    spec = json.loads(SPEC.read_text())
    study = json.loads(checked(spec["study"]).read_text())
    guard = json.loads(checked(spec["study_guard"]).read_text())
    frozen = json.loads(checked(study["specification"]).read_text())
    checked(study["producer"])
    check("clean terminal fixed diagnostic failure", study["status"] == "failed" and "status" not in guard and "stop_reason" not in guard
          and [row["name"] for row in study["checks"] if not row["passed"]] == ["candidate original full-profile and objective differences"])
    check("complete fixed operation counts", study["ordinary_response_steps"] == 180 and study["ordinary_responses"] == 6
          and study["timestep_JVP_products"] == study["canonical_tangent_primal_steps"] == 30 and study["checkpoint_sweeps"] == 1
          and study["optimizer_calls"] == study["fine_model_steps"] == 0)
    original = json.loads(checked(frozen["original"]).read_text())
    original_spec = json.loads(checked(original["specification"]).read_text())
    reference = json.loads(checked(original_spec["reference"]).read_text())
    one_day = json.loads(checked(reference["parent"]).read_text())
    native = json.loads(checked(one_day["parent"]).read_text())
    initial = read(native["reference_state"])
    target = np.array(next(row for row in reference["samples"] if row["day"] == 30)["profiles"])
    endpoints = json.loads(checked(frozen["endpoints"]).read_text())
    ordinary = next(row for row in endpoints["trajectories"] if row["coordinate"] == -.25)
    sources = original["provenance"]["source_sha256"]
    with zipfile.ZipFile(study["provenance"]["source_snapshot"]) as archive:
        for name, digest in study["provenance"]["source_sha256"].items():
            check("source " + name, hashlib.sha256(archive.read(name)).hexdigest() == digest and ref(name)["sha256"] == digest)
    check("139 original source hashes and extensions", len(sources) == 139 and all(study["provenance"]["source_sha256"][name] == digest for name, digest in sources.items())
          and {name: digest for name, digest in study["provenance"]["source_sha256"].items() if name not in sources} == frozen["manifest_extensions"])
    check("original larger failed scales unchanged", study["preserved_original_FD_failures"] == original["derivative_audits"][0]["FD"])
    settings = original["settings"]
    canonical = read(study["candidate_native"]["canonical_endpoint"])
    checkpoint = read(study["candidate_native"]["checkpoint_endpoint"])
    previous = read(ordinary["state"])
    check("all121 native primal fields bitwise", len(canonical) == len(checkpoint) == len(previous) == 121
          and set(canonical) == set(checkpoint) == set(previous)
          and all(np.array_equal(canonical[name], checkpoint[name]) and np.array_equal(canonical[name], previous[name]) for name in canonical))
    gradient = read(study["candidate_native"]["native_carry_gradient"])
    floating = {name for name, value in canonical.items() if np.issubdtype(value.dtype, np.floating)}
    check("all floating native carry gradients finite", set(gradient) == floating
          and all(gradient[name].shape == canonical[name].shape and np.isfinite(gradient[name]).all() for name in gradient))
    native_result = study["candidate_native"]
    check("original native product and primal tolerances", np.isclose(native_result["scalar_JVP"], native_result["scalar_VJP"], rtol=1e-5, atol=1e-9)
          and np.allclose([native_result["value"], native_result["checkpoint_value"]], ordinary["value"], rtol=1e-10, atol=1e-9))
    statistics = native_result["checkpoint_statistics"]
    check("B16 action counts and reverse workaround", statistics["forward_steps"] == 30 and statistics["recomputed_steps"] == 46 and statistics["reverse_steps"] == 30
          and statistics["peak_ram_checkpoints"] <= 16 and statistics["ram_storage_platform"] == "gpu"
          and statistics["reverse_compiler_options"] == {"xla_backend_optimization_level": 0})
    tree = ast.parse(checked(spec["observer_oracle"]).read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ("regions", "profiles")]
    namespace = dict(np=np, parent=dict(settings=settings), spec=original_spec)
    exec(compile(ast.Module(body=functions, type_ignores=[]), spec["observer_oracle"]["path"], "exec"), namespace)
    areas = namespace["regions"](initial)
    scale = np.array([.05, .02])[:, None, None]
    profiles = namespace["profiles"](canonical, areas)
    score = float(np.mean(((profiles - target) / scale)**2))
    check("independent candidate physical observation", np.allclose(profiles, ordinary["profiles"], rtol=1e-12, atol=1e-10)
          and np.isclose(score, ordinary["value"], rtol=1e-10, atol=1e-9))
    geometry = read(study["candidate_geometry"])
    first = None
    for row in study["daily"]:
        data = read(row["arrays"])
        check(f"day{row['day']} incoming clocks and tangent finiteness", float(data["pre_step_time"]) == (row["day"] - 1) * 86400
              and int(data["pre_step_tau"]) == [1, 2, 0][(row["day"] - 1) % 3]
              and all(np.isfinite(data[name]).all() for name in ("temp", "salt", "temp_tangent", "salt_tangent", "Nsqr", "Nsqr_tangent", "K33", "K33_tangent")))
        check(f"day{row['day']} actual complete convection source", np.array_equal(data["actual_kappaH"], np.where(data["Nsqr"] < 0, 1., settings["kappaH_0"])))
        time_value = float(data["pre_step_time"])
        month = int(time_value // (30 * 86400))
        f = (time_value - month * 30 * 86400) / (30 * 86400)
        monthly = {name: (1 - f) * initial[name][..., month] + f * initial[name][..., (month + 1) % 12] for name in ("qnet", "qnec", "sst_clim", "sss_clim")}
        mask = geometry["maskT"][..., -1]
        heat = (monthly["qnet"] + monthly["qnec"] * (monthly["sst_clim"] - data["temp"][..., -1])) * mask / 3991.86795711963 / settings["rho_0"]
        ice = (data["temp"][..., -1] * mask < -1.8) & (heat < 0)
        heat = np.where(ice, 0, heat)
        salt = 1 / (30 * 86400.) * (monthly["sss_clim"] - data["salt"][..., -1]) * mask * geometry["dzt"][-1]
        salt = np.where(ice, 0, salt) * initial["dzt"][-1] / geometry["dzt"][-1]
        check(f"day{row['day']} actual complete ice and surface forcing", np.array_equal(ice, data["input_ice"])
              and np.allclose(heat, data["actual_forc_temp_surface"], rtol=1e-10, atol=1e-12)
              and np.allclose(salt, data["actual_forc_salt_surface"], rtol=1e-10, atol=1e-12))
        if first is None:
            first = data
    volume = geometry["area_t"][2:-2, 2:-2, None] * geometry["dzt"] * geometry["hfacT"][2:-2, 2:-2]
    native_volume = initial["area_t"][2:-2, 2:-2, None] * initial["dzt"] * initial["hfacT"][2:-2, 2:-2]
    for tracer in ("temp", "salt"):
        before = np.sum(native_volume.astype(np.longdouble) * initial[tracer][2:-2, 2:-2, :, int(initial["tau"])])
        after = np.sum(volume.astype(np.longdouble) * first[tracer][2:-2, 2:-2])
        check("candidate initial " + tracer + " inventory", np.isclose(after, before, rtol=1e-12, atol=1))
    tangent = np.array(native_result["profile_JVP"])
    samples = []
    consecutive = 0
    for sample in study["FD"]:
        independent = {}
        for label, row in sample["responses"].items():
            data = read(row["endpoint"])
            check(f"epsilon{sample['epsilon']} {label} physical domain", np.all(data["dzt"] > 0) and np.all(data["dzw"] > 0)
                  and abs(data["dzt"].sum() - initial["dzt"].sum()) <= 1e-10
                  and all(np.max(abs(data[name] - initial[name])) <= 1e-9 for name in ("ht", "hu", "hv"))
                  and all(np.array_equal(data[name], initial[name]) for name in ("maskT", "maskU", "maskV", "maskW")))
            check(f"epsilon{sample['epsilon']} {label} positive finite physical response", all(np.isfinite(value).all() for value in data.values())
                  and np.all(data["salt"][..., int(data["tau"])][data["maskT"].astype(bool)] > 0)
                  and all(np.isfinite(day["CFL"]).all() and max(day["CFL"]) <= .5 for day in row["monitor"]))
            p = namespace["profiles"](data, areas)
            v = float(np.mean(((p - target) / scale)**2))
            check(f"epsilon{sample['epsilon']} {label} independent physical observation", np.allclose(p, row["profiles"], rtol=1e-12, atol=1e-10)
                  and np.isclose(v, row["value"], rtol=1e-10, atol=1e-9))
            check(f"epsilon{sample['epsilon']} {label} boundary classification", row["feasible_optimization_candidate"] == (-.25 <= row["coordinate"] <= .25)
                  and abs(row["coordinate"] + .25) <= .0100000001)
            independent[label] = dict(profiles=p, value=v)
        plus, minus = (sample["responses"][label] for label in ("plus", "minus"))
        eps = sample["epsilon"]
        fd = (plus["value"] - minus["value"]) / (2 * eps)
        errors = np.linalg.norm(((np.array(plus["profiles"]) - np.array(minus["profiles"])) / (2 * eps) - tangent) / scale, axis=2)
        norms = np.linalg.norm(tangent / scale, axis=2)
        groups = errors <= 1e-8 + 2e-3 * norms
        scalar_pass = bool(np.isclose(fd, native_result["scalar_JVP"], rtol=2e-3, atol=1e-8))
        check(f"epsilon{eps} exact original FD classification", fd == sample["scalar_FD"] and scalar_pass == sample["scalar_pass"]
              and np.array_equal(groups, sample["groups_pass"]) and np.allclose(errors, sample["group_errors"], rtol=1e-12, atol=1e-14))
        independent_fd = (independent["plus"]["value"] - independent["minus"]["value"]) / (2 * eps)
        independent_error = np.linalg.norm(((independent["plus"]["profiles"] - independent["minus"]["profiles"]) / (2 * eps) - tangent) / scale, axis=2)
        independent_groups = independent_error <= 1e-8 + 2e-3 * norms
        check(f"epsilon{eps} independently reconstructed failed gate", np.array_equal(independent_groups, groups)
              and bool(np.isclose(independent_fd, native_result["scalar_JVP"], rtol=2e-3, atol=1e-8)) == scalar_pass)
        all_pass = bool(groups.all() and scalar_pass)
        consecutive = consecutive + 1 if all_pass else 0
        samples.append(dict(epsilon=eps, scalar_FD=fd, independent_scalar_FD=independent_fd, scalar_pass=scalar_pass,
                            group_errors=errors.tolist(), groups_pass=groups.tolist()))
    check("failed original final two-scale gate retained", consecutive < 2 and not study["candidate_original_derivative_gate_passes"])
    labels = [row["label"] for row in study["memory"]]
    check("all seven FD and final GPU checks present", sum(label.startswith("FD epsilon") for label in labels) == 6 and "all finite responses complete" in labels
          and max(row["statistics"]["peak_bytes_in_use"] for row in study["memory"]) <= frozen["budget"]["maximum_active_GPU_bytes"])
    check("no automatic fit or study promotion", not study["fitting_performed"] and not study["original_study_admission_changed"])
    RESULT.update(status="passed", producer=ref(__file__), specification=ref(SPEC), primary_status="failed_at_original_FD_gate",
                  native_and_replay_verified=True, candidate_derivative_admission_passes=False, candidate_finite_scientific_target_retained=True,
                  independent_candidate_score=score, samples=samples, seconds=time.perf_counter() - start,
                  new_ocean_steps=0, new_AD_calls=0, optimizer_calls=0,
                  scope=spec["scope"])


if __name__ == "__main__":
    assert not OUTPUT.exists(), "Preserve earlier evidence"
    try:
        run()
    except Exception as error:
        RESULT.update(status="failed", error=repr(error), traceback=traceback.format_exc())
    OUTPUT.write_text(json.dumps(RESULT, indent=2) + "\n")
    print(json.dumps(dict(status=RESULT["status"], checks=len(RESULT["checks"]))))
