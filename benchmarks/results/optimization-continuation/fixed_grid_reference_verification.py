"""Reconstruct the independent one-day reference and fixed-coordinate score."""

import ast
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
output = root / "fixed-grid-reference-verification.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"]
    return Path(item["path"])


path = root / "fixed-grid-reference-gate-v2-gpu/result.json"
report = json.loads(path.read_text())
guard_path = root / "fixed-grid-reference-gate-v2-gpu-guard.json"
guard = json.loads(guard_path.read_text())
assert report["status"] in ("passed", "failed") or guard.get("status") in ("resource_stop", "error")
checked(report["producer"])
spec = json.loads(checked(report["specification"]).read_text())
parent = json.loads(checked(report["parent"]).read_text())
assert parent["status"] == "passed"
oracle_path = root / "fixed_grid_native_verification.py"
oracle_report = json.loads(checked(spec["native_verification"]).read_text())
assert ref(oracle_path) == oracle_report["producer"]
with zipfile.ZipFile(report["provenance"]["source_snapshot"]) as archive:
    for name, digest in report["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        assert ref(name)["sha256"] == digest
tree = ast.parse(Path(report["producer"]["path"]).read_text())
calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
         and ast.unparse(node.func) == "jax.jit(reference.initial)"]
assert len(calls) == 1 and ast.unparse(calls[0].args[0]) == "base"
oracle_tree = ast.parse(oracle_path.read_text())
functions = [node for node in oracle_tree.body if isinstance(node, ast.FunctionDef) and node.name in ("regions", "profiles")]
assert len(functions) == 2
namespace = dict(np=np, spec=spec, parent=parent)
exec(compile(ast.Module(body=functions, type_ignores=[]), str(oracle_path), "exec"), namespace)


def state(item):
    names = {"dzt", "dzw", "hfacT", "ht", "kbot", "maskT", "tau", "taum1", "time", "itt",
             "temp", "salt", "dtemp", "dsalt", "dHd", "xu", "yu", "dxt", "dyt", "area_t",
             "sss_clim", "sst_clim", "qnet", "qnec", "forc_salt_surface", "geometry_surface_ratio"}
    with np.load(checked(item)) as archive:
        return {name: archive[name] for name in archive.files if name in names}


base = state(parent["reference_state"])
initial = state(report["fine_initial"])
final = state(report["fine_one_day"])
coarse_area = namespace["regions"](base)
namespace["parent"] = dict(settings=report["fine_settings"])
fine_area = namespace["regions"](initial)
assert np.max(abs(initial["ht"][2:-2, 2:-2].reshape(90, 2, 40, 2)
                  - base["ht"][2:-2, 2:-2][:, None, :, None])) <= 1e-9
np.testing.assert_allclose(fine_area.reshape(2, 90, 2, 40, 2).sum(axis=(2, 4)), coarse_area,
                           rtol=1e-12, atol=0.01)
inventory_errors = []
for name in ("temp", "salt", "dtemp", "dsalt", "dHd"):
    a = coarse_area[..., None] * base["dzt"] * base["hfacT"][2:-2, 2:-2][None, ...]
    b = fine_area[..., None] * initial["dzt"] * initial["hfacT"][2:-2, 2:-2][None, ...]
    old = np.einsum("rijk,ijkh->rh", a.astype(np.longdouble), base[name][2:-2, 2:-2].astype(np.longdouble))
    new = np.einsum("rijk,ijkh->rh", b.astype(np.longdouble), initial[name][2:-2, 2:-2].astype(np.longdouble))
    error = float(np.max(abs(new - old) / np.maximum(abs(old), 1)))
    assert error <= 1e-12
    inventory_errors.append(dict(field=name, regional_history_relative_error=error))
fine_profiles = namespace["profiles"](final, fine_area)
np.testing.assert_allclose(fine_profiles, report["reference_profiles"], rtol=1e-12, atol=1e-10)
assert float(final["time"]) - float(initial["time"]) == 86400
assert int(final["itt"]) - int(initial["itt"]) == 2
assert np.all(final["dzt"] > 0) and np.all(final["dzw"] > 0)
assert np.all(np.isfinite(final["temp"])) and np.all(np.isfinite(final["salt"]))


def restoring_error(data, settings):
    phase = ((float(data["time"]) - settings["dt_tracer"]) % (360 * 86400)) / (30 * 86400)
    index, fraction = int(phase), phase % 1
    monthly = lambda name: (1 - fraction) * data[name][..., index] + fraction * data[name][..., (index + 1) % 12]
    previous = int(data["taum1"])
    temperature, salinity = data["temp"][..., -1, previous], data["salt"][..., -1, previous]
    mask = data["maskT"][..., -1]
    heat = (monthly("qnet") + monthly("qnec") * (monthly("sst_clim") - temperature)) * mask
    expected = 50 / (30 * 86400) * (monthly("sss_clim") - salinity) * mask
    expected = np.where((temperature * mask < -1.8) & (heat < 0), 0, expected)
    error = float(np.max(abs(data["forc_salt_surface"] - expected)) / np.max(abs(expected)))
    assert error <= 1e-12
    return error


fine_flux_error = restoring_error(final, report["fine_settings"])
assert float(initial["geometry_surface_ratio"]) == float(base["dzt"][-1] / initial["dzt"][-1])
score, coarse_flux_error = None, None
if "coarse-one-day" in report:
    coarse = state(report["coarse-one-day"])
    coarse_profiles = namespace["profiles"](coarse, coarse_area)
    score = float(np.mean(((coarse_profiles - fine_profiles) / np.array([0.05, 0.02])[:, None, None])**2))
    assert np.isclose(score, report["objective_derivatives"]["value"], rtol=1e-9, atol=1e-10)
    assert float(coarse["time"]) == float(final["time"])
    coarse_flux_error = restoring_error(coarse, parent["settings"])
gate_passes = report["status"] == "passed" and "status" not in guard and "stop_reason" not in guard
if gate_passes:
    assert score is not None and all(item["passed"] for item in report["checks"])
    values = report["objective_derivatives"]
    assert np.isclose(values["JVP"], values["VJP"], rtol=1e-5, atol=1e-9)
    consecutive = 0
    for sample in report["FD_samples"]:
        difference = (sample["plus"] - sample["minus"]) / (2 * sample["epsilon"])
        passed = bool(np.isclose(difference, values["JVP"], rtol=2e-3, atol=1e-8))
        assert passed == sample["passed"]
        consecutive = consecutive + 1 if passed else 0
    assert consecutive >= 2
    assert report["checkpoint_statistics"]["ram_storage_platform"] == "gpu"
result = dict(status="passed", producer=ref(__file__), parents=[ref(path), ref(guard_path), ref(oracle_path)],
              one_day_scientific_gate_passes=gate_passes, thirty_day_study_completed=False,
              independent_reference_from_frozen_base_verified=True, regional_inventory_errors=inventory_errors,
              reconstructed_objective=score, fine_restoring_flux_relative_error=fine_flux_error,
              coarse_restoring_flux_relative_error=coarse_flux_error,
              resource_budget=guard["resource_budget"], new_ocean_steps=0, seconds=time.perf_counter() - started,
              scope="Independent long-double regional profile and inventory quadrature, common-clock check, restored physical salinity-flux reconstruction and native-objective evidence audit. The reference is constructed once from the original carry, without candidate dependence. The one-day gate and thirty-day scientific program remain separately classified.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status="passed", one_day_scientific_gate_passes=gate_passes, score=score,
                      fine_flux_error=fine_flux_error, seconds=result["seconds"])))
