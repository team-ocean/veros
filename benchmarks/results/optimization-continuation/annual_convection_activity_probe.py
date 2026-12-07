"""Replay annual vertical-mixing tiny-scale activity without changing the model."""

import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
    XLA_PYTHON_CLIENT_MEM_FRACTION="0.80",
    XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response

root = Path(__file__).resolve().parent
spec_path = root / "annual-convection-activity-specification.json"
spec = json.loads(spec_path.read_text())
directory = root / "annual-convection-activity-gpu"
directory.mkdir(exist_ok=False)
output = directory / "result.json"
started = time.perf_counter()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


parent = json.loads(checked(spec["parent"]).read_text())
scales = json.loads(checked(spec["scales"]).read_text())
compatibility = json.loads(checked(spec["source_compatibility"]).read_text())
assert compatibility["status"] == "passed" and compatibility["numerical_sources_unchanged"]
for lineage in (parent, scales):
    for name, digest in lineage["provenance"]["source_sha256"].items():
        actual = ref(name)["sha256"]
        if actual != digest:
            assert name == "benchmarks/ad_demos/triage.py"
            assert actual == compatibility["current_allowed_sources"][name]
            assert any(row["archived_sha256"] == digest and row["restored_AST_identical"]
                       for row in compatibility["comparisons"])
config = dict(parent["config"], artifact_directory=str(directory))
report = dict(status="running", stage="restore", producer=ref(__file__), specification=ref(spec_path),
    parent=spec["parent"], scales=spec["scales"], config=config,
    provenance=collect(config, source_directory=directory / "sources"), checks=[], trajectories=[],
    ordinary_calls=0, new_forward_steps=0, AD_calls=0, physical_change_adopted=False,
    annual_numerical_admission_passes=False, noisy_fit_performed=False)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def check(name, condition, detail):
    report["checks"].append(dict(name=name, passed=bool(condition), detail=detail))
    save()
    assert condition, name


def host(value):
    return np.array(np.asarray(jax.device_put(value, device=jax.devices("gpu")[0], may_alias=False)), copy=True)


def arrays(name, **values):
    path = directory / (name + ".npz")
    assert not path.exists()
    np.savez_compressed(path, **values)
    return ref(path)


save()
try:
    ocean = ResearchOcean(dict(config, spinup_steps=0), CASES["calibration_trajectory"])
    with np.load(checked(parent["prepared_state"])) as archive:
        for name in ("maskT", "area_t", "dzt", "dzw", "zt"):
            assert np.array_equal(host(getattr(ocean.initial.variables, name)), archive[name])
        ocean.initial = ocean.prepared.replace_variables(ocean.initial, **{name: jnp.asarray(archive[name]) for name in archive.files})
    check("frozen annual initial clock", int(ocean.initial.variables.itt) == 360
          and float(ocean.initial.variables.time) == parent["prepared_time_seconds"],
          dict(itt=int(ocean.initial.variables.itt), time=float(ocean.initial.variables.time)))
    provider = Response(ocean, jnp.array([8, 9, 4]), config).finite_provider()
    check("original annual boundaries", provider.specifications() == [(0, 0, (120, 240, 360))], provider.specifications())
    original_sample = next(row for row in scales["derivative_samples"] if row["control"] == 1 and row["epsilon"] == 1e-6)
    with np.load(checked(parent["linearization"])) as archive:
        original_baseline = archive["values"]
    with np.load(checked(original_sample["arrays"])) as archive:
        original_perturbed = {label: archive[label].copy() for label in ("plus", "minus")}
    baseline_masks = None
    baseline_nsqr_path = directory / "baseline-input-Nsqr.npz"
    assert not baseline_nsqr_path.exists()
    for label, amplitude in (("baseline", 0.), ("plus", 1e-6), ("minus", -1e-6)):
        report["stage"] = label
        report["ordinary_calls"] += 1
        assert report["ordinary_calls"] <= spec["budget"]["ordinary_calls"]
        point = jnp.asarray([0., amplitude, 0.])
        carry, parameters = provider.controls(point, 0, 0)
        background = float(parameters["kappaH_0"])
        wet = host(carry.variables.maskW).astype(bool)
        shape = wet.shape
        packed, minima, counts, first = [], [], [], None
        observed = []
        coefficients_equal = []
        actual_coefficient_hashes = []
        if label == "baseline":
            writer = zipfile.ZipFile(baseline_nsqr_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1)
        for index in range(360):
            assert int(carry.variables.itt) == 360 + index
            nsqr = host(carry.variables.Nsqr[..., carry.variables.tau])
            predicate = nsqr < 0
            packed.append(np.packbits(predicate.reshape(-1)))
            minima.append(float(np.min(abs(nsqr[2:-2, 2:-2, :-1][wet[2:-2, 2:-2, :-1]]))))
            if label == "baseline":
                with writer.open(f"step-{index:03d}.npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, nsqr, allow_pickle=False)
                changed = np.zeros(shape, dtype=bool)
            else:
                original_mask = np.unpackbits(baseline_masks[index], count=int(np.prod(shape))).reshape(shape).astype(bool)
                changed = (predicate != original_mask) & wet
            count = int(changed[2:-2, 2:-2, :-1].sum())
            counts.append(count)
            carry, _ = ocean.prepared.step(carry, parameters=parameters)
            ocean.prepared.check_status(carry)
            report["new_forward_steps"] += 1
            assert report["new_forward_steps"] <= spec["budget"]["maximum_ordinary_steps"]
            actual = host(carry.variables.kappaH)
            coefficients_equal.append(bool(np.array_equal(actual, np.where(predicate, 1., background))))
            actual_coefficient_hashes.append(hashlib.sha256(actual.tobytes()).hexdigest())
            if count and first is None:
                i, j, k = (int(value) for value in np.argwhere(changed[2:-2, 2:-2, :-1])[0])
                i, j = i + 2, j + 2
                with np.load(baseline_nsqr_path) as archive:
                    original_nsqr = archive[f"step-{index:03d}"]
                first = dict(relative_step_number=index + 1, input_iteration=360 + index,
                    halo_inclusive_index=[i, j, k], baseline_Nsqr=float(original_nsqr[i, j, k]),
                    changed_Nsqr=float(nsqr[i, j, k]), baseline_kappaH=float(1. if original_nsqr[i, j, k] < 0 else 1e-5),
                    changed_kappaH=float(actual[i, j, k]),
                    arrays=arrays(label + "-first-change", baseline_Nsqr=original_nsqr, changed_Nsqr=nsqr, actual_kappaH=actual, wet_maskW=wet))
            if index + 1 in (120, 240, 360):
                observed.append(host(provider.observe(carry)))
                save()
        if label == "baseline":
            writer.close()
            baseline_masks = np.stack(packed)
            report["baseline_streamed_Nsqr"] = ref(baseline_nsqr_path)
        values = np.stack(observed)
        expected = original_baseline if label == "baseline" else original_perturbed[label]
        row = dict(label=label, vertical_log_control=amplitude, background_kappaH=background,
            arrays=arrays(label, packed_full_predicates=np.stack(packed), predicate_shape=np.asarray(shape),
                wet_maskW=wet, minimum_absolute_wet_internal_Nsqr=np.asarray(minima), values=values,
                actual_coefficient_sha256=np.asarray(actual_coefficient_hashes)),
            per_step_changed_internal_interfaces=counts, changed_interface_steps=sum(counts), first_change=first,
            all_coefficients_bitwise=all(coefficients_equal), values_bitwise=bool(np.array_equal(values, expected)))
        report["trajectories"].append(row)
        save()
        check(label + " exact coefficient replay at every step", all(coefficients_equal), coefficients_equal)
        check(label + " bitwise original annual response", np.array_equal(values, expected), float(np.max(abs(values - expected))))
    report.update(status="measured", stage="complete", convective_activity_identical=
        not any(row["changed_interface_steps"] for row in report["trajectories"]),
        decision="Identical masks exclude convective activity changes only for this original vertical +/-1e-6 annual pair. Changed masks identify a candidate requiring separate causal analysis. Neither result resolves other scales, the isopycnal response, Taylor admission or noisy inference.")
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
finally:
    report["device_memory"] = jax.devices("gpu")[0].memory_stats()
    save()
print(json.dumps(dict(status=report["status"], stage=report["stage"], seconds=report["seconds"])), flush=True)
