"""Locate native transpose errors by partitioning the fixed terminal seed."""

from pathlib import Path
import ctypes
import gc
import hashlib
import json
import os
import time
import traceback
import zipfile

root = Path(__file__).resolve().parent


def ref(path):
    path = Path(path)
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def verify(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]


def read(name):
    path = root / name
    return json.loads(path.read_text()), ref(path)


parent, parent_ref = read("geometry-inverse-transpose-localization-gpu/result.json")
native, native_ref = read("geometry-native-step-jvp-primal-gpu/result.json")
original, original_ref = read("geometry-native-step-checkpoint-reverse-reserve-gpu/result.json")
metadata, metadata_ref = read("geometry-history-probe-verification.json")
fd, fd_ref = read("geometry-numpy-history-metadata-isolated-v2-probe/result.json")
assert all(report["status"] in ("passed", "measured") for report in (parent, native, original, metadata, fd))
metadata_name = "benchmarks/ad_demos/provenance.py"
for name, digest in parent["provenance"]["source_sha256"].items():
    if name == metadata_name:
        assert metadata["metadata_compatibility"]["before_sha256"] == digest
        assert metadata["metadata_compatibility"]["after_sha256"] == ref(name)["sha256"]
        assert metadata["metadata_compatibility"]["matches_controlled_function_ast"]
    elif name != "benchmarks/ad_demos/triage.py":
        assert ref(name)["sha256"] == digest, name
verify(metadata["producer"])
os.environ["XLA_FLAGS"] = parent["config"]["xla_flags"]
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.90", JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure
configure("gpu")
import importlib.metadata
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.checkpointing import CheckpointedIntegrator

for name, version in parent["provenance"]["versions"].items():
    assert importlib.metadata.version(name) == version, name
for name, digest in parent["provenance"]["native_extensions"].items():
    assert ref(name)["sha256"] == digest
for asset in parent["provenance"]["assets"].values():
    if asset.get("present"):
        verify(asset)

directory = root / "geometry-native-seed-partition-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
config = dict(parent["config"], artifact_directory=str(directory))
report = dict(status="running", config=config, producer=ref(__file__),
              parents=[parent_ref, native_ref, original_ref, metadata_ref, fd_ref],
              provenance=collect(config, source_directory=directory / "sources"), trials=[],
              completed_case=False, scope="Partition the saved one-step terminal seed with one unchanged native full-state reverse executable. Compare each partition with saved native JVP and independent ordinary NumPy history differences. No kernel, equation, differentiation input, compiler flag, or tolerance changes.")


def save():
    report["seconds"] = time.perf_counter() - started
    output.write_text(json.dumps(report, indent=2) + "\n")


def save_gradient(path, carry):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, value in carry.variables.items():
            if value.dtype != jax.dtypes.float0 and np.issubdtype(value.dtype, np.floating):
                with archive.open(name + ".npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)


save()
try:
    assert jax.default_backend() == "gpu"
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    initial, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    frame = next(row["arrays"] for row in parent["tangents"] if row["boundary"] == 0)
    seed_file = next(row["arrays"] for row in parent["windows"] if row["start"] == 0)
    for item in (frame, seed_file, native["tangent"], original["modes"][0]["gradient"]):
        verify(item)
    zero = jax.tree.map(lambda leaf: jnp.zeros_like(leaf) if np.issubdtype(leaf.dtype, np.floating)
                        else np.zeros(leaf.shape, dtype=jax.dtypes.float0), initial)
    with np.load(frame["path"]) as arrays:
        assert all(np.array_equal(value, arrays["value_" + name]) for name, value in initial.variables.items()
                   if np.issubdtype(value.dtype, np.floating))
    with np.load(seed_file["path"]) as arrays:
        seed_fields = {name.removeprefix("terminal_"): arrays[name] for name in arrays.files if name.startswith("terminal_")}
    groups = dict(tracers=["temp", "salt"], density=["rho", "prho"], stability=["Nsqr"],
                  enthalpy=["Hd", "dHd"], density_integrals=["int_drhodT", "int_drhodS"],
                  tke=[name for name in seed_fields if "tke" in name],
                  eke=[name for name in seed_fields if "eke" in name and "tke" not in name])
    used = [name for names in groups.values() for name in names]
    assert len(used) == len(set(used))
    groups["remaining"] = [name for name in seed_fields if name not in used]
    report["partitions"] = groups
    report["input_frame"], report["terminal_seed"], report["native_tangent"] = frame, seed_file, native["tangent"]
    driver = CheckpointedIntegrator(ocean.prepared, terminal_objective=lambda carry: jnp.asarray(0.0))
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    for group, fields in [("full", list(seed_fields))] + list(groups.items()):
        report["phase"] = group
        save()
        seed = ocean.prepared.replace_variables(zero, **{name: jnp.asarray(value if name in fields else np.zeros_like(value))
                                                         for name, value in seed_fields.items()})
        gradient, parameter_gradient, status = driver._reverse(initial, parameters, {}, seed)
        jax.block_until_ready(gradient)
        assert int(status[0]) == 0
        path = directory / (group + "-gradient.npz")
        save_gradient(path, gradient)
        with np.load(frame["path"]) as arrays:
            adjoint = float(np.sum([np.sum(np.asarray(value, dtype=np.longdouble) * arrays["tangent_" + name].astype(np.longdouble), dtype=np.longdouble)
                                   for name, value in gradient.variables.items() if value.dtype != jax.dtypes.float0], dtype=np.longdouble))
        with np.load(native["tangent"]["path"]) as arrays:
            forward = float(np.sum([np.sum(arrays[name].astype(np.longdouble) * seed_fields[name].astype(np.longdouble), dtype=np.longdouble)
                                   for name in fields], dtype=np.longdouble))
        samples = []
        for sample in fd["samples"]:
            for key in ("plus", "minus"):
                verify(sample[key])
            with np.load(sample["plus"]["path"]) as plus, np.load(sample["minus"]["path"]) as minus:
                difference = float(np.sum([np.sum((plus[name].astype(np.longdouble) - minus[name].astype(np.longdouble))
                                                  * seed_fields[name].astype(np.longdouble), dtype=np.longdouble)
                                           for name in fields], dtype=np.longdouble) / (2 * sample["epsilon"]))
            value = float(np.asarray(getattr(gradient.variables, sample["field"]))[tuple(sample["index"])])
            samples.append(dict(field=sample["field"], index=sample["index"], epsilon=sample["epsilon"],
                                adjoint=value, finite_difference=difference,
                                matches=bool(np.isclose(value, difference, rtol=1e-5, atol=1e-9))))
        row = dict(group=group, gradient=ref(path), jvp_contraction=forward, adjoint_contraction=adjoint,
                   transpose_matches=bool(np.isclose(forward, adjoint, rtol=1e-5, atol=1e-9)), histories=samples)
        if group == "full":
            with np.load(original["modes"][0]["gradient"]["path"]) as old:
                row["original_gradient_bitwise"] = all(np.asarray(value).tobytes() == old[name].tobytes()
                                                       for name, value in gradient.variables.items() if value.dtype != jax.dtypes.float0)
            assert row["original_gradient_bitwise"]
        report["trials"].append(row)
        del gradient, parameter_gradient, seed
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
        save()
    report.update(status="measured", phase="complete", reverse_signatures=driver._reverse._cache_size())
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
