"""Verify archived source identity and guard the single native passage worker."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import psutil

from benchmarks.ad_demos.baseline import guarded, write_result
from passage_anisotropic_native_v1 import DESTINATION, ROOT, SPEC_PATH
from passage_prescribed_density_runtime_v1 import checked, ref


def main():
    if len(sys.argv) > 1:
        spec_path = Path(sys.argv[1]).resolve()
        destination = ROOT / "passage-anisotropic-native-v1-cpu"
    else:
        spec_path, destination = SPEC_PATH, DESTINATION
    spec = json.loads(spec_path.read_text())
    device = spec.get("device", "gpu")
    budget = spec["budget"]
    parent = json.loads(checked(spec["parent"]).read_text())["provenance"]
    assert destination.name.endswith(device) and not destination.exists()
    guard_path = destination.with_name(destination.name + "-guard.json")
    assert not guard_path.exists()
    assert psutil.virtual_memory().available / 2**20 >= budget["admission_available_mib"]
    assert shutil.disk_usage(ROOT).free >= budget["minimum_free_disk_bytes"]
    free = None
    if device == "gpu":
        free = int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
        assert free >= budget["minimum_free_GPU_mib"], free
        gpu_jobs = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).strip()
        assert not gpu_jobs, gpu_jobs
    for process in psutil.process_iter(["cmdline", "name"]):
        if process.pid == os.getpid() or not (process.info["name"] or "").startswith("python"):
            continue
        command = process.info["cmdline"] or []
        assert not any("benchmarks.ad_demos" in part or "optimization-continuation/" in part and part.endswith(".py")
            for part in command), process.pid

    inputs = ("initial_decision", "initial_oracle", "initial_specification", "stencil_decision", "worker", "guard", "runtime_helper")
    for name in inputs:
        checked(spec[name])
    source_root = ROOT.parents[2]
    snapshot = checked(spec["source_snapshot"])
    assert str(snapshot) == parent["source_snapshot"]
    hashes = parent["source_sha256"]
    assert hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() == snapshot.stem
    with tempfile.TemporaryDirectory(prefix="veros-anisotropic-native-") as directory:
        archive_root = Path(directory)
        with zipfile.ZipFile(snapshot) as archive:
            assert len(archive.namelist()) == len(hashes) and set(archive.namelist()) == set(hashes)
            for name, digest in hashes.items():
                target = archive_root / name
                assert target.resolve().is_relative_to(archive_root)
                content = archive.read(name)
                assert hashlib.sha256(content).hexdigest() == digest, name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        for name, digest in parent["native_extensions"].items():
            shutil.copyfile(checked(dict(path=str(source_root / name), sha256=digest)), archive_root / name)
        os.sched_setaffinity(0, set(parent["cpu_affinity"]))
        os.environ.update(PYTHONPATH=str(archive_root), VEROS_USE_SPECIAL_TDMA="1", OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2", MALLOC_TRIM_THRESHOLD_="65536", JAX_PLATFORMS="cuda,cpu" if device == "gpu" else "cpu",
            XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.65",
            JAX_ENABLE_COMPILATION_CACHE="false",
            XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1")
        os.chdir(archive_root)
        result = guarded([sys.executable, spec["worker"]["path"], str(archive_root), str(spec_path), str(destination)], guard_path,
            timeout=budget["timeout_seconds"], memory_mib=budget["process_memory_mib"],
            reserve_mib=budget["available_reserve_mib"])
        result.update(verified_source_count=len(hashes), gpu_free_mib=free, source_snapshot=ref(snapshot), guard=ref(__file__))
        write_result(guard_path, result)
        print(json.dumps(result, indent=2))
        worker_report = destination / "result.json"
        if worker_report.exists():
            final = json.loads(worker_report.read_text())
            print(json.dumps({key: value for key, value in final.items() if key != "samples"}, indent=2))
        if result.get("status") in ("error", "resource_stop"):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
