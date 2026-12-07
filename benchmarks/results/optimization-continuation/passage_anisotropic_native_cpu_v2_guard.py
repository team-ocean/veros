"""Stage the verified numerical sources and run the paired CPU comparison."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import psutil

from benchmarks.ad_demos.baseline import guarded, write_result
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent


def main():
    path = ROOT / "passage-anisotropic-native-cpu-v2-specification.json"
    spec = json.loads(path.read_text())
    budget = spec["budget"]
    report_directory = ROOT / "passage-anisotropic-native-cpu-v2"
    guard_path = report_directory.with_name(report_directory.name + "-guard.json")
    assert not report_directory.exists() and not guard_path.exists()
    assert psutil.virtual_memory().available >= budget["admission_available_mib"] * 2**20
    assert shutil.disk_usage(ROOT).free >= budget["minimum_free_disk_bytes"]
    for process in psutil.process_iter(["cmdline", "name"]):
        if process.pid != os.getpid() and (process.info["name"] or "").startswith("python"):
            assert not any("benchmarks.ad_demos" in part or "optimization-continuation/" in part and part.endswith(".py")
                for part in process.info["cmdline"] or []), process.pid
    for name in ("cpu_preflight", "initial_oracle", "worker", "guard", "native_v1_worker", "native_v1_verifier", "runtime_helper"):
        checked(spec[name])
    parent = json.loads(checked(spec["parent"]).read_text())["provenance"]
    snapshot = checked(spec["source_snapshot"])
    hashes = parent["source_sha256"]
    assert str(snapshot) == parent["source_snapshot"]
    assert hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() == snapshot.stem
    with tempfile.TemporaryDirectory(prefix="veros-anisotropic-paired-cpu-") as directory:
        archive_root = Path(directory)
        with zipfile.ZipFile(snapshot) as archive:
            assert len(archive.namelist()) == len(hashes) and set(archive.namelist()) == set(hashes)
            for name, digest in hashes.items():
                target = archive_root / name
                assert target.resolve().is_relative_to(archive_root), name
                content = archive.read(name)
                assert hashlib.sha256(content).hexdigest() == digest, name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        repo = ROOT.parents[2]
        for name, sha256 in parent["native_extensions"].items():
            shutil.copyfile(checked(dict(path=str(repo / name), sha256=sha256)), archive_root / name)
        os.sched_setaffinity(0, set(parent["cpu_affinity"]))
        os.environ.update(PYTHONPATH=str(archive_root), VEROS_USE_SPECIAL_TDMA="1", OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2", MALLOC_TRIM_THRESHOLD_="65536", JAX_PLATFORMS="cpu",
            JAX_ENABLE_COMPILATION_CACHE="false")
        os.chdir(archive_root)
        result = guarded([sys.executable, spec["worker"]["path"], str(archive_root), str(path), str(report_directory)],
            guard_path, timeout=budget["timeout_seconds"], memory_mib=budget["process_memory_mib"],
            reserve_mib=budget["available_reserve_mib"])
        result.update(verified_source_count=len(hashes), source_snapshot=ref(snapshot), guard=ref(__file__))
        write_result(guard_path, result)
        print(json.dumps(result, indent=2))
        if result.get("status") in ("error", "resource_stop"):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
