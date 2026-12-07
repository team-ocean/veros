"""Guard the cached directional check of the published research stack."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import psutil

from benchmarks.ad_demos.baseline import guarded


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


root = Path(__file__).resolve().parent
directional = json.loads((root / "published-directional-v1-specification.json").read_text())
recovery_path = root / "published-reverse-cache-v2-specification.json"
assert sha256(recovery_path) == directional["cache_recovery_sha256"]
recovery = json.loads(recovery_path.read_text())
base = root / recovery["extends"]
assert sha256(base) == recovery["extends_sha256"]
assert sha256(root / recovery["initial_seed"]) == recovery["initial_seed_sha256"]
filelock = Path(recovery["filelock_module_path"]).resolve(strict=True)
digest = hashlib.sha256()
for path in sorted(filelock.rglob("*.py")):
    digest.update(str(path.relative_to(filelock)).encode() + b"\0")
    digest.update(path.read_bytes())
assert digest.hexdigest() == recovery["filelock_python_sources_sha256"]
profile = json.loads(base.read_text())
prior = root / profile["input_specification"]
assert sha256(prior) == profile["input_specification_sha256"]
compiled = root / profile["compile_only"]
assert sha256(compiled) == profile["compile_only_sha256"]
expected_ir = json.loads(compiled.read_text())["stablehlo_sha256"]
reference = root / profile["ordinary_reference"]
assert sha256(reference) == profile["ordinary_reference_sha256"]
spec = json.loads(prior.read_text())
budget = directional["budget"]
cache_budget = profile["budget"]
source, assets, cache = sys.argv[1:]
checkout, assets = Path(source).resolve(strict=True), Path(assets).resolve(strict=True)
cache = Path(cache).resolve()
output = root / "published-directional-v1" / "result.json"
destination = root / "published-directional-v1-guard.json"
assert not output.exists() and not destination.exists()

for name in ("localization", "legacy_difference", "cache_decision"):
    assert sha256(root / directional[name]) == directional[name + "_sha256"]
legacy = json.loads((root / directional["legacy_difference"]).read_text())
assert all(scale in legacy["scales"] for scale in directional["scales"])
assert (directional["rtol"], directional["atol"]) == (legacy["original_rtol"], legacy["original_atol"])
producer = root / "published_directional_v1.py"
assert sha256(producer) == directional["producer_sha256"]
decision = json.loads((root / directional["cache_decision"]).read_text())
assert sha256(root / decision["warm"]["result"]) == decision["warm"]["sha256"]
entry = Path(decision["retained_cache_entry"])
assert entry.stat().st_size == decision["seed"]["bytes"] and sha256(entry) == decision["seed"]["sha256"]
assert sha256(root / spec["reference"]) == spec["reference_sha256"]
assert all(sha256(assets / name) == expected for name, expected in spec["inputs"].items())
(extension,) = (checkout / "veros/core/special").glob("tdma_cuda_*.so")
assert sha256(extension) == spec["gpu_extension_sha256"]
os.chdir(checkout)
assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == spec["published_research_head"]
assert not subprocess.check_output(["git", "status", "--porcelain"], text=True)
assert psutil.virtual_memory().available / 2**20 >= budget["process_memory_mib"] + budget["reserve_mib"]
free = int(
    subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
)
assert free >= budget["minimum_free_gpu_mib"], free
pids = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
for pid in pids.split():
    try:
        cmdline = psutil.Process(int(pid)).cmdline()
    except psutil.NoSuchProcess:
        continue
    assert all("veros" not in arg and "optimization-continuation" not in arg for arg in cmdline), pid

os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
cache.mkdir(mode=0o700)
shutil.copyfile(entry, cache / entry.name)
os.environ.update(
    VEROS_ASSET_DIR=str(assets),
    VEROS_USE_SPECIAL_TDMA="1",
    JAX_PLATFORMS="cuda,cpu",
    JAX_ENABLE_COMPILATION_CACHE="true",
    JAX_COMPILATION_CACHE_DIR=str(cache),
    JAX_COMPILATION_CACHE_MAX_SIZE=str(cache_budget["cache_maximum_bytes"]),
    JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=str(cache_budget["cache_minimum_compile_seconds"]),
    JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES="none",
    JAX_RAISE_PERSISTENT_CACHE_ERRORS="true",
    XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1",
    XLA_PYTHON_CLIENT_PREALLOCATE="false",
    XLA_PYTHON_CLIENT_MEM_FRACTION=str(budget["jax_gpu_memory_fraction"]),
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MALLOC_ARENA_MAX="2",
    MALLOC_TRIM_THRESHOLD_="65536",
    PYTHONPATH=os.pathsep.join((str(checkout), str(filelock.parent))),
)
command = [sys.executable, str(producer), str(output)]
report = guarded(
    command,
    destination,
    timeout=budget["timeout_seconds"],
    memory_mib=budget["process_memory_mib"],
    reserve_mib=budget["reserve_mib"],
)
report.update(lane="directional", command=command, admission_free_gpu_mib=free, public_head=spec["published_research_head"],
              cache_directory=str(cache))
destination.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
