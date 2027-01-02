"""Opt-in global GPU regression with an independent native derivative oracle."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "selection", (("--worker", "--demo", "geometry_equilibrium"), ("--demo", "matrix", "--response", "seasonal"))
)
@pytest.mark.parametrize(
    "execution_option", (("--reverse-backend-optimization-level", "0"), ("--checkpoint-storage", "device"))
)
def test_checkpoint_options_reject_unrelated_response_paths(tmp_path, selection, execution_option):
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.ad_demos",
            *selection,
            *execution_option,
            "--output",
            str(tmp_path / "results"),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert completed.returncode == 2
    assert "require finite-response matrix cases" in completed.stderr


@pytest.mark.skipif(
    os.environ.get("VEROS_RUN_GLOBAL_NATIVE_REVERSE") != "1",
    reason="requires an explicit global GPU run with at least 5000 MiB available host memory",
)
def test_full_native_reverse_matches_independent_mixing_columns(tmp_path):
    environment = dict(
        os.environ,
        JAX_PLATFORMS="cuda,cpu",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        MALLOC_ARENA_MAX="2",
        MALLOC_TRIM_THRESHOLD_="65536",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    environment["XLA_FLAGS"] = "--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1"
    output = tmp_path / "native-reverse.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.ad_demos.native_reverse_regression",
            "--output",
            str(output),
            "--reverse-backend-optimization-level",
            "0",
            "--checkpoint-storage",
            "device",
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        capture_output=True,
        text=True,
        timeout=360,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads(output.read_text())
    assert report["status"] == "passed"
    assert report["reverse_compiler_options"] == {"xla_backend_optimization_level": 0}
    assert report["checkpoint_statistics"]["ram_storage_platform"] == "gpu"
    assert report["differentiated_floating_carry_fields"] == 124
    assert len(report["samples"]) == 2 and all(sample["passed"] for sample in report["samples"])
