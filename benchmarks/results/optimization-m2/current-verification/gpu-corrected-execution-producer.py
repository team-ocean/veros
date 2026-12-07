def main():
    from pathlib import Path
    import json, os, sys, shutil, datetime
    from benchmarks.ad_demos.baseline import guarded
    from benchmarks.ad_demos.__main__ import write_result

    base = Path.cwd()
    scratch = base / ".cache/optimization-debug/resume"
    os.environ.update(
        PYTHONPATH=str(base),
        VEROS_ASSET_DIR=str(scratch / "assets"),
        VEROS_USE_SPECIAL_TDMA="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    os.sched_setaffinity(0, {4, 5, 10, 11})
    root = Path("benchmarks/results/optimization-m2/current-verification")
    index = root / "gpu-corrected-execution-index.json"
    results = []
    work = [(name, "m1") for name in ["calibration_trajectory", "estimation_trajectory", "observation_trajectory", "perturbation_trajectory"]]
    import time
    requirements = [Path("benchmarks/results/optimization-m1/completion-verification/production-public-step-jacobian.json"), Path("benchmarks/results/optimization-m2/verification-tests/public-step-native-finite-tests.json")]
    for path in requirements:
        while True:
            data = json.loads(path.read_text()) if path.exists() else {}
            if data.get("status") in ("passed", "failed", "error", "resource_stop") and "resource_budget" in data:
                if data["status"] != "passed":
                    raise RuntimeError(f"Corrective verification did not pass: {path}")
                break
            time.sleep(1)
    for name, kind in work:
        old_m1 = Path("benchmarks/results/optimization-m1/current-gpu-verification") / f"{name}.json"
        if (
            name == "estimation_trajectory"
            and old_m1.exists()
            and json.loads(old_m1.read_text()).get("status") == "passed"
        ):
            results.append(dict(case=name, path=str(old_m1), status="passed", retained=True))
            continue
        out = (
            root / f"{name}.json"
            if kind == "m2"
            else Path("benchmarks/results/optimization-m1/corrected-gpu-verification") / f"{name}.json"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            old = json.loads(out.read_text())
            if old.get("status") in ("passed", "failed"):
                results.append(dict(case=name, path=str(out), status=old["status"], retained=True))
                continue
            archive = out.parent / "attempts" / datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%S")
            archive.mkdir(parents=True, exist_ok=True)
            old["status"] = "interrupted"
            old.setdefault("stop_reason", "Worker absent when execution resumed; incomplete evidence retained.")
            write_result(archive / out.name, old)
            if out.with_suffix(".log").exists():
                shutil.copy2(out.with_suffix(".log"), archive / out.with_suffix(".log").name)
        gpu = kind in ("m1", "jacobian", "fit-jacobian")
        os.environ.update(
            JAX_PLATFORMS="cuda" if gpu else "cpu",
            JAX_COMPILATION_CACHE_DIR=str(scratch / ("jax-gpu" if gpu else "jax-cpu")),
            XLA_PYTHON_CLIENT_PREALLOCATE="false",
            XLA_PYTHON_CLIENT_MEM_FRACTION="0.6",
        )
        if kind == "fit-jacobian":
            cmd = [sys.executable, "benchmarks/results/optimization-m2/operator-profile/fit-jacobian-probe.py"]
        elif kind == "jacobian":
            cmd = [
                sys.executable,
                "-m",
                "benchmarks.ad_demos.m1",
                "--worker",
                "--lane",
                "jacobian",
                "--setup",
                "global_4deg",
                "--physics",
                "default",
                "--device",
                "gpu",
                "--neutral-policy",
                "nonstable",
                "--mode",
                "acceptance",
                "--spinup-steps",
                "360",
                "--steps",
                "360",
                "--ram-checkpoints",
                "16",
                "--jacobian-repeats",
                "2",
                "--output",
                str(out),
            ]
        else:
            cmd = [
                sys.executable,
                "-m",
                "benchmarks.ad_demos",
                "--worker",
                "--demo",
                name,
                "--setup",
                "global_4deg" if gpu else "adjusted_basin",
                "--physics",
                "default" if gpu else "fixed",
                "--device",
                "gpu" if gpu else "cpu",
                "--neutral-policy",
                "nonstable",
                "--mode",
                "acceptance" if gpu else "study",
                "--spinup-steps",
                "360" if gpu else "0",
                "--ram-checkpoints",
                "16" if gpu else "64",
                "--output",
                str(out),
            ]
        write_result(index, dict(current=name, results=results))
        print("Starting", name, flush=True)
        result = guarded(cmd, out, timeout=43200, memory_mib=8500 if gpu else 6500, reserve_mib=1500)
        results.append(
            dict(
                case=name,
                path=str(out),
                status=result.get("status"),
                failed_checks=[c["name"] for c in result.get("checks", []) if not c["passed"]],
                resource_budget=result.get("resource_budget"),
            )
        )
        write_result(index, dict(current=None, results=results))
        print("Finished", name, result.get("status"), flush=True)


if __name__ == "__main__":
    main()
