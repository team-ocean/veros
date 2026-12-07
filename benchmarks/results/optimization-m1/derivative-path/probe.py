from pathlib import Path
import sys, time, hashlib
from benchmarks.ad_demos.baseline import configure

configure()
import jax, jax.numpy as jnp, numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect, file_hash
from benchmarks.ad_demos.__main__ import write_result

config = dict(
    setup="global_4deg",
    physics="default",
    mode="acceptance",
    steps=3600,
    spinup_steps=360,
    neutral_policy="nonstable",
    ram_checkpoints=16,
    disk_checkpoints=0,
)
root = Path("benchmarks/results/optimization-m1/derivative-path")
root.mkdir(parents=True, exist_ok=True)
path = root / "path.json"
started = time.perf_counter()
epsilon = 1e-5
report = dict(
    status="running",
    config=config,
    epsilon=epsilon,
    provenance=collect(config, source_directory=root / "sources"),
    probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    probe_source_snapshot=str(root / "probe.py"),
    measurements=[],
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(path, report)


save()
ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
response = Response(ocean, (2, 3, 6, 7), config)
provider = response.finite_provider()
provider.activate("tangent")
point = jnp.zeros(4)
direction = jnp.arange(1, 5, dtype=point.dtype)
direction /= jnp.linalg.norm(direction)
(base, parameters), (tangent, parameter_tangent) = jax.jvp(lambda z: provider.controls(z, 0, 0), (point,), (direction,))
base, parameters = provider.controls(point, 0, 0)
plus, plus_parameters = provider.controls(point + epsilon * direction, 0, 0)
minus, minus_parameters = provider.controls(point - epsilon * direction, 0, 0)
observations = []
for step in range(1, 3601):
    _, tangent = provider.tangent_step(base, parameters, tangent, parameter_tangent)
    base, _ = ocean.prepared.step(base, parameters=parameters)
    plus, _ = ocean.prepared.step(plus, parameters=plus_parameters)
    minus, _ = ocean.prepared.step(minus, parameters=minus_parameters)
    for carry in (base, plus, minus):
        ocean.prepared.check_status(carry)
    if step not in (1, 7, 30, 90) and step % 120:
        continue
    value, product = jax.jvp(ocean.observe, (base,), (tangent,))
    positive, negative = ocean.observe(plus), ocean.observe(minus)
    difference = (positive - negative) / (2 * epsilon)
    row = dict(
        step=step,
        heat=dict(
            value=float(value[ocean.heat_index]),
            jvp=float(product[ocean.heat_index]),
            finite_difference=float(difference[ocean.heat_index]),
        ),
        fields={},
        branch_masks={},
    )
    for name, mask in [
        ("temp", "maskT"),
        ("salt", "maskT"),
        ("u", "maskU"),
        ("v", "maskV"),
        ("tke", "maskW"),
        ("eke", "maskW"),
        ("E_iw", "maskW"),
    ]:
        if name not in base.variables:
            continue
        a = np.asarray(getattr(tangent.variables, name)[2:-2, 2:-2, :, base.variables.tau])
        fd = np.asarray(
            (
                getattr(plus.variables, name)[2:-2, 2:-2, :, plus.variables.tau]
                - getattr(minus.variables, name)[2:-2, 2:-2, :, minus.variables.tau]
            )
            / (2 * epsilon)
        )
        wet = np.asarray(getattr(base.variables, mask)[2:-2, 2:-2]) > 0
        norm = np.linalg.norm(a[wet])
        error = np.linalg.norm((fd - a)[wet])
        idx = np.unravel_index(np.argmax(np.abs((fd - a) * wet)), a.shape)
        row["fields"][name] = dict(
            jvp_norm=float(norm),
            fd_error_norm=float(error),
            relative_error=float(error / max(norm, 1e-30)),
            largest_error_cell=list(map(int, idx)),
            jvp_at_cell=float(a[idx]),
            fd_at_cell=float(fd[idx]),
        )
    for name, threshold, mask in [
        ("Nsqr", 0, "maskW"),
        ("tke", 0, "maskW"),
        ("eke", 0, "maskW"),
        ("temp", -1.8, "maskT"),
    ]:
        if name not in base.variables:
            continue
        arrays = [np.asarray(getattr(c.variables, name)[2:-2, 2:-2, :, c.variables.tau]) for c in (base, plus, minus)]
        wet = np.asarray(getattr(base.variables, mask)[2:-2, 2:-2]) > 0
        if name == "temp":
            arrays = [a[..., -1] for a in arrays]
            wet = wet[..., -1]
        masks = [a < threshold for a in arrays]
        row["branch_masks"][name] = dict(
            positive_negative_disagreements=int(np.sum((masks[1] != masks[2]) & wet)),
            baseline_count=int(np.sum(masks[0] & wet)),
            minimum_distance=float(np.min(np.abs(arrays[0][wet] - threshold))),
        )
    report["measurements"].append(row)
    if step in (1200, 2400, 3600):
        observations.append(row["heat"])
    save()
    print("Measured step", step, "heat derivative", row["heat"]["jvp"], row["heat"]["finite_difference"], flush=True)
    if step in (360, 720, 1200, 2400, 3600):
        arrays = {
            f"{prefix}_{name}": np.asarray(getattr(c.variables, name))
            for prefix, c in [("base", base), ("plus", plus), ("minus", minus), ("tangent", tangent)]
            for name in ("temp", "salt", "Nsqr", "tke", "eke", "E_iw", "Ai_ez", "Ai_nz", "K_11", "K_22")
            if name in c.variables
        }
        arrays["tau"] = np.asarray(base.variables.tau)
        state_path = root / f"state-{step}.npz"
        np.savez_compressed(state_path, **arrays)
        report.setdefault("state_snapshots", []).append(
            dict(step=step, path=str(state_path), sha256=file_hash(state_path))
        )
        save()
report["mean_heat_products"] = dict(
    jvp=float(np.mean([r["jvp"] for r in observations])),
    finite_difference=float(np.mean([r["finite_difference"] for r in observations])),
)
report["status"] = "completed"
save()
