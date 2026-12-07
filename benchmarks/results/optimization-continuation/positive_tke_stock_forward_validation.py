"""Compare the candidate turbulence policy with matched production ocean fields."""

from pathlib import Path
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "positive-tke-diffusion-annual-resume/result.json"
candidate = json.loads(parent.read_text())
assert candidate["status"] == "completed"
directory = root / "positive-tke-stock-forward-validation"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
os.environ.update(
    JAX_PLATFORMS="cuda,cpu",
    XLA_PYTHON_CLIENT_PREALLOCATE="false",
    JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu",
)
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = dict(candidate["config"])
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    observations=[],
    state_snapshots=[],
    adopted=False,
    completed_case=False,
    new_ad_trajectories=0,
    scope="Matched fresh 360-day production preparation and 360-day zero-control response versus the "
    "saved candidate with identical configuration and controls. Compare forward fields and circulation, "
    "and independently close the complete last-step TKE/EKE budgets from stored time levels. "
    "This does not verify total ocean energy closure, nonnegative TKE or physical policy adoption.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def snapshot(label, carry, parameters=None):
    path = directory / f"{label}.npz"
    arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
    arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
    if parameters is not None:
        arrays.update(
            {"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None}
        )
    np.savez_compressed(path, **arrays)
    record = dict(case=label, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    report["state_snapshots"].append(record)
    return arrays


def budgets(state, settings):
    tau, previous = int(state["tau"]), int(state["taum1"])
    w = state["dzw"].copy()
    w[-1] *= 0.5
    volume = state["area_t"][2:-2, 2:-2, None] * w * state["maskW"][2:-2, 2:-2]
    area = state["area_t"][2:-2, 2:-2] * state["maskW"][2:-2, 2:-2, -1]

    def work(values):
        return float(np.sum(volume * values[2:-2, 2:-2]))

    tke_sources = state["K_diss_v"] - state["P_diss_v"] - state["P_diss_adv"]
    if not settings["enable_store_cabbeling_heat"]:
        tke_sources -= state["P_diss_nonlin"]
    assert settings["enable_eke"] and not settings["enable_idemix"]
    tke_sources += state["eke_diss_tke"] + state["eke_diss_iw"] + state["K_diss_bot"]
    tke_rate = work(state["tke"][..., tau] - state["tke"][..., previous]) / settings["dt_mom"]
    tke_external = float(np.sum(area * (state["forc_tke_surface"][2:-2, 2:-2] + state["tke_surf_corr"][2:-2, 2:-2])))
    tke_rhs = work(tke_sources) + tke_external - work(state["tke_diss"])
    eke_sources = state["K_diss_gm"] + state["K_diss_h"] - state["P_diss_skew"]
    if settings["enable_store_cabbeling_heat"]:
        eke_sources -= state["P_diss_hmix"] + state["P_diss_iso"]
    eke_rate = work(state["eke"][..., tau] - state["eke"][..., previous]) / settings["dt_tracer"]
    eke_rhs = work(eke_sources) - work(state["eke_diss_iw"])
    results = {}
    for name, rate, rhs in (("tke", tke_rate, tke_rhs), ("eke", eke_rate, eke_rhs)):
        results[name] = dict(
            rate=rate,
            sources_minus_sinks=rhs,
            residual=rate - rhs,
            relative_residual=abs(rate - rhs) / max(abs(rate), abs(rhs), 1e-30),
            passed=bool(np.isclose(rate, rhs, rtol=1e-10, atol=1e-7)),
        )
    return results


save()
try:
    current = report["provenance"]["source_sha256"]
    prior = candidate["provenance"]["source_sha256"]
    changes = sorted(
        name for name in set(current) | set(prior) if name.startswith("veros/") and current.get(name) != prior.get(name)
    )
    assert changes == [
        "veros/core/consistent_tke.py",
        "veros/core/positive_tke_diffusion.py",
        "veros/core/thermodynamics.py",
        "veros/core/tke.py",
    ], changes
    for name in ("benchmarks/ad_demos/research_ocean.py", "benchmarks/ad_demos/finite_response.py"):
        assert current[name] == prior[name], name
    report["changed_physical_sources"] = changes
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    settings = dict(ocean.sim.state.settings.items())
    assert settings == candidate["response_settings"]
    snapshot("prepared-initial", ocean.initial)
    provider = Response(ocean, (2, 3, 6, 7), dict(config, spinup_steps=0)).finite_provider()
    provider.activate("forward")
    carry, parameters = provider.controls(jnp.zeros(4), 0, 0)
    for step in range(1, 361):
        carry, _ = ocean.prepared.step(carry, parameters=parameters)
        if int(carry.failure_code):
            report["native_failure_day"] = step
            snapshot("failed", carry, parameters)
            save()
            ocean.prepared.check_status(carry)
        if step % 120 == 0:
            values = ocean.observe(carry)
            report["observations"].append(
                dict(
                    step=step,
                    heat=float(values[ocean.heat_index]),
                    amoc=float(values[ocean.amoc_index]),
                    acc=float(values[ocean.acc_index]),
                )
            )
            save()
    production = snapshot("production-year-one", carry, parameters)
    record = next(row for row in candidate["state_snapshots"] if row["step"] == 360 and row["case"] == "base")
    assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
    with np.load(record["path"]) as archive:
        proposed = {name: archive[name].copy() for name in archive.files if not name.startswith("tangent_")}
    report["candidate_snapshot"] = record
    for name in (
        "area_t",
        "dzt",
        "dzw",
        "maskT",
        "maskU",
        "maskV",
        "maskW",
        "kbot",
        "xt",
        "yt",
        "dxu",
        "dyu",
        "cost",
        "cosu",
        "time",
        "itt",
    ):
        np.testing.assert_array_equal(production[name], proposed[name])
    for name in production:
        if name.startswith("parameter_") or name.startswith("research_"):
            np.testing.assert_array_equal(production[name], proposed[name])
    tau = int(production["tau"])
    volume = production["area_t"][2:-2, 2:-2, None] * production["dzt"] * production["maskT"][2:-2, 2:-2]
    w = production["dzw"].copy()
    w[-1] *= 0.5
    wvolume = production["area_t"][2:-2, 2:-2, None] * w * production["maskW"][2:-2, 2:-2]
    report["fields"] = {}
    for name in ("temp", "salt", "u", "v", "tke", "eke"):
        before = production[name][2:-2, 2:-2, :, tau]
        after = proposed[name][2:-2, 2:-2, :, int(proposed["tau"])]
        mask = "maskU" if name == "u" else "maskV" if name == "v" else "maskT"
        weights = (
            wvolume
            if name in ("tke", "eke")
            else production["area_t"][2:-2, 2:-2, None] * production["dzt"] * production[mask][2:-2, 2:-2]
        )
        delta = after - before
        row = dict(
            weighted_rms_difference=float(np.sqrt(np.sum(weights * delta**2) / np.sum(weights))),
            maximum_wet_difference=float(np.max(abs(delta)[weights > 0])),
        )
        if name in ("tke", "eke"):
            row["states"] = {}
            for label, values in (("production", before), ("candidate", after)):
                row["states"][label] = dict(
                    minimum=float(np.min(values[weights > 0])),
                    negative_volume_fraction=float(np.sum(weights * (values < 0)) / np.sum(weights)),
                    signed_mean=float(np.sum(weights * values) / np.sum(weights)),
                    positive_mean=float(np.sum(weights * np.maximum(values, 0)) / np.sum(weights)),
                )
        report["fields"][name] = row
    report["circulation"] = {}
    for name in ("heat", "amoc"):
        baseline = report["observations"][-1][name]
        proposed_value = candidate["measurements"][-1][name + "_value"]
        report["circulation"][name] = dict(
            production=baseline, candidate=proposed_value, relative_difference=(proposed_value - baseline) / baseline
        )
    report["budgets"] = {"production": budgets(production, settings), "candidate": budgets(proposed, settings)}
    report.update(status="measured", response_settings=settings)
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
