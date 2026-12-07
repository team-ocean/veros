"""Save a bitwise replay and daily tracer diagnostics for the dominant inverse layer."""

import hashlib
import json
from pathlib import Path
import platform
import sys
import time

from published_directional_ordinary_v1 import read, write
from published_directional_v1 import ROOT, sha256
from published_inverse_ordinary_v1 import fixed_inputs


PREFIX = "published-inverse-layer-budget-v1"


def fixed_evidence(spec):
    weight_spec = read(spec["weight_specification"], spec["weight_specification_sha256"])
    weights = read(spec["weight_result"], spec["weight_result_sha256"])
    assert weights["specification_sha256"] == spec["weight_specification_sha256"]
    guard = read("published-inverse-weights-v1-guard.json", spec["weight_guard_sha256"])
    assert weights["status"] == "verified_weight_reconstruction" and "returncode" not in guard
    regular = read(weight_spec["ordinary_specification"], weight_spec["ordinary_specification_sha256"])
    decision = read(weight_spec["ordinary_decision"], weight_spec["ordinary_decision_sha256"])
    layer = read(weight_spec["historical_layer"], weight_spec["historical_layer_sha256"])
    raw_name = "published-inverse-ordinary-v1/result.json"
    raw = read(raw_name, decision["sources"][raw_name])
    return regular, layer, raw, weights


def main(output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from benchmarks.ad_demos.responses import Response
    from veros.core.special import tdma_

    started = time.monotonic()
    spec_name = f"{PREFIX}-specification.json"
    spec = read(spec_name)
    regular, layer, raw, weights = fixed_evidence(spec)
    source, _, _ = fixed_inputs(regular)
    runtime = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT and runtime == source["runtime"]
    report = dict(status="running", new_ocean_steps=0, new_ocean_products=0, paths={})
    write(output, report)
    ocean = ResearchOcean(dict(raw["config"], artifact_directory=str(output.parent)), CASES[regular["case"]])
    response = Response(ocean, regular["control_indices"], ocean.config)
    prepared = ocean.prepared
    settings = prepared._template.settings
    assert settings.enable_neutral_nonstable_zero_slope and settings.enable_neutral_diffusion and settings.enable_skew_diffusion
    assert not settings.enable_hor_diffusion and not settings.enable_biharmonic_mixing and not settings.enable_tempsalt_sources
    assert settings.dt_tracer == 86400 and not ocean.sim._plugin_interfaces
    level = layer["level_bottom_up"]
    cell = (slice(2, -2), slice(2, -2), level)
    weight_path = ROOT / weights["array_archive"]["path"]
    assert sha256(weight_path) == weights["array_archive"]["sha256"]
    with np.load(weight_path, allow_pickle=False) as archive:
        support = archive["base"] > 0

    for label, weight_row in weights["paths"].items():
        archived = raw["paths"][label]
        assert weight_row["controls"] == archived["controls"]
        row = dict(day=0, exact_replay_days=[], controls=archived["controls"])
        report["paths"][label] = row
        carry, parameters = ocean.controls(response.full(jnp.asarray(row["controls"], dtype=jnp.float64)), phase_days=0)
        prepared.check_status(carry)
        variables = carry.variables
        assert all(hashlib.sha256(np.ascontiguousarray(variables.get(name))).hexdigest() == digest
                   for name, digest in weight_row["geometry_digests"].items())
        assert np.all(np.asarray(variables.maskT[cell])[support])
        temp = [np.asarray(variables.temp[cell + (int(variables.tau),)])]
        advective, neutral, vertical = [], [], []
        residual_peak = 0.0
        for day in range(1, spec["horizon"] + 1):
            report["new_ocean_steps"] += 1
            assert report["new_ocean_steps"] <= spec["budget"]["native_steps"]
            carry, _ = prepared.step(carry, parameters=parameters)
            prepared.check_status(carry)
            variables = carry.variables
            assert int(variables.tau) == (day + 1) % 3
            temp.append(np.asarray(variables.temp[cell + (int(variables.tau),)]))
            tendencies = np.asarray(variables.dtemp[cell])
            ab = (1.5 + settings.AB_eps) * tendencies[..., int(variables.taum1)]
            ab -= (0.5 + settings.AB_eps) * tendencies[..., int(variables.taup1)]
            advective.append(settings.dt_tracer * ab)
            neutral.append(settings.dt_tracer * np.asarray(variables.dtemp_iso[cell]))
            vertical.append(settings.dt_tracer * np.asarray(variables.dtemp_vmix[cell]))
            residual = temp[-1] - temp[-2] - advective[-1] - neutral[-1] - vertical[-1]
            residual_peak = max(residual_peak, float(np.max(np.abs(residual[support]))))
            assert residual_peak <= spec["closure_atol_k"]
            if day in spec["replay_days"]:
                expected = next(frame["field_digests"] for frame in archived["boundaries"] if frame["day"] == day)
                actual = {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest()
                          for name, value in variables.items()}
                assert len(actual) == 137 and actual == expected
                row["exact_replay_days"].append(day)
            row.update(day=day, max_local_budget_residual_k=residual_peak)
            write(output, report)
        array_path = output.with_name(label + ".npz")
        with array_path.open("xb") as stream:
            np.savez_compressed(stream, temperature=temp, advection=advective, neutral_and_skew=neutral, vertical_mixing=vertical)
        row["array"] = dict(path=str(array_path.relative_to(ROOT)), sha256=sha256(array_path))
        write(output, report)
    report.update(status="verified_daily_layer_replay", runtime=runtime, seconds=time.monotonic()-started,
                  specification_sha256=sha256(ROOT / spec_name), producer_sha256=sha256(Path(__file__)))
    write(output, report)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
