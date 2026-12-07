"""Invert the saved Adams–Bashforth transport increment on the original map."""

import ast
import hashlib
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-tke-advection-saved-v2"


def check_archived_order(spec, prep):
    settings = prep["model_settings"]
    assert settings["enable_tke"] and settings["enable_tke_superbee_advection"]
    assert not settings["enable_tke_upwind_advection"] and not settings["enable_tke_hor_diffusion"]
    assert settings["AB_eps"] == spec["adams_bashforth_epsilon"] and settings["dt_tracer"] == spec["tracer_step_s"]
    source_path = checked(spec["archived_source"])
    found = {}
    with ZipFile(source_path) as source:
        for path in ("veros/core/tke.py", "veros/veros.py", "veros/setups/global_4deg/global_4deg.py"):
            data = source.read(path)
            digest = hashlib.sha256(data).hexdigest()
            assert digest == prep["provenance"]["source_sha256"][path]
            found[path] = ast.parse(data.decode())
    tke = next(node for node in found["veros/core/tke.py"].body
        if isinstance(node, ast.FunctionDef) and node.name == "integrate_tke_kernel")
    control = [node for node in tke.body if isinstance(node, ast.If)
        and ast.unparse(node.test) == "settings.enable_tke_superbee_advection or settings.enable_tke_upwind_advection"]
    assert len(control) == 1
    statement = next(node for node in control[0].body if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "vs.tke")
    assert ast.unparse(statement.value) == (
        "update_add(vs.tke, at[:, :, :, vs.taup1], settings.dt_tracer * "
        "((1.5 + settings.AB_eps) * vs.dtke[:, :, :, vs.tau] - (0.5 + settings.AB_eps) * vs.dtke[:, :, :, vs.taum1]))"
    )
    before = [node for node in tke.body if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "vs.tke"]
    assert ast.unparse(before[-1].value) == (
        "update(vs.tke, at[2:-2, 2:-2, -1, vs.taup1], npx.maximum(0.0, vs.tke[2:-2, 2:-2, -1, vs.taup1]))"
    )
    assert before[-1].lineno < statement.lineno
    assert isinstance(tke.body[-1], ast.Return) and not any(
        isinstance(node, ast.Assign) and any(ast.unparse(target) == "vs.tke" for target in node.targets)
        and node.lineno > statement.lineno for node in ast.walk(tke))
    step = next(node for node in ast.walk(found["veros/veros.py"])
        if isinstance(node, ast.FunctionDef) and node.name == "_step_dynamics")
    touches = [ast.unparse(node.value) for node in ast.walk(step) if isinstance(node, ast.Assign)
        and any(ast.unparse(target) == "vs.tke" for target in node.targets)]
    assert touches == ["utilities.enforce_boundaries(vs.tke, settings.enable_cyclic_x)"]
    hooks = [node for node in ast.walk(found["veros/setups/global_4deg/global_4deg.py"])
        if isinstance(node, ast.FunctionDef) and node.name == "after_timestep"]
    assert len(hooks) == 1 and len(hooks[0].body) == 1 and isinstance(hooks[0].body[0], ast.Pass)


def measure(before, pre_advection, after, advection, support, cutoff):
    negative_before = before < -cutoff
    negative_pre_advection = pre_advection < -cutoff
    negative_after = after < -cutoff
    deficit = [np.maximum(0, -phase) * support for phase in (before, pre_advection, after)]
    a, b, c = [float(value.sum()) for value in deficit]
    generated = ~negative_pre_advection & negative_after & support
    relieved = negative_pre_advection & ~negative_after & support
    retained = negative_pre_advection & negative_after & support
    return dict(input_negative_interfaces=int(np.count_nonzero(negative_before & support)),
        pre_advection_negative_interfaces=int(np.count_nonzero(negative_pre_advection & support)),
        output_negative_interfaces=int(np.count_nonzero(negative_after & support)),
        newly_negative_at_transport=int(generated.sum()), no_longer_negative_after_transport=int(relieved.sum()),
        output_minimum_m2_per_s2=float(after[support].min()),
        pre_advection_minimum_m2_per_s2=float(pre_advection[support].min()),
        input_deficit_sum=a, pre_advection_deficit_sum=b, final_deficit_sum=c,
        pre_transport_update_deficit_change=b-a, advection_deficit_change=c-b,
        final_negative_sum_at_cells_generated_by_transport=float(deficit[-1][generated].sum()),
        final_negative_sum_at_retained_negative_cells=float(deficit[-1][retained].sum()),
        maximum_absolute_advection_increment=float(np.max(np.abs(advection[support]))))


def main():
    began = time.monotonic()
    spec_ref = ref(ROOT / (PREFIX + "-specification.json"))
    spec = json.loads(checked(spec_ref).read_text())
    checked(spec["producer"])
    prep = json.loads(checked(spec["preparation"]).read_text())
    support = json.loads(checked(spec["support_decision"]).read_text())
    assert len(prep["samples"]) == len(support["records"]) == spec["checkpoint_count"]
    assert not prep["state_gate_passed"] and not support["original_physical_gate_passed"]
    check_archived_order(spec, prep)
    partition = next(item for item in prep["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json")
    fields = json.loads(checked(partition).read_text())["fields"]
    boundaries = np.r_[0, np.cumsum([item["coordinates"] for item in fields])]
    slices = {field["field"]: slice(boundaries[index], boundaries[index + 1]) for index, field in enumerate(fields)}
    scales = {field["field"]: field["physical_scale"] for field in fields}
    with np.load(checked(spec["phase_arrays"]), allow_pickle=False) as archive:
        wet = archive["mask_tke"][2:-2, 2:-2]
        np.testing.assert_array_equal(wet, archive["mask_dtke"][2:-2, 2:-2])
        np.testing.assert_array_equal(wet, archive["maskW"][2:-2, 2:-2])
    deep = wet.copy()
    deep[..., -1] = False
    surface = wet & ~deep
    assert deep.any() and surface.any()
    step = np.longdouble(spec["tracer_step_s"])
    epsilon = np.longdouble(str(spec["adams_bashforth_epsilon"]))
    cutoff = spec["roundoff_tolerance_m2_per_s2"]
    records = []
    first_mapped = None
    for sample, prior_row in zip(prep["samples"], support["records"], strict=True):
        with np.load(checked(sample["packed_state"]), allow_pickle=False) as data:
            state, mapped = data["state"], data["value"]
        if sample["iteration"] == 0:
            first_mapped = mapped.copy()
        elif sample["iteration"] == 1:
            np.testing.assert_array_equal(first_mapped, state)
            first_mapped = None
        def values(vector, name):
            return vector[slices[name]].reshape(*wet.shape, 3)
        energy, result = [values(vector, "tke") for vector in (state, mapped)]
        previous, tendency = [values(vector, "dtke") for vector in (state, mapped)]
        checks = ((result[..., 1:], energy[..., :2], scales["tke"]),
                  (tendency[..., 0], previous[..., 2], scales["dtke"]),
                  (tendency[..., 2], previous[..., 1], scales["dtke"]))
        maximum_history_pack_ulps = 0.0
        for stored, incoming, physical_scale in checks:
            roundtrip = (incoming * physical_scale) / physical_scale
            # The frozen model unpacks and repacks the unchanged slots.
            # Compare at the representational precision of that roundtrip.
            step_size = np.spacing(abs(roundtrip))
            ulps = np.max(np.abs(stored - roundtrip) / step_size)
            assert ulps <= spec["maximum_history_pack_ulps"], (sample["iteration"], float(ulps))
            maximum_history_pack_ulps = max(maximum_history_pack_ulps, float(ulps))
        assert energy.shape[-1] == 3 and not energy[~wet].any() and not result[~wet].any()
        delta = step * np.longdouble(scales["dtke"]) * (
            (np.longdouble("1.5") + epsilon) * tendency[..., 1].astype(np.longdouble) -
            (np.longdouble(".5") + epsilon) * previous[..., 1].astype(np.longdouble))
        original, output = (x[..., 0].astype(np.longdouble) * np.longdouble(scales["tke"]) for x in (energy, result))
        before_transport = output - delta
        assert np.all(before_transport[surface] >= -cutoff)
        assert np.count_nonzero((original < 0) & wet) == prior_row["current_tke"]["negative_count"]
        regions = {name: measure(original, before_transport, output, delta, mask, cutoff)
            for name, mask in (("all_wet", wet), ("interior", deep), ("surface", surface))}
        records.append(dict(iteration=sample["iteration"], root_residual=sample["residual"], regions=regions,
            roundoff_surface_pre_transport_minimum=float(before_transport[surface].min()),
            maximum_history_pack_ulps=maximum_history_pack_ulps))

    result = dict(status="verified_saved_pre_advection_tke_reconstruction", records=records,
        source_and_history_checks_pass=True, original_root_accepted=False, original_physical_gate_passed=False,
        ordinary_steps=0, AD_calls=0, optimization_calls=0, specification=spec_ref, producer=ref(__file__),
        host_seconds=time.monotonic() - began)
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
