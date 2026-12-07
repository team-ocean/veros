"""Reuse independent physical audits and diagnose saved native timescales."""

import ast
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
LD = np.longdouble
STARTED = time.perf_counter()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


spec_path = ROOT / "native-finite-energy-corner-timescales-v1-specification.json"
spec = json.loads(spec_path.read_text())
prior = json.loads(checked(spec["prior_verification"]).read_text())
corner = json.loads(checked(spec["corner"]).read_text())
checked(corner["producer"])
checked(corner["policy"])
checked(corner["specification"])
assert corner["status"] == "measured" and corner["native_steps_completed"] == 1 and corner["AD_calls"] == 0
settings = corner["settings"]
constants = {}
source = REPO / "veros/core/density/linear_eq.py"
for node in ast.parse(source.read_text()).body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        constants[node.targets[0].id] = eval(compile(ast.Expression(node.value), str(source), "eval"), {}, constants)
BT, BS, RHO_EOS = (LD(constants[name]) for name in ("betaT", "betaS", "rho0"))
DT, RHO, GRAV = (LD(settings[name]) for name in ("dt_mom", "rho_0", "grav"))
# Extract only pure independent audit definitions. No producer or verifier
# module top level is imported or executed, and no completed case is rerun.
audit_path = checked(prior["producer"])
names = {"norm", "solve", "matrix", "feature", "shear_source", "audit"}
functions = [node for node in ast.parse(audit_path.read_text()).body if isinstance(node, ast.FunctionDef) and node.name in names]
assert len(functions) == len(names)
namespace = dict(np=np, LD=LD, brentq=brentq, settings=settings, constants=constants,
                 BT=BT, BS=BS, RHO_EOS=RHO_EOS, DT=DT, RHO=RHO, GRAV=GRAV, checked=checked)
exec(compile(ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[])), str(audit_path), "exec"), namespace)
features, physical = namespace["audit"](corner["initial"], corner["endpoint"], "near-exhausted-1e-12", strict=False)
assert np.isfinite(features).all() and physical["minimum_specific_TKE"] >= 0
np.testing.assert_allclose(features[-4:].reshape(2, 2), corner["accepted_factors"], rtol=1e-12, atol=1e-14)
with np.load(checked(corner["initial"]), allow_pickle=False) as a:
    width = np.broadcast_to(a["dzw"].astype(LD), a["maskW"].shape).copy()
    width[..., -1] /= 2
    volume = a["area_t"][..., None].astype(LD) * width * a["maskW"]
    corner_initial_energy = RHO * np.sum((volume * a["tke"][..., int(a["tau"])]).astype(LD)[2:-2, 2:-2])
physical["initial_TKE_energy_J"] = float(corner_initial_energy)
physical["recovery_bound_to_initial_TKE_ratio"] = physical["recovery_bound_J"] / float(corner_initial_energy)
corner_result = dict(status="verified", producer=ref(__file__), specification=ref(spec_path),
    parent=spec["corner"], reused_independent_audit=prior["producer"], completed_slice=spec["prior_verification"],
    physical=physical, exact_zero_endpoint_reused=prior["zero_bank"], model_steps=0, AD_calls=0,
    original_projection_failure_preserved=True,
    decision="The missing1e-12 ordinary corner passes the same independent native/root/bank/energy bounds. The weighted absolute energy recovery bound exceeds this tiny initial bank, so relative PE accuracy at that amplitude is unresolved. Positivity and the finite-bank equation pass; no derivative at exhaustion or global/default adoption is established.")
corner_output = ROOT / "native-finite-energy-corner-v1-verification.json"
assert not corner_output.exists()
corner_output.write_text(json.dumps(corner_result, indent=2) + "\n")

primal_verification = json.loads(checked(prior["prerequisite"]).read_text())
primal = json.loads(checked(primal_verification["parent"]).read_text())
for name in ("veros/core/tke.py", "veros/core/friction.py", "veros/core/thermodynamics.py", "veros/core/density/linear_eq.py"):
    assert ref(REPO / name)["sha256"] == primal["provenance"]["source_sha256"][name]
rows = []
for run in primal["runs"]:
    if run["label"] not in ("limited-1", "funded-1", "shear_powered-1", "two_column_transport"):
        continue
    with np.load(checked(run["initial"]), allow_pickle=False) as a, np.load(checked(run["endpoint"]), allow_pickle=False) as b:
        old = int(a["tau"])
        s = run["settings"]
        gamma = LD(s["c_eps"]) * b["sqrttke"].astype(LD) / b["mxl"].astype(LD)
        old_energy = b["tke"][..., old].astype(LD)
        nominal = b["kappaM"].astype(LD) / b["Prandtlnumber"].astype(LD)
        mixing = np.zeros_like(gamma)
        np.divide(nominal[..., :-1] * a["Nsqr"][..., :-1, old].astype(LD), old_energy[..., :-1],
                  out=mixing[..., :-1], where=old_energy[..., :-1] > 0)
        physical_source = namespace["shear_source"](b)
        growth = np.zeros_like(gamma)
        np.divide(physical_source, old_energy, out=growth, where=old_energy > 0)
        wet = b["maskW"][2:-2, 2:-2] & (old_energy[2:-2, 2:-2] > 0)
        gamma_values = gamma[2:-2, 2:-2][wet]
        mixing_values = mixing[2:-2, 2:-2][wet]
        growth_values = growth[2:-2, 2:-2][wet]
        rows.append(dict(label=run["label"], initial=run["initial"], endpoint=run["endpoint"],
            dt_seconds=s["dt_mom"], damping_rate_range_s_inverse=[float(gamma_values.min()), float(gamma_values.max())],
            damping_timescale_range_seconds=[float(1 / gamma_values.max()), float(1 / gamma_values.min())],
            maximum_nominal_mixing_loss_rate_s_inverse=float(mixing_values.max()),
            maximum_resolved_shear_growth_rate_s_inverse=float(growth_values.max()),
            maximum_dt_gamma=float(s["dt_mom"] * gamma_values.max()),
            maximum_dt_nominal_mixing_fraction=float(s["dt_mom"] * mixing_values.max()),
            maximum_total_rate_s_inverse=float(np.max((gamma + mixing + growth)[2:-2, 2:-2][wet]))))
selected = next(row for row in rows if row["label"] == "limited-1")
horizon = 3600.
minimum_steps = int(np.ceil(horizon * selected["maximum_total_rate_s_inverse"] / .25))
first_steps = 1 << (minimum_steps - 1).bit_length()
levels = [first_steps * factor for factor in (1, 2, 4)]
timescales = dict(status="diagnosed", producer=ref(__file__), specification=ref(spec_path),
    sources=[ref(REPO / name) for name in ("veros/core/tke.py", "veros/core/friction.py", "veros/core/thermodynamics.py")],
    primal=primal_verification["parent"], rows=rows, selected_case="limited-1", horizon_seconds=horizon,
    selection_rule="Use saved pre-step nominal mixing/E plus nativegamma and saved physicalshear/E. Require initialdt*sumrates<=0.25 and round the coarse count UP to a power of two. Freeze that count and its2x/4x refinements before any native temporal response. No outcome tuning.",
    selected_step_counts=levels, selected_dt_seconds=[horizon / count for count in levels],
    total_new_native_evaluations=sum(levels), maximum_column_TS_pairs=sum(levels) * 200,
    budget_admission_passes=bool(sum(levels) <= 2048),
    interpretation="Hour-long positivity and closed budgets do not establish temporal adequacy. Spending a bank on mixing before implicit dissipation can change the PE-versus-heat partition when dtgamma and nominalmixingfractions exceed1. The rates use a frozen old state and are not a whole-trajectory bound.",
    model_steps=0, AD_calls=0, seconds=time.perf_counter() - STARTED)
timescale_output = ROOT / "native-finite-energy-timescales-v1.json"
assert not timescale_output.exists()
timescale_output.write_text(json.dumps(timescales, indent=2) + "\n")
print(json.dumps(dict(status="verified", corner=str(corner_output), timescales=str(timescale_output),
    maximum_dt_gamma=max(row["maximum_dt_gamma"] for row in rows), selected_step_counts=levels,
    selected_dt_seconds=timescales["selected_dt_seconds"], seconds=time.perf_counter() - STARTED)), flush=True)
