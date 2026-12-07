"""Saved-array accounting for the prescribed native temporal experiment."""

import ast
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

LD = np.longdouble
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def auditor(verification, settings):
    prior = json.loads(checked(verification).read_text())
    path = checked(prior["producer"])
    constants = {}
    source = REPO / "veros/core/density/linear_eq.py"
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            constants[node.targets[0].id] = eval(compile(ast.Expression(node.value), str(source), "eval"), {}, constants)
    names = {"norm", "solve", "matrix", "feature", "shear_source", "audit"}
    functions = [copy.deepcopy(node) for node in ast.parse(path.read_text()).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(functions) == len(names)
    scope = dict(np=np, LD=LD, brentq=brentq, settings=settings, constants=constants, checked=checked,
                 BT=LD(constants["betaT"]), BS=LD(constants["betaS"]), RHO_EOS=LD(constants["rho0"]),
                 DT=LD(settings["dt_mom"]), RHO=LD(settings["rho_0"]), GRAV=LD(settings["grav"]))
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[])), str(path), "exec"), scope)
    return scope


def accounting(initial, endpoint, settings, scope):
    """Reconstruct work, bank, PE and old-state rates from complete arrays."""
    with np.load(checked(initial), allow_pickle=False) as a, np.load(checked(endpoint), allow_pickle=False) as b:
        t0, t1 = int(a["tau"]), int(b["tau"])
        dt, rho, grav = (LD(settings[name]) for name in ("dt_mom", "rho_0", "grav"))
        width = b["dzw"].astype(LD).copy()
        width[-1] /= 2
        wvolume = b["area_t"][..., None].astype(LD) * width * b["maskW"]
        interior = (slice(2, -2), slice(2, -2))
        total = lambda value: np.sum((value * wvolume)[interior], dtype=LD)
        old = a["tke"][..., t0].astype(LD)
        new = b["tke"][..., t1].astype(LD)
        work = dt * b["kappaH"].astype(LD) * b["Nsqr"][..., t1].astype(LD)
        work[..., -1] = 0
        shear = scope["shear_source"](b)
        heat = dt * b["tke_diss"].astype(LD)
        gamma = LD(settings["c_eps"]) * b["sqrttke"].astype(LD) / b["mxl"].astype(LD)
        nominal = b["kappaM"].astype(LD) / b["Prandtlnumber"].astype(LD)
        demand = nominal * a["Nsqr"][..., t0].astype(LD)
        demand[..., -1] = 0
        extra = np.zeros_like(old)
        np.divide(np.maximum(demand, 0) + shear, old, out=extra, where=old > 0)
        feasible = ((demand <= 0) & (shear == 0)) | (old > 0)
        assert np.all(feasible[interior][b["maskW"][interior]])
        maximum_rate = np.max((dt * (gamma + extra))[interior][b["maskW"][interior]])
        volume = a["area_t"][2:-2, 2:-2, None].astype(LD) * a["dzt"].astype(LD) * a["maskT"][interior]
        dT = b["temp"][2:-2, 2:-2, :, t1].astype(LD) - a["temp"][2:-2, 2:-2, :, t0].astype(LD)
        dS = b["salt"][2:-2, 2:-2, :, t1].astype(LD) - a["salt"][2:-2, 2:-2, :, t0].astype(LD)
        pe = grav * scope["RHO_EOS"] * np.sum((-scope["BT"] * dT + scope["BS"] * dS) * volume * a["zt"].astype(LD))
        return dict(initial_bank_J=float(rho * total(old)), remaining_TKE_J=float(rho * total(new)),
                    actual_mixing_work_J=float(rho * total(work)), TKE_heat_J=float(rho * total(heat)),
                    physical_shear_J=float(rho * dt * total(shear)), PE_gain_J=float(pe),
                    maximum_dimensionless_rate=float(maximum_rate))


def allocation(initial, final, rows, settings, scope):
    endpoint = accounting(initial, final, settings, scope)
    result = {name: float(sum(LD(row["accounting"][name]) for row in rows))
              for name in ("actual_mixing_work_J", "TKE_heat_J", "physical_shear_J")}
    result.update(initial_bank_J=endpoint["initial_bank_J"], remaining_TKE_J=endpoint["remaining_TKE_J"],
                  PE_gain_J=endpoint["PE_gain_J"], BE_heat_J=float(sum(LD(row["physical"]["BE_heat_J"]) for row in rows)),
                  independent_recovery_bound_J=float(sum(LD(row["physical"]["recovery_bound_J"]) for row in rows)),
                  maximum_dimensionless_rate=max(row["accounting"]["maximum_dimensionless_rate"] for row in rows),
                  limited_column_steps=sum(not root.get("funded", True) for row in rows for root in row["physical"]["roots"]))
    bound = result["independent_recovery_bound_J"]
    assert abs(result["PE_gain_J"] - result["actual_mixing_work_J"]) <= bound
    assert abs(result["physical_shear_J"]) <= bound and result["BE_heat_J"] <= bound
    assert abs(result["PE_gain_J"] + result["remaining_TKE_J"] + result["TKE_heat_J"] + result["BE_heat_J"]
               - result["initial_bank_J"]) <= bound
    return result


def gates(levels, hourly):
    bank = LD(levels[0]["initial_bank_J"])
    names = ("PE_gain_J", "TKE_heat_J", "BE_heat_J", "remaining_TKE_J")
    output = dict(initial_bank_J=float(bank), comparisons=[], independent_recovery_passed=True,
                  fine_pair_passed=True, resolved_orders_passed=True, hourly_comparison={})
    for level in levels:
        output["independent_recovery_passed"] &= level["independent_recovery_bound_J"] < LD("0.001") * bank
    for name in names:
        d0, d1 = (abs(LD(levels[index + 1][name]) - LD(levels[index][name])) for index in (0, 1))
        floor0 = sum(LD(level["independent_recovery_bound_J"]) for level in levels[:2])
        floor1 = sum(LD(level["independent_recovery_bound_J"]) for level in levels[1:])
        resolved = bool(d0 > floor0 and d1 > floor1)
        order = float(np.log2(d0 / d1)) if resolved else None
        passed = bool(d1 <= LD("0.01") * bank)
        order_passed = bool(not resolved or order >= .8)
        output["comparisons"].append(dict(quantity=name, coarse_difference_J=float(d0), fine_difference_J=float(d1),
            fine_difference_initial_bank_fraction=float(d1 / bank), fine_pair_passed=passed,
            coarse_recovery_floor_J=float(floor0), fine_recovery_floor_J=float(floor1),
            order_resolved=resolved, observed_order=order, order_passed=order_passed))
        output["fine_pair_passed"] &= passed
        output["resolved_orders_passed"] &= order_passed
        output["hourly_comparison"][name] = float((LD(hourly[name]) - LD(levels[-1][name])) / bank)
    output["passed"] = all(output[name] for name in ("independent_recovery_passed", "fine_pair_passed", "resolved_orders_passed"))
    output["scope"] = "Prescribed homogeneous linear-EOS native common-hour numerical allocation only. Below-floor orders are unresolved. Hourly discrepancy is reported separately."
    return output
