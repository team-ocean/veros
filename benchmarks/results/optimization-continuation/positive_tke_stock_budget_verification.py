"""Reconstruct both recorded native turbulence budgets with the correct EKE source branch."""
from pathlib import Path
import hashlib,json,time
import numpy as np
root=Path(__file__).resolve().parent
parent=root/'positive-tke-stock-forward-validation/result.json'
prior=json.loads(parent.read_text());assert prior['status']=='measured'
output=root/'positive-tke-stock-budget-verification.json';assert not output.exists()
started=time.perf_counter()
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
    if not settings["enable_store_cabbeling_heat"]:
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
records={'production':next(r for r in prior['state_snapshots'] if r['case']=='production-year-one'),'candidate':prior['candidate_snapshot']}
results={}
for label,record in records.items():
    path=Path(record['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256']
    with np.load(path) as archive:state={n:archive[n].copy() for n in archive.files if not n.startswith('tangent_')}
    results[label]=budgets(state,prior['response_settings'])
report=dict(status='passed' if all(v['passed'] for row in results.values() for v in row.values()) else 'failed',
 producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
 parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),budgets=results,ocean_steps=0,
 seconds=time.perf_counter()-started,adopted=False,scope='Independent saved-time-level TKE/EKE source-minus-sink reconstruction. EKE subtracts isopycnal and horizontal nonlinear work when cabbeling is not stored as heat, as in the recorded native kernel. Preserve the initial reversed-branch audit; no ocean rerun or changed tolerance.')
output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report['budgets']))
