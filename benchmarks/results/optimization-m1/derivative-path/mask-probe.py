from pathlib import Path
import sys, time, hashlib
from benchmarks.ad_demos.baseline import configure

configure()
import jax, jax.numpy as jnp, numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

config = dict(
    setup="global_4deg",
    physics="default",
    mode="acceptance",
    steps=7,
    spinup_steps=360,
    neutral_policy="nonstable",
    ram_checkpoints=16,
    disk_checkpoints=0,
)
root = Path("benchmarks/results/optimization-m1/derivative-path")
path = root / "early-mask-trace.json"
started = time.perf_counter()
report = dict(
    status="running",
    config=config,
    provenance=collect(config, source_directory=root / "sources"),
    probe_source_snapshot=str(root / "mask-probe.py"),
    probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    samples=[],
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
(base, p), (dc, dp) = jax.jvp(lambda z: provider.controls(z, 0, 0), (point,), (direction,))
base, p = provider.controls(point, 0, 0)

epsilon=1e-5
plus,pp=provider.controls(point+epsilon*direction,0,0)
minus,pm=provider.controls(point-epsilon*direction,0,0)
volume=np.asarray(base.variables.area_t[2:-2,2:-2,None]*base.variables.dzw*base.variables.maskW[2:-2,2:-2]).copy();volume[...,-1]*=.5
cell=(60,11,13)
def mask_and_volume(c):
 a=np.asarray(c.variables.tke[2:-2,2:-2,:,c.variables.tau]);mask=a[...,:-1]>0
 return a,mask,float(np.sum(volume[...,:-1]*mask)+np.sum(volume[...,-1]))
for step in range(1,8):
 before=[mask_and_volume(c) for c in (base,plus,minus)]
 changed=(before[1][1]!=before[2][1])&(volume[...,:-1]>0)
 indices=np.argwhere(changed)
 _,dc=provider.tangent_step(base,p,dc,dp)
 base,_=ocean.prepared.step(base,parameters=p)
 plus,_=ocean.prepared.step(plus,parameters=pp)
 minus,_=ocean.prepared.step(minus,parameters=pm)
 for c in (base,plus,minus):ocean.prepared.check_status(c)
 ratios=[float(c.variables.P_diss_adv[2,2,-1]) for c in (base,plus,minus)]
 qad=float(dc.variables.P_diss_adv[2,2,-1]);qfd=(ratios[1]-ratios[2])/(2*epsilon)
 cells=[dict(cell=idx.tolist(),tke=[float(a[tuple(idx)]) for a,m,d in before]) for idx in indices[:20]]
 row=dict(step=step,mask_disagreements=int(changed.sum()),changed_cells=cells,denominators=[a[2] for a in before],ratio_values=ratios,ratio_jvp=qad,ratio_fd=qfd,denominator_jump_contribution=-ratios[0]*(before[1][2]-before[2][2])/(2*epsilon*before[0][2]),tke_at_cell=[float(c.variables.tke[2+cell[0],2+cell[1],cell[2],c.variables.tau]) for c in (base,plus,minus)],tke_jvp_at_cell=float(dc.variables.tke[2+cell[0],2+cell[1],cell[2],base.variables.tau]))
 report['samples'].append(row);save();print('Mask trace',step,row['mask_disagreements'],qad,qfd,flush=True)
report['status']='completed';save()
