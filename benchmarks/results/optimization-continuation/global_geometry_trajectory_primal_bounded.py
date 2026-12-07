"""De-risk independent global geometry refinement before response products."""
from pathlib import Path
import hashlib
import time
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.geometry_reference import RefinedGeometry
from benchmarks.ad_demos.grid_reference import physical_horizontal_measures,trajectory_error,horizontal_alignment_residual
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

from veros.integration import PreparedIntegrator
original_advance = PreparedIntegrator.advance

def synchronous_advance(self, carry, *, n_steps, final_only=False, **kwargs):
    if not final_only:
        return original_advance(self, carry, n_steps=n_steps, final_only=final_only, **kwargs)
    assert n_steps > 0
    for _ in range(n_steps):
        carry, records = self.step(carry, **kwargs)
        jax.block_until_ready(carry)
        self.check_status(carry)
    return carry, records

PreparedIntegrator.advance = synchronous_advance

root=Path(__file__).parent;output=root/'global-geometry-trajectory-primal-bounded.json';assert not output.exists()
started=time.perf_counter()
config=dict(setup='global_4deg',physics='default',mode='study',steps=30,spinup_steps=0,neutral_policy='nonstable',ram_checkpoints=4,disk_checkpoints=0,device='cpu')
report=dict(status='running',phase='setup',config=config,producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    provenance=collect(config,source_directory=root/(output.stem+'-sources')),checks=[],
    coarse_steps=30,fine_steps=60,scope='Independent 2x2x2 stock global partial-cell refinement with fixed reference levels and matched physical wet depths, conservative initialization and the declared 30 coarse/60 fine native trajectory steps. Exact spherical comparison measures are distinct from native budget measures. Native endpoints synchronize each carried state before enqueueing another step; timesteps and scientific criteria are unchanged. Physical projection and conservative initialization are checked before trajectory derivatives or fits. No derivative or complete geometry acceptance is claimed.')
def save():report['seconds']=time.perf_counter()-started;write_result(output,report)
def check(name,passed,detail=None):
    report['checks'].append(dict(name=name,passed=bool(passed),detail=detail));save()
    if not passed:raise AssertionError(name)
save()
try:
    ocean=ResearchOcean(config,CASES['geometry_trajectory'])
    initial,parameters=ocean.controls(jnp.zeros(16))
    report['phase']='prepare_refinement';save()
    reference=RefinedGeometry(ocean,2)
    report['vertical_metrics']={name:np.asarray(getattr(reference.simulation.state.variables,name)).tolist() for name in ('dzt','dzw')}
    check('positive refined staggered spacings',min(report['vertical_metrics']['dzw'])>0,min(report['vertical_metrics']['dzw']))
    report['phase']='conservative_initialization';save()
    fine=jax.jit(reference.initial)(initial)
    reference.prepared.check_status(fine)
    a=physical_horizontal_measures(initial.variables,ocean.sim.state.settings)
    b=physical_horizontal_measures(fine.variables,reference.simulation.state.settings)
    alignment=float(horizontal_alignment_residual(initial.variables,fine.variables,refinement=2,coord_degree=True,metres_per_degree=ocean.sim.state.settings.degtom))
    check('horizontal boundary faces align',alignment<1e-10,alignment)
    expected=np.asarray(jnp.repeat(jnp.repeat(initial.variables.ht[2:-2,2:-2],2,axis=0),2,axis=1))
    depth_error=float(np.max(abs(np.asarray(fine.variables.ht[2:-2,2:-2])-expected)))
    check('matching physical wet depths',depth_error<1e-9,depth_error)
    report['initial_native_inventory_difference']={}
    for name in ('temp','salt'):
        old=np.asarray(getattr(initial.variables,name)[2:-2,2:-2,:,initial.variables.tau])
        new=np.asarray(getattr(fine.variables,name)[2:-2,2:-2,:,fine.variables.tau])
        coarse_width=np.asarray(initial.variables.hfacT[2:-2,2:-2]*initial.variables.dzt)
        fine_width=np.asarray(fine.variables.hfacT[2:-2,2:-2]*fine.variables.dzt)
        before=float(np.sum(old*coarse_width*np.asarray(a['area_t'])[...,None]))
        after=float(np.sum(new*fine_width*np.asarray(b['area_t'])[...,None]))
        check('physical initial inventory '+name,abs(after-before)/max(abs(before),1)<1e-11,abs(after-before)/max(abs(before),1))
        native_before=float(np.sum(old*coarse_width*np.asarray(initial.variables.area_t[2:-2,2:-2])[...,None]))
        native_after=float(np.sum(new*fine_width*np.asarray(fine.variables.area_t[2:-2,2:-2])[...,None]))
        report['initial_native_inventory_difference'][name]=(native_after-native_before)/max(abs(native_before),1)
    report['phase']='native_endpoints';save()
    result=trajectory_error(ocean.prepared,initial,reference.prepared,fine,steps=30,refinement=2,parameters=parameters,fine_parameters=parameters,measure='physical')
    report['reference_result']={key:np.asarray(value).tolist()for key,value in result.items()}
    check('finite independently refined error',np.isfinite(result['error']),float(result['error']))
    check('physical projection geometry',float(result['projection_geometry_residual'])<1e-10,float(result['projection_geometry_residual']))
    check('physical projection inventories',float(result['remap_budget_residual'])<1e-11,float(result['remap_budget_residual']))
    report.update(status='passed',phase='complete',coarse_shape=list(initial.variables.maskT[2:-2,2:-2].shape),fine_shape=list(fine.variables.maskT[2:-2,2:-2].shape))
except Exception as error:
    import traceback
    report.update(status='error',error=dict(type=type(error).__name__,message=str(error)),traceback=traceback.format_exc());save();raise
save();print(dict(status=report['status'],seconds=report['seconds'],checks=report['checks']))
