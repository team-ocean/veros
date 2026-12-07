"""Frozen Redi/GM generator audit; partial scaling is a diagnostic candidate only."""
from pathlib import Path
import hashlib,time
from copy import copy,deepcopy
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax,jax.numpy as jnp,numpy as np
from scipy.linalg import eigvalsh
from benchmarks.ad_demos.bathymetry import make_simulation
from veros.core.isoneutral.isoneutral import isoneutral_diffusion_pre
from veros.core.isoneutral.diffusion import _calc_tracer_fluxes,_calc_explicit_part
from veros.core.numerics import calc_initial_conditions_kernel
from veros.core.utilities import enforce_boundaries
from veros.routines import tracing_context
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
root=Path('benchmarks/results/optimization-continuation');path=root/'neutral-quadrature-operator.json';start=time.perf_counter()
config=dict(setup='adjusted_basin',physics='fixed',device='cpu',purpose='frozen neutral operator candidate')
report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),operators=[])
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save()
sim=make_simulation(partial_cells=False,wind=0,enable_neutral_diffusion=True,enable_skew_diffusion=True,enable_conserve_energy=False,enable_neutral_nonstable_zero_slope=True,K_iso_0=500,K_iso_steep=0,K_gm_0=500,eq_of_state_type=1)
state,settings=sim.state,sim.state.settings
with state.variables.unlock():
 vs=state.variables;pattern=jnp.sin(jnp.arange(settings.nx)[:,None]+jnp.arange(settings.ny)[None,:])
 vs.temp=vs.temp.at[2:-2,2:-2].add(0.002*pattern[...,None,None]);vs.temp=enforce_boundaries(vs.temp,False)
 vs.update(calc_initial_conditions_kernel(state));vs.K_iso=jnp.full_like(vs.K_iso,500);vs.K_gm=jnp.full_like(vs.K_gm,500);vs.update(isoneutral_diffusion_pre(state))
volume=np.asarray(vs.area_t[2:-2,2:-2,None]*vs.dzt*vs.maskT[2:-2,2:-2]);shape=volume.shape;n=volume.size
fraction=jnp.asarray(vs.maskT,dtype=vs.temp.dtype).at[2:-2,2:-2,0].set(0.1+0.8*(1+jnp.sin(jnp.arange(settings.nx)[:,None]+2*jnp.arange(settings.ny)[None,:]))/2)
east=jnp.zeros_like(fraction).at[:-1].set(jnp.minimum(fraction[:-1],fraction[1:]))
north=jnp.zeros_like(fraction).at[:,:-1].set(jnp.minimum(fraction[:,:-1],fraction[:,1:]))

# Construct a local candidate state without changing the setup's compatibility guards.
from veros.state import VerosVariables
meta=deepcopy(vs.__metadata__)
for name in ('hfacT','hfacU','hfacV'):meta[name].active=True
local=copy(state);local._settings=copy(state.settings)
with local.settings.unlock():local.settings.enable_partial_cells=True
local._variables=VerosVariables(meta,vs.__dimensions__)
with local.variables.unlock():local.variables.update(dict(vs.items()))
pre_source=Path('veros/core/isoneutral/isoneutral.py').read_text()
pre_source=pre_source[pre_source.index('@veros_kernel\ndef isoneutral_diffusion_pre'):pre_source.index('@veros_kernel\ndef isoneutral_diag_streamfunction_kernel')]
pre_source=pre_source.replace('def isoneutral_diffusion_pre(', 'def candidate_pre(')
pre_source=pre_source.replace('* vs.maskW[2:-2, 2:-2, :-1]\n', '* vs.maskW[2:-2, 2:-2, :-1]\n                * vs.hfacU[1 + ip : -3 + ip, 2:-2, kr : -1 + kr or None]\n',1)
pos=pre_source.index('sumy = (')
pre_source=pre_source[:pos]+pre_source[pos:].replace('* vs.maskW[2:-2, 2:-2, :-1]\n','* vs.maskW[2:-2, 2:-2, :-1]\n                * vs.hfacV[2:-2, 1 + jp : -3 + jp, kr : -1 + kr or None]\n',1)
from veros.core.isoneutral import isoneutral as neutral_module
namespace=dict(vars(neutral_module));exec(pre_source,namespace);candidate_pre=namespace['candidate_pre']

for iso in (True,False):
 for partial in (False,True):
  active=local
  with active.variables.unlock():
   active.variables.hfacT=fraction if partial else vs.maskT.astype(fraction.dtype)
   active.variables.hfacU=east if partial else vs.maskU.astype(fraction.dtype)
   active.variables.hfacV=north if partial else vs.maskV.astype(fraction.dtype)
   active.variables.update(candidate_pre(active))
   for axis,name,fac in [('x','Ai_bx',active.variables.hfacU),('y','Ai_by',active.variables.hfacV)]:
    slopes=getattr(active.variables,name)
    for index in range(2):
     for kr in range(2):
      weight=fac[1+index:-3+index,2:-2,kr:-1+kr or None] if axis=='x' else fac[2:-2,1+index:-3+index,kr:-1+kr or None]
      slopes=slopes.at[2:-2,2:-2,:-1,index,kr].multiply(weight)
    setattr(active.variables,name,slopes)
  def apply(vector):
   tracer=jnp.zeros_like(vs.maskT,dtype=vs.temp.dtype).at[2:-2,2:-2].set(vector.reshape(shape));tracer=jnp.broadcast_to(tracer[...,None],vs.temp.shape)
   with tracing_context():
    fe,fn,ft=_calc_tracer_fluxes(active,tracer,vs.K_iso if iso else jnp.zeros_like(vs.K_iso),jnp.zeros_like(vs.K_gm) if iso else vs.K_gm,iso=iso)
    if iso:
     ft=ft.at[:,:,:-1].add(active.variables.K_33[:,:,:-1]*(tracer[:,:,1:,vs.tau]-tracer[:,:,:-1,vs.tau])/vs.dzw[None,None,:-1]*vs.maskW[:,:,:-1])
    if partial:fe,fn=fe*east,fn*north
    tendency=_calc_explicit_part(active,fe,fn,ft)
   if partial:tendency=tendency/jnp.where(vs.maskT,fraction,1)
   return tendency[2:-2,2:-2].reshape(-1)
  begin=time.perf_counter();matrix=np.asarray(jax.jit(jax.vmap(apply))(jnp.eye(n))).T
  weights=volume.reshape(-1)*(np.asarray(fraction[2:-2,2:-2]).reshape(-1) if partial else 1)
  scaled=np.sqrt(weights)[:,None]*matrix/np.sqrt(weights)[None,:]
  symmetric=0.5*(scaled+scaled.T);norm=np.linalg.norm(scaled)
  row=dict(iso=iso,partial_candidate=partial,coordinates=n,seconds=time.perf_counter()-begin,
           conservation_relative_residual=float(np.linalg.norm(weights@matrix)/max(np.linalg.norm(weights)*np.linalg.norm(matrix),1e-30)),
           skew_symmetry_relative_defect=float(np.linalg.norm(scaled+scaled.T)/max(norm,1e-30)),
           symmetry_relative_defect=float(np.linalg.norm(scaled-scaled.T)/max(norm,1e-30)),
           largest_variance_production_eigenvalue=float(eigvalsh(symmetric,subset_by_index=[n-1,n-1])[0]))
  report['operators'].append(row);save();print(row,flush=True)
report['scope']='Frozen operator with paired quadrature occupancy in vertical cross and diagonal terms as well as horizontal faces and cell volumes. Original full-cell geometry retained as parity control; no production setting guard changed.'
report['status']='measured';save()
