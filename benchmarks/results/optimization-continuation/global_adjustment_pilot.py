from pathlib import Path
import hashlib,time
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from veros.core.numerics import calc_initial_conditions_kernel
from veros.routines import tracing_context
root=Path('benchmarks/results/optimization-continuation');path=root/'global-adjustment-pilot.json'
config=dict(setup='global_4deg',physics='default',mode='study',steps=3600,spinup_steps=0,neutral_policy='nonstable',ram_checkpoints=4,disk_checkpoints=0,device='cpu')
start=time.perf_counter();report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),runs=[])
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save();ocean=ResearchOcean(config,CASES['sensitivity_trajectory'])
_,parameters=ocean.controls(jnp.zeros(16));snapshot=Path('benchmarks/results/optimization-m1/derivative-path/native-gpu-state-3600-base.npz')
with np.load(snapshot) as data:
 initial=ocean.prepared.replace_variables(ocean.initial,**{n:jnp.asarray(data[n]) for n in ocean.initial.variables.fields()})._replace(failure_code=jnp.asarray(data['failure_code']),failed_iteration=jnp.asarray(data['failed_iteration']))
 parameters={n:jnp.asarray(data['parameter_'+n]) if 'parameter_'+n in data else v for n,v in parameters.items()}
report['starting_snapshot']=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
volume=ocean.volume(initial);pattern=ocean.patterns[0,...,None]*jnp.exp(initial.variables.zt/300)*initial.variables.maskT[2:-2,2:-2]
pattern-=jnp.sum(pattern*volume)/jnp.sum(volume)*initial.variables.maskT[2:-2,2:-2]
for shift in (0.0,0.2):
 carry=ocean.prepared.replace_variables(initial,temp=initial.variables.temp.at[2:-2,2:-2].add(shift*pattern[...,None]))
 with tracing_context():
  state=ocean.prepared._make_state(carry.variables,parameters)
  with state.variables.unlock():state.variables.update(calc_initial_conditions_kernel(state))
  carry=carry._replace(variables=state.variables)
 row=dict(initial_temperature_shift=shift,monthly=[],annual=[]);report['runs'].append(row);save()
 for day in range(1,3601):
  carry,_=ocean.prepared.step(carry,parameters=parameters)
  if day%30:continue
  ocean.prepared.check_status(carry);values=np.asarray(ocean.observe(carry));row['monthly'].append(dict(day=day,heat=float(values[ocean.heat_index]),amoc=float(values[ocean.amoc_index])))
  if day%360==0:
   year=dict(year=day//360,**{name:float(np.mean([s[name] for s in row['monthly'][-12:]])) for name in ('heat','amoc')});row['annual'].append(year);save();print(shift,year,flush=True)
 row['phase_matched_last_year_drift']={name:row['monthly'][-1][name]-row['monthly'][-13][name] for name in ('heat','amoc')}
 save()
report['scope']='Forward continuation and changed-start adjustment after the saved native ten-year response. Does not establish stationarity, an invariant measure, or statistical derivative validity.'
report['final_start_dependence']={name:report['runs'][1]['annual'][-1][name]-report['runs'][0]['annual'][-1][name] for name in ('heat','amoc')}
report['status']='measured';save()
