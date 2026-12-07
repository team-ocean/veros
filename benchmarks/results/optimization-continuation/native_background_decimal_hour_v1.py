"""Independent high-precision hour response for the native V6 tile equations."""
import ast,hashlib,json,time,traceback
from decimal import Decimal as D,localcontext
from pathlib import Path
import numpy as np
from native_background_decimal_column_v1 import step
B=Path(__file__).resolve().parent;SP=B/'native-background-decimal-hour-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'native-background-decimal-hour-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();result=dict(status='running',stage='admission',reduced_steps=0,native_steps=0,AD_calls=0,responses=[],FD=[])
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item;return Path(item['path'])
def load(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():
 result['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n')
nodes=[n for n in ast.parse(checked(S['decimal_helper']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('dec','multiply','exponential')];assert len(nodes)==3;exec(compile(ast.Module(body=nodes,type_ignores=[]),'frozen-decimal','exec'))
def incoming(a):
 t=int(a['tau']);x={n:list(map(dec,a[n][2,2,:,t])) for n in ('temp','salt','u','v','tke','Nsqr')};x['background']=list(map(dec,a['research_background_energy'][2,2]));return x

def features(x):
 with localcontext() as context:
  context.prec=80;dt=settings['dt'];reference=[list(map(dec,normal['energy'][i,j])) for i in range(2) for j in range(2)];coefficient=[list(map(dec,normal['coefficient'][i,j])) for i in range(2) for j in range(2)];imported=[sum((x['q'][i][j]*x['mean'][j] for j in range(4)),D(0)) for i in range(4)]
  blocks=[x['temp']*4,[(v-35) for v in x['salt']]*4,[v/D('1e-6') for v in x['tke']]*4,[v/r for col in coefficient for v,r in zip(x['total'][:3],col[:3])],x['u']*4,x['v']*4]
  for values in (x['production'],[a*b for a,b in zip(x['total'],x['nmid'])],[a*b for a,b in zip(x['gamma'],x['mean'])],imported):blocks.append([dt*v/r for col in reference for v,r in zip(values,col)])
  blocks.extend([[v/dec(normal['background']) for v in x['background']]*4,[v/D('2e-5') for v in x['extra'][:3]]*4,[dt*a*b/dec(normal['background']) for a,b in zip(x['extra'],x['nmid'])]*4,[x['factor']]*4])
  boundary=-settings['grav']*dec(raw['settings']['rho_0'])*settings['betaT']*dec(initial['zt'][-1])*settings['surface_flux'];blocks.append([boundary/dec(v) for v in normal['boundary'].flat]);out=[v for block in blocks for v in block];assert len(out)==208;return out

try:
 preflight=json.loads(checked(S['preflight']).read_text());assert preflight['status']=='verified';checked(S['column_helper'])
 proof=json.loads(checked(preflight['hour_verification']).read_text());raw=json.loads(checked(proof['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());physics=json.loads(checked(primary['physics_verification']).read_text());physics=json.loads(checked(physics['parent']).read_text());canonical=[json.loads(x) for x in checked(physics['levels'][0]['journal']).read_text().splitlines()]
 settings={n:D(v) for n,v in preflight['settings'].items()};initial=load(raw['initial']);geometry=(list(map(dec,initial['dzt'])),list(map(dec,initial['dzw'])));normal=load(raw['normalization']);products=load(raw['native_products']);jacobian=products['jacobian'];result.update(producer=ref(__file__),specification=ref(SP),preflight=S['preflight']);save()
 requests=[dict(tag='baseline-50',digits=50,initial=raw['initial'],epsilon=0.,sign=0)]
 for digits,scales in ((50,(.001,.0003)),(70,(.0003,))):
  for epsilon in scales:
   sample=next(r for r in raw['FD'] if r['control']==3 and r['epsilon']==epsilon)
   requests.extend(dict(tag=f'{digits}-{epsilon}-{r["sign"]}',digits=digits,initial=r['initial'],epsilon=epsilon,sign=r['sign']) for r in sample['responses'])
 feature_sets={};baseline_max={n:0. for n in ('temp','salt','u','v','tke','Nsqr','background')};maximum_root=D(0)
 for request in requests:
  result['stage']=request['tag'];save();a=load(request['initial']);state=incoming(a);path=OUT/(request['tag']+'.jsonl')
  for name in ('temp','salt','u','v','tke','Nsqr'):assert np.all(a[name][2:4,2:4,:,int(a['tau'])]==a[name][2,2,:,int(a['tau'])])
  with path.open('x') as journal:
   for clock in range(256):
    state=step(state,geometry,settings,exponential,request['digits']);result['reduced_steps']+=1;assert result['reduced_steps']<=1792;maximum_root=max(maximum_root,state['root_residual'])
    journal.write(json.dumps(dict(step=clock+1,state=state),default=str)+'\n')
    if request['sign']==0:
     native=load(canonical[clock]['endpoint']);t=int(native['tau'])
     for name in baseline_max:
      expected=native[name][2,2,:,t] if name!='background' else native['research_background_energy'][2,2];actual=np.array(state[name],dtype=float);ratio=np.max(abs(actual-expected)/(1e-16+1e-11*abs(expected)));baseline_max[name]=max(baseline_max[name],float(ratio))
    if (clock+1)%32==0:journal.flush();save()
  values=features(state);feature_sets[(request['digits'],request['epsilon'],request['sign'])]=values
  result['responses'].append(dict(**request,journal=ref(path),features=[str(v) for v in values]));save()
 for digits,epsilon in ((50,.001),(50,.0003),(70,.0003)):
  plus=feature_sets[(digits,epsilon,1)];minus=feature_sets[(digits,epsilon,-1)]
  with localcontext() as context:
   context.prec=80;fd=np.array([float((a-b)/(2*dec(epsilon))) for a,b in zip(plus,minus)])
  errors=[float(np.linalg.norm(fd[lo:hi]-jacobian[lo:hi,3])) for _,lo,hi in primary['feature_groups']];norms=[float(np.linalg.norm(jacobian[lo:hi,3])) for _,lo,hi in primary['feature_groups']];passed=[e<=1e-8+.002*n for e,n in zip(errors,norms)]
  result['FD'].append(dict(digits=digits,epsilon=epsilon,derivative=fd.tolist(),errors=errors,norms=norms,groups_pass=passed))
 first=next(r for r in result['FD'] if r['digits']==50 and r['epsilon']==.0003);second=next(r for r in result['FD'] if r['digits']==70);difference=np.array(first['derivative'])-second['derivative'];precision_errors=[float(np.linalg.norm(difference[lo:hi])) for _,lo,hi in primary['feature_groups']];precision_pass=[e<=.1*(1e-8+.002*n) for e,n in zip(precision_errors,first['norms'])]
 assert result['reduced_steps']==1792
 result.update(status='measured',stage='complete',baseline_maximum_error_over_local_primal_budget=baseline_max,maximum_root_residual=str(maximum_root),precision_50_70_derivative_errors=precision_errors,precision_50_70_pass=precision_pass,highprecision_groups_all_pass=all(all(r['groups_pass']) for r in result['FD']),original_native_gate_passes=False,scope='Independent homogeneous coupled column precision experiment. Same original twoFDscales, fourcontrol original Jacobian backgroundcolumn, all208terminal features.50digit baseline+4FDhours and70digit smaller-scale pair. Original native64bit gate remains failed regardless of this diagnostic. No new native or libraryADcalls;1792reduced steps.',decision='If original-scale independent highprecision differences match native tangents and converge with precision, support native ordinary-difference precision contamination. Otherwise the underlying derivative/coupled model remains unresolved. No operational native gate promotion.')
except Exception as e:result.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
save();print(json.dumps({k:result.get(k) for k in ('status','stage','seconds','reduced_steps','error')}))
if result['status']!='measured':raise SystemExit(1)
