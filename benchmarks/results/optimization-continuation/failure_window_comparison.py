from pathlib import Path
import json,hashlib,math
root=Path('benchmarks/results/optimization-continuation');path=root/'failure-window-comparison.json';assert not path.exists()
cp=root/'failure-window/products.json';gp=Path('benchmarks/results/optimization-m1/derivative-path/long-native-gpu.json');cpu=json.loads(cp.read_text());gpu=json.loads(gp.read_text());rows=[]
for c in cpu['measurements']:
 matches=[g for g in gpu['measurements'] if g['step']==c['step']]
 if not matches:continue
 g=matches[0];row=dict(day=c['step'],outputs={})
 for name in ('heat','amoc'):
  cd,gd=c[name+'_jvp'],g[name+'_jvp'];samples=[]
  for f in c['finite_differences']:
   other=next(x for x in g['finite_differences'] if x['epsilon']==f['epsilon'])
   samples.append(dict(epsilon=f['epsilon'],cpu=f[name],gpu=other[name],cpu_matches_ad=math.isclose(f[name],cd,rel_tol=2e-3,abs_tol=1e-8),gpu_matches_ad=math.isclose(other[name],gd,rel_tol=2e-3,abs_tol=1e-8),cross_device_derivative_difference=abs(f[name]-other[name])))
  row['outputs'][name]=dict(cpu_ad=cd,gpu_ad=gd,ad_relative_difference=abs(cd-gd)/max(abs(cd),1e-30),primal_absolute_difference=abs(c[name+'_value']-g[name+'_value']),differences=samples)
 rows.append(row)
report=dict(status='measured',parents=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (cp,gp)],scope='Historical GPU source and current CPU source are distinct and identified. Full-cell arithmetic changes and device arithmetic can both contribute; this is not an isolated hardware experiment or a ten-year acceptance.',measurements=rows,interpretation='At day 1080, CPU heat and AMOC each match at least two tested differences; historical GPU AMOC matches only one. Their AD products agree much more closely than the small-epsilon differences. The sparse historical loss is not a device-independent causal bracket. The retained CPU restart states support local error-transport tests without another 960-day prefix.')
path.write_text(json.dumps(report,indent=2)+'\n');print(rows[-1])
