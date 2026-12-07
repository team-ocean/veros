"""Combine independent full-moment forward sweeps with native AD products."""
from pathlib import Path
import hashlib,json
root=Path('benchmarks/results/optimization-continuation/periodic-moments')
path=root/'verification.json';assert not path.exists()
parents={name:root/(name+'.json') for name in ('root','variance-retry','event-retry','forward')}
data={name:json.loads(p.read_text()) for name,p in parents.items()}
assert all(d['status']=='passed' for d in data.values())
assert all(d['provenance']['source_sha256']==data['root']['provenance']['source_sha256'] for d in data.values())
mean_path=Path('benchmarks/results/optimization-continuation/statistics-native.json');mean=json.loads(mean_path.read_text())
ad=[next(c['detail']['actual'] for c in mean['checks'] if c['name']=='statistical forward/reverse derivative'),data['variance-retry']['metrics']['directional_derivative'],data['event-retry']['metrics']['directional_derivative']]
checks=[]
for d in data['forward']['metrics']['differences']:
 for objective in d['scalar_objectives']:
  row=objective['row'];value=objective['mean'];se=objective['standard_error']
  checks.append(dict(name=f"independent derivative row {row} epsilon {d['epsilon']}",passed=bool(abs(value)>3*se+1e-8 and abs(value-ad[row])<=3*se+.02*abs(value)),detail=dict(ad=ad[row],independent=value,standard_error=se,epsilon=d['epsilon'])))
report=dict(status='passed' if all(c['passed'] for c in checks) else 'failed',checks=checks,parents={n:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for n,p in parents.items()},mean_parent=dict(path=str(mean_path),sha256=hashlib.sha256(mean_path.read_bytes()).hexdigest(),scope='Historical mean product, checked here against the new independent forward sweep. Source differs in remapping, bathymetry transforms, and triage; not a freshly computed AD mean.'),source_sha256=data['root']['provenance']['source_sha256'],scope='Native basin scalar mean/variance/event heat-plus-AMOC directional derivatives at controls (2,4,6), independently audited with original forward burn-in, windows, seed and confidence gates. Not all task combinations or a global-ocean acceptance.')
path.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],checks)
