"""Check positive learned diffusivity against a scalar flux-monotonicity condition."""
from pathlib import Path
import hashlib,json,math,time
import numpy as np
root=Path(__file__).parent;path=root/'closure-flux-slope.json';assert not path.exists();start=time.perf_counter()
source=Path('benchmarks/results/optimization-m2/seasonal-closure-resume/reference-target.npz')
with np.load(source) as data:a,b=map(float,data['fit'])
lo,hi=0.,2.
for _ in range(64):
 x=(lo+hi)/2
 if 2*x*math.tanh(x)<1:lo=x
 else:hi=x
critical=(lo+hi)/2;maximum=critical/math.cosh(critical)**2;limit=1/maximum
samples=[]
for x in (0.,.1,.2,.3,.4,.5,1.):
 learned=1e-5*math.exp(a+b*math.tanh(x))
 derivative=1e-5+learned*(1+b*x/math.cosh(x)**2)
 samples.append(dict(normalized_buoyancy_gradient=x,positive_total_diffusivity=1e-5+learned,scalar_flux_derivative=derivative))
record=dict(status='measured',seconds=time.perf_counter()-start,weights=[a,b],parent_snapshot=dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest()),scalar_flux='q(x) = [kappa_base + 1e-5 exp(a+b tanh(x))] x',samples=samples,positive_diffusivity_does_not_ensure_monotone_flux=any(r['scalar_flux_derivative']<0 for r in samples),sufficient_uniform_absolute_b_bound=limit,critical_x=critical,scope='Scalar buoyancy-gradient reduction with a locally linear equation of state. These are historical fitted weights, not proof of instability of the current restored discrete ocean. The positive baseline diffusivity weakens the necessary parameter restriction; |b| <= limit is sufficient, not necessary. No closure model or scientific target is changed.')
path.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps({k:record[k] for k in ('status','seconds','weights','positive_diffusivity_does_not_ensure_monotone_flux','sufficient_uniform_absolute_b_bound')}))
