"""Saved-data constitutive and instantaneous column Jacobians without time integration."""
from pathlib import Path
import time,json,hashlib
try:
 import mpi4py
 mpi4py.rc.initialize=False
except ImportError:pass
from veros import runtime_settings
runtime_settings.mpi_comm=None;runtime_settings.backend='numpy';runtime_settings.loglevel='warning'
import numpy as np
from veros.core.density.gsw import gsw_rho
root=Path(__file__).parent;destination=root/'closure-column-jacobian.json';assert not destination.exists();started=time.perf_counter()
parent=Path('benchmarks/results/optimization-m2/seasonal-closure-resume/reference.json');prior=json.loads(parent.read_text());metadata=prior['metrics']['refined_reference']
def ref(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
snapshot=Path(prior['target_snapshot']['path']);assert ref(snapshot)['sha256']==prior['target_snapshot']['sha256']
with np.load(snapshot) as data:a,b=map(float,data['fit'])
dataset=Path(metadata['dataset']);assert ref(dataset)['sha256']==metadata['sha256']
with np.load(dataset) as data:arrays={k:data[k] for k in data.files}
fine_z=arrays['fine_zt'];z=fine_z.reshape(4,2).mean(axis=1);dz=np.diff(z)
assert np.allclose(dz,500,rtol=0,atol=1e-12)
press=abs(z[:-1]);base=1e-5;rho0=1024.;gravity=9.81;restore=1/(10*86400)
def coefficients(q):
 t,s=q[:,0],q[:,1]
 ns=-gravity/rho0/500*(gsw_rho(s[:,1:],t[:,1:],press)-gsw_rho(s[:,:-1],t[:,:-1],press))
 x=ns/1e-5;added=1e-5*np.exp(a+b*np.tanh(x));total=base+added
 return ns,total,base+added*(1+b*x/np.cosh(x)**2)
def tendency(q):
 ns,k,_=coefficients(q)
 flux=np.zeros_like(q);flux[:,:,:-1]=k[:,None,:]*np.diff(q,axis=2)/500
 return (flux-np.concatenate((np.zeros_like(flux[:,:,:1]),flux[:,:,:-1]),axis=2))/500
records=[]
for subset in ('train','heldout'):
 original=arrays[subset+'_tracers'];q=original.transpose(0,2,3,1,4).reshape(-1,2,4)
 ns,k,effective=coefficients(q)
 jacobians=[]
 for step in (1e-3,1e-4,1e-5):
  columns=[]
  for index in range(8):
   delta=np.zeros((2,4));delta.flat[index]=step
   columns.append(((tendency(q+delta)-tendency(q-delta))/(2*step)).reshape(-1,8))
  jacobians.append(np.stack(columns,axis=2))
 eigenvalues=np.linalg.eigvals(jacobians[1]);leading=eigenvalues.real.max(axis=1)
 scale=max(np.max(abs(jacobians[1])),1e-30)
 convergence=[float(np.max(abs(j-jacobians[1]))/scale) for j in (jacobians[0],jacobians[2])]
 records.append(dict(subset=subset,columns=len(q),minimum_Nsqr=float(ns.min()),maximum_Nsqr=float(ns.max()),minimum_positive_diffusivity=float(k.min()),maximum_positive_diffusivity=float(k.max()),minimum_scalar_effective_diffusivity=float(effective.min()),nonmonotone_face_fraction=float(np.mean(effective<0)),largest_instantaneous_column_eigenvalue=float(leading.max()),positive_column_fraction=float(np.mean(leading>1e-10)),largest_after_linear_restoring=float(leading.max()-restore),finite_difference_steps=[1e-3,1e-4,1e-5],jacobian_relative_comparisons=convergence))
record=dict(status='measured',seconds=time.perf_counter()-started,parent_report=ref(parent),weights_snapshot=ref(snapshot),dataset=ref(dataset),equation_of_state_source=ref(Path('veros/core/density/gsw.py')),weights=[a,b],records=records,ordinary_timesteps=0,scope='Native nonlinear-EOS, shared vertical tracer-flux Jacobian on saved training/withheld columns. Coarse uniform 500-m grid, native baseline plus historical fitted law, zero boundary flux. Scalar effective diffusivity is a buoyancy-gradient reduction. Column spectra exclude advection, momentum and pressure coupling; subtracting the stated linear restoring is a column diagnostic, not a full ocean stability certificate.')
destination.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))
