"""Independent native-form reference conditioned on actual funded extra diffusivity."""
import numpy as np
from scipy.linalg import expm

def cn(old,k,h,d,dt,forcing=None):
 dtype=np.result_type(old,k,float);matrix=np.broadcast_to(np.eye(4),old.shape+(4,)).astype(dtype).copy()
 for i in range(3):
  c=.5*dt*k[...,i]/d[i];matrix[...,i,i]+=c/h[i];matrix[...,i,i+1]-=c/h[i];matrix[...,i+1,i+1]+=c/h[i+1];matrix[...,i+1,i]-=c/h[i+1]
 rhs=2*old-np.einsum('...ij,...j->...i',matrix,old)
 if forcing is not None:rhs[...,-1]+=dt*forcing/h[-1]
 return np.linalg.solve(matrix,rhs[...,None])[...,0]

def evaluate(a,b,settings,k,adv):
 dt=settings['dt_mom'];rho=settings['rho_0'];g=settings['grav'];t0=int(a['tau']);r=(slice(2,4),slice(2,4));h=a['dzt'];d=a['dzw'];width=d.copy();width[-1]/=2
 pre={n:a[n][r][:,:,:,t0]+dt*((1.5+settings['AB_eps'])*b['d'+n][r][:,:,:,t0]-(.5+settings['AB_eps'])*a['d'+n][r][:,:,:,int(a['taum1'])]) for n in ('temp','salt')}
 extra=b['research_background_kappa'][r];temp=cn(pre['temp'],k+extra,h,d,dt,a['forc_temp_surface'][r]);reference=pre['salt'][...,:1];salt=cn(pre['salt']-reference,k+extra,h,d,dt,a['forc_salt_surface'][r])+reference
 def stratification(t,s):
  n=g*(1.67e-4*np.diff(t,axis=-1)-.78e-3*np.diff(s,axis=-1))/d[:-1];return np.concatenate((n,n[...,-1:]),axis=-1)
 nmid=.5*(stratification(pre['temp'],pre['salt'])+stratification(temp,salt));rate=settings['c_k']*np.sqrt(2/nmid);gamma=settings['c_eps']*np.sqrt(nmid/2)
 ku=.5*(k+np.roll(k,-1,axis=0));uold=a['u'][r][:,:,:,t0];u=cn(uold,ku,h,d,dt);gradient=np.diff(.5*(uold+u),axis=-1)/d[:-1];diss=np.concatenate((ku[...,:3]*gradient**2,np.zeros((2,2,1),dtype=k.dtype)),axis=-1);production=.5*(diss+np.roll(diss,1,axis=0))
 q=np.zeros((16,16),dtype=k.dtype)
 for i in range(2):
  for j in range(2):
   base=(i*2+j)*4
   for level in range(3):
    c=settings['alpha_tke']*.5*(k[i,j,level]+k[i,j,level+1])/h[level+1];left,right=base+level,base+level+1;q[left,left]-=c/width[level];q[left,right]+=c/width[level];q[right,right]-=c/width[level+1];q[right,left]+=c/width[level+1]
 loss=(gamma+np.concatenate((rate[...,:3]*nmid[...,:3],np.zeros((2,2,1),dtype=k.dtype)),axis=-1)).ravel();transport=q+adv;matrix=transport-np.diag(loss)
 z=np.zeros((33,33),dtype=k.dtype);z[:16,:16]=matrix;z[:16,32]=production.ravel();z[16:32,:16]=np.eye(16)
 old=a['tke'][r][:,:,:,t0].ravel();value=expm(dt*z)@np.r_[old,np.zeros(16),1.];end=value[:16].reshape(2,2,4);mean=value[16:32].reshape(2,2,4)/dt
 return dict(temp=temp,salt=salt,pre=pre,nmid=nmid,rate=rate,gamma=gamma,u=u,production=production,transport=transport,matrix=matrix,loss=loss,end=end,mean=mean,target=rate*mean,extra=extra,old=old)
