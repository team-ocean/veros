"""High-precision homogeneous column for the frozen V6 equations."""
from decimal import Decimal as D,localcontext


def solve(a,b):
 a=[r[:] for r in a];b=b[:];n=len(b)
 for i in range(n):
  assert a[i][i]!=0
  for j in range(i+1,n):
   f=a[j][i]/a[i][i]
   for k in range(i+1,n):a[j][k]-=f*a[i][k]
   b[j]-=f*b[i]
 x=[D(0)]*n
 for i in range(n-1,-1,-1):x[i]=(b[i]-sum((a[i][j]*x[j] for j in range(i+1,n)),D(0)))/a[i][i]
 return x


def cn(old,k,h,d,dt,flux=0):
 m=[[D(i==j) for j in range(4)] for i in range(4)]
 for i in range(3):
  c=dt*k[i]/(2*d[i]);m[i][i]+=c/h[i];m[i][i+1]-=c/h[i];m[i+1][i]-=c/h[i+1];m[i+1][i+1]+=c/h[i+1]
 rhs=[2*old[i]-sum((m[i][j]*old[j] for j in range(4)),D(0)) for i in range(4)];rhs[-1]+=dt*flux/h[-1]
 return solve(m,rhs)


def step(state,geometry,settings,exponential,digits):
 with localcontext() as context:
  context.prec=digits;h,d=geometry;dt=settings['dt'];width=d[:];width[-1]/=2
  temp,salt,u,v,e,n,bg=(state[name] for name in ('temp','salt','u','v','tke','Nsqr','background'))
  def tracer(k):
   t=cn(temp,k,h,d,dt,settings['surface_flux']);s=cn(salt,k,h,d,dt);nn=[settings['grav']*(settings['betaT']*(t[i+1]-t[i])-settings['betaS']*(s[i+1]-s[i]))/d[i] for i in range(3)];nn.append(nn[-1]);return t,s,nn
  def background(k):
   def trial(f):
    extra=[D('2e-5')*f]*3+[D(0)];total=[a+b for a,b in zip(k,extra)];t,s,nn=tracer(total);work=[dt*x*(a+b)/2 for x,a,b in zip(extra,n,nn)];return work,total,extra,t,s,nn
   ample=trial(D(1))
   if max(x-y for x,y in zip(ample[0][:3],bg[:3]))<=0:f=D(1)
   elif any(bg[i]==0 for i in range(3)):f=D(0)
   else:
    lo,hi=D(0),D(1)
    for _ in range(48):
     mid=(lo+hi)/2
     if max(x-y for x,y in zip(trial(mid)[0][:3],bg[:3]))<=0:lo=mid
     else:hi=mid
    f=lo
   return f,trial(f)
  def moments(k,production,loss):
   q=[[D(0) for _ in range(4)] for _ in range(4)]
   for i in range(3):
    c=settings['alpha']*(k[i]+k[i+1])/(2*h[i+1]);q[i][i]-=c/width[i];q[i][i+1]+=c/width[i];q[i+1][i]+=c/width[i+1];q[i+1][i+1]-=c/width[i+1]
   g=[[q[i][j]-(loss[i] if i==j else 0) for j in range(4)] for i in range(4)]
   augmented=[[D(0) for _ in range(5)] for _ in range(5)]
   for i in range(4):
    for j in range(4):augmented[i][j]=dt*g[i][j]
    augmented[i][4]=dt*production[i]
   p=exponential(augmented,digits);end=[sum((p[i][j]*e[j] for j in range(4)),p[i][4]) for i in range(4)]
   mean=solve(g,[(end[i]-e[i])/dt-production[i] for i in range(4)])
   return end,mean,q
  def trial(k):
   f,(work,total,extra,t,s,nn)=background(k);un=cn(u,k,h,d,dt);vn=cn(v,k,h,d,dt)
   nm=[(a+b)/2 for a,b in zip(n,nn)];a=[settings['c_k']*(2/x).sqrt() for x in nm];gamma=[settings['c_eps']*(x/2).sqrt() for x in nm];loss=[x+(y*z if i<3 else 0) for i,(x,y,z) in enumerate(zip(gamma,a,nm))]
   um=[(a+b)/2 for a,b in zip(u,un)];vm=[(a+b)/2 for a,b in zip(v,vn)];prod=[k[i]*(((um[i+1]-um[i])/d[i])**2+((vm[i+1]-vm[i])/d[i])**2) for i in range(3)]+[D(0)]
   end,mean,q=moments(k,prod,loss);target=[x*y for x,y in zip(a,mean)]
   return target,dict(temp=t,salt=s,u=un,v=vn,tke=end,Nsqr=nn,background=[x-y for x,y in zip(bg,work)],kappa=k,total=total,extra=extra,factor=f,production=prod,mean=mean,gamma=gamma,nmid=nm,q=q)
  k=[settings['c_k']*(2/x).sqrt()*y for x,y in zip(n,e)]
  for _ in range(32):k=trial(k)[0]
  target,out=trial(k);out['root_residual']=max(abs(x-y)/max(abs(x),abs(y),D('1e-80')) for x,y in zip(k,target))
  assert out['root_residual']<D('1e-20');assert min(out['tke'])>=0 and min(out['background'])>=0
  return out
