"""Compiled float64 native-history event moments for a prepared positive column."""
import jax
import jax.numpy as jnp
def propagate(A,b,E,t):
    I=jnp.eye(E.shape[0],dtype=A.dtype);norm=jnp.max(jnp.sum(jnp.abs(A),axis=1))*jnp.abs(t);scale=jnp.maximum(0,jnp.ceil(jnp.log2(jnp.maximum(norm/.25,1))).astype(jnp.int32));step=t/jnp.exp2(scale.astype(A.dtype));X=A*step
    def condition(c):return (c[0]<39)&~c[5]
    def body(c):
        k,term,P,C,D,done=c;k=k+1;term=term@X/k;return k,term,P+term,C+term/(k+1),D+term/((k+1)*(k+2)),jnp.max(jnp.abs(term))<jnp.finfo(A.dtype).eps/100
    k,term,P,C,D,done=jax.lax.while_loop(condition,body,(jnp.int32(0),I,I,I,I/2,jnp.bool_(False)));C=C*step;D=D*step*step
    def double(_,c):
        P,C,D=c;return P@P,C+P@C,2*D+C@C
    P,C,D=jax.lax.fori_loop(0,scale,double,(P,C,D));return P@E+C@b,C@E+D@b,done
def event_moments(N,Q,M,bg,fraction,ratio,energy,previous,h,eke_rate,total,ck,ce,mxl_min,mu_floor,mu_max):
    n=N.shape[0];max_segments=4*n+1;dtype=N.dtype;epsilon=jnp.asarray(1e-12,dtype=dtype);a=ck*jnp.sqrt(2/N);gamma=ce*jnp.sqrt(N/2);pmin=jnp.where(previous>0,jnp.clip(6.6*N*epsilon/jnp.where(previous>0,previous,1),1,10),10);middle=previous/(6.6*N);lower=jnp.where(pmin<10,pmin*middle/a,jnp.inf);upper=jnp.where(pmin<10,10*middle/a,jnp.inf);heatcross=jnp.where(pmin<10,jnp.where(bg<=middle,pmin,10)*bg/a,10*bg/a);heatcross=heatcross.at[-1].set(jnp.inf);bounds=jnp.stack((mu_floor/a,lower,upper,heatcross),axis=1);pending=jnp.isfinite(bounds)&(bounds<energy[:,None]);eligible=jnp.all(energy>0)&jnp.all(previous>=0)&jnp.all(6.6*N/epsilon>=10)&(jnp.max(jnp.sqrt(2*energy/N))<jnp.min(h))&(jnp.max(a*energy)<mu_max);status=jnp.where(eligible,0,1).astype(jnp.int32);means=jnp.zeros((4,n),dtype=dtype);times=jnp.zeros(max_segments+1,dtype=dtype);path=jnp.zeros((max_segments+1,n),dtype=dtype).at[0].set(energy);events=jnp.zeros((max_segments,n),dtype=dtype);durations=jnp.zeros(max_segments,dtype=dtype);Prtrace=jnp.zeros((max_segments,n),dtype=dtype)
    def coefficients(probe):
        raw=a*probe;Ri=N/jnp.maximum(previous/jnp.maximum(epsilon,raw),epsilon);Pr=jnp.clip(6.6*Ri,1,10);intermediate=(Pr>1)&(Pr<10)&(raw>epsilon)&(previous/jnp.maximum(epsilon,raw)>epsilon);ts=jnp.where(intermediate,0,a/Pr);tc=jnp.where(intermediate,previous/(6.6*N),0);below=ts*probe+tc<bg;ks=jnp.where(below,(1-fraction)*ts,ts);kc=jnp.where(below,fraction*bg+(1-fraction)*tc,tc);ks=ks.at[-1].set(0);kc=kc.at[-1].set(0);active=raw>mu_floor;return jnp.where(active,a,0),jnp.where(active,0,mu_floor),ks,kc,Pr
    def condition(c):return (c[0]<max_segments)&~c[6]&(c[5]==0)
    def body(c):
        i,elapsed,E,means,pending,status,finished,times,path,events,durations,Prtrace=c;low=jnp.max(jnp.where(pending,bounds,0),axis=1);high=jnp.min(jnp.where(~pending,bounds,jnp.inf),axis=1);probe=jnp.where(jnp.isfinite(high),(low+high)/2,jnp.maximum(2*low,E));ms,mc,ks,kc,Pr=coefficients(probe);A=Q+jnp.diag(M*ms-ratio*N*ks-gamma);b=M*mc+eke_rate-ratio*N*kc;monotone=jnp.all(A@E+b<=0);remaining=total-elapsed;end,integral,series_ok=propagate(A,b,E,remaining)
        def gap(point):
            safe=jnp.where(jnp.isfinite(bounds),bounds,1);return jnp.min(jnp.where(pending,(point[:,None]-safe)/safe,jnp.inf))
        crossing=jnp.any(pending)&(gap(end)<0)
        def locate(_):
            def bc(q):
                lo,hi,k,good=q;mid=(lo+hi)/2;return (k<80)&(mid!=lo)&(mid!=hi)
            def bb(q):
                lo,hi,k,good=q;mid=(lo+hi)/2;point,unused,ok=propagate(A,b,E,mid);left=gap(point)>=0;return jnp.where(left,mid,lo),jnp.where(left,hi,mid),k+1,good&ok
            lo,hi,k,good=jax.lax.while_loop(bc,bb,(jnp.zeros((),dtype=dtype),remaining,jnp.int32(0),jnp.bool_(True)));duration=(lo+hi)/2;new,integ,ok=propagate(A,b,E,duration);return duration,new,integ,good&ok
        duration,end,integral,event_ok=jax.lax.cond(crossing,locate,lambda _:(remaining,end,integral,jnp.bool_(True)),operand=None);remove=pending&(end[:,None]<=bounds*(1+128*jnp.finfo(dtype).eps));new_pending=jnp.where(crossing,pending&~remove,pending);event=jnp.min(jnp.where(remove,bounds,jnp.inf),axis=1);event=jnp.where(crossing&jnp.isfinite(event),event,0);progress=~crossing|jnp.any(remove);status=jnp.where(~monotone,2,jnp.where(~(series_ok&event_ok),3,jnp.where(jnp.any(end<0),4,jnp.where(~progress,5,status))));means=means+jnp.stack((integral,ms*integral+mc*duration,ks*integral+kc*duration,gamma*integral));elapsed=elapsed+duration;times=times.at[i+1].set(elapsed);path=path.at[i+1].set(end);events=events.at[i].set(event);durations=durations.at[i].set(duration);Prtrace=Prtrace.at[i].set(Pr);return i+1,elapsed,end,means,new_pending,status,~crossing,times,path,events,durations,Prtrace
    c=jax.lax.while_loop(condition,body,(jnp.int32(0),jnp.zeros((),dtype=dtype),energy,means,pending,status,jnp.bool_(False),times,path,events,durations,Prtrace));count,elapsed,end,means,pending,status,finished,times,path,events,durations,Prtrace=c;status=jnp.where((status==0)&~finished,6,status);status=jnp.where((status==0)&~jnp.all(jnp.sqrt(2*end/N)>mxl_min),7,status);minimum=jnp.min(jnp.where(jnp.arange(max_segments+1)[:,None]<=count,path,jnp.inf));return dict(end=end,mean=means[0]/total,mean_mu=means[1]/total,mean_kh=means[2]/total,heat=means[3]/total,segment_count=count,segment_dt=durations,segment_event_threshold=events,segment_Pr=Prtrace,energy_path=path,times=times,status=status,monotonicity_certified=status==0,stage_minimum=minimum)
