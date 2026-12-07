"""Compensated face-prefix continuity for saved fully wet research states."""
def continuity(xp,u,v,dzt,dxt,dyt,cost,cosu,mask,barrier=lambda value:value):
    def two_sum(a,b):
        total=barrier(a+b);back=barrier(total-a);apart=barrier(total-back)
        return total,barrier(barrier(a-apart)+barrier(b-back))
    def two_product(a,b):
        product=barrier(a*b);split=xp.asarray(2**((xp.finfo(a.dtype).nmant+2)//2)+1,dtype=a.dtype)
        ca,cb=barrier(split*a),barrier(split*b);ah,bh=barrier(ca-barrier(ca-a)),barrier(cb-barrier(cb-b));al,bl=barrier(a-ah),barrier(b-bh)
        error=barrier(barrier(barrier(barrier(ah*bh)-product)+barrier(ah*bl))+barrier(al*bh))
        return product,barrier(error+barrier(al*bl))
    def prefix(value):
        high=xp.zeros_like(value[...,0]);low=xp.zeros_like(high);highs=[];lows=[]
        for level in range(value.shape[-1]):
            product,error=two_product(value[...,level],dzt[level]);high,increment=two_sum(high,product);high,low=two_sum(high,barrier(low+barrier(increment+error)));highs.append(high);lows.append(low)
        return xp.stack(highs,axis=-1),xp.stack(lows,axis=-1)
    def difference(a,b):
        high,error=two_sum(a[0],-b[0]);return two_sum(high,barrier(error+barrier(a[1]-b[1])))
    def scaled(pair,value):
        high,error=two_product(pair[0],value);return two_sum(high,barrier(error+barrier(pair[1]*value)))
    def divided(pair,denominator):
        quotient=barrier(pair[0]/denominator);product,error=two_product(quotient,denominator);residual,tail=two_sum(pair[0],-product)
        remainder=barrier(residual+barrier(barrier(tail+pair[1])-error))
        return two_sum(quotient,barrier(remainder/denominator))
    uh,ul=prefix(u);vh,vl=prefix(v)
    east=difference((uh[1:,1:],ul[1:,1:]),(uh[:-1,1:],ul[:-1,1:]))
    north=difference(scaled((vh[1:,1:],vl[1:,1:]),cosu[None,1:,None]),scaled((vh[1:,:-1],vl[1:,:-1]),cosu[None,:-1,None]))
    dx=barrier(cost[None,1:,None]*dxt[1:,None,None]);dy=barrier(cost[None,1:,None]*dyt[None,1:,None])
    east=divided(east,dx);north=divided(north,dy);high,error=two_sum(east[0],north[0]);high,low=two_sum(high,barrier(error+barrier(east[1]+north[1])));result=-barrier(high+low)*mask[1:,1:]
    return xp.pad(result,((1,0),(1,0),(0,0)))
