"""Exact source-free upper-cap energy moments at fixed positive stratification."""
import math

def interval(energy,n2,length,ck,ce,dt):
    assert energy>=0 and n2>0 and length>0 and ck>0 and ce>0 and dt>0
    critical=n2*length*length/2;rate=ck*math.sqrt(2/n2)*n2+ce*math.sqrt(n2/2);old=energy;remaining=dt;work=heat=integral=0.;capped_time=0.
    if energy>critical:
        a=ck*length*n2;b=ce/length;scale=math.sqrt(a/b);angle=math.atan(math.sqrt(energy)/scale);critical_angle=math.atan(math.sqrt(critical)/scale);crossing=2*(angle-critical_angle)/math.sqrt(a*b);duration=min(dt,crossing);q0=math.sqrt(energy);q1=scale*math.tan(angle-math.sqrt(a*b)*duration/2)
        after=q1*q1;local_work=a/b*math.log1p(b*(energy-after)/(a+b*after));local_heat=(energy-after)-local_work
        local_integral=2/b*((q0-q1)-scale*(angle-math.atan(q1/scale)))
        work+=local_work;heat+=local_heat;integral+=local_integral;energy=after;remaining-=duration;capped_time=duration
        if duration==crossing:energy=critical
    if remaining>0:
        factor=-math.expm1(-rate*remaining);segment=energy*factor/rate;work+=ck*math.sqrt(2/n2)*n2*segment;heat+=ce*math.sqrt(n2/2)*segment;integral+=segment;energy*=math.exp(-rate*remaining)
    return dict(endpoint=energy,mean_energy=integral/dt,mean_viscosity=work/(n2*dt),work=work,heat=heat,critical_energy=critical,capped_seconds=capped_time,bank_defect=old-energy-work-heat)
