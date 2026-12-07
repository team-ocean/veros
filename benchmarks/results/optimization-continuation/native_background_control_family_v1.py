"""Independent fixed-pattern native physical/background controls."""
def controlled_family(a,z):
    original=baseline_a
    check(a.keys()==original.keys() and len(a)==150,'complete controlled input')
    allowed={'temp','tke','u','rho','Hd','Nsqr','research_background_energy'}
    check(all(np.array_equal(a[n],original[n]) for n in a if n not in allowed),'unaffected full-carry control fields')
    h=original['dzt'].astype(LD)
    old=original['temp'].astype(LD)
    mean=np.sum(old*h[None,None,:,None],axis=2,keepdims=True)/np.sum(h)
    temp=old+np.expm1(LD(z[1]))*(old-mean)*original['maskT'][...,None]
    check(np.allclose(a['temp'],temp,rtol=1e-12,atol=1e-12),'centered temperature control')
    check(np.allclose(a['tke'],original['tke'].astype(LD)*np.exp(LD(z[0])),rtol=1e-12,atol=0),'positive energy control')
    check(np.allclose(a['u'],original['u'].astype(LD)*np.exp(LD(z[2])),rtol=1e-12,atol=1e-14),'zonal shear control')
    check(np.allclose(a['Nsqr'],original['Nsqr'].astype(LD)*np.exp(LD(z[1])),rtol=1e-11,atol=1e-14),'buoyancy control')
    anomaly=-LD(constants['betaT'])*(a['temp'].astype(LD)-LD(constants['theta0']))+LD(constants['betaS'])*(a['salt'].astype(LD)-LD(constants['S0']))
    rho=LD(constants['rho0'])*anomaly*a['maskT'][...,None]
    enthalpy=LD(constants['grav'])*a['zt'][None,None,:,None].astype(LD)*anomaly*a['maskT'][...,None]
    check(np.allclose(a['rho'],rho,rtol=1e-11,atol=1e-13) and np.allclose(a['Hd'],enthalpy,rtol=1e-11,atol=1e-12),'controlled linear EOS and enthalpy')
    check(np.allclose(a['research_background_energy'],original['research_background_energy'].astype(LD)*np.exp(LD(z[3])),rtol=1e-12,atol=0),'finite background fund control')

