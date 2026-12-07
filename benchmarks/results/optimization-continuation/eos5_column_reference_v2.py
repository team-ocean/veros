"""Exact binary inputs and independent CN/pressure-energy column references."""
import ast,types
import numpy as np
import mpmath as mp
def exact(value):
    if isinstance(value,mp.mpf):return value
    if isinstance(value,(int,np.integer)):return mp.mpf(int(value))
    x=np.longdouble(value)
    if not np.isfinite(x):raise ValueError('nonfinite reference input')
    fraction,exponent=np.frexp(x);bits=np.finfo(np.longdouble).nmant+1;integer=int(np.ldexp(fraction,bits))
    return mp.mpf(integer)*mp.power(2,int(exponent)-bits)
def functions(text, backend):
    tree = ast.parse(text)
    nodes = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and (n.targets[0].id.startswith('v') or n.targets[0].id == 'rho0'):
            nodes.append(n)
        if isinstance(n, ast.FunctionDef) and n.name in ('gsw_rho', 'gsw_dyn_enthalpy', 'gsw_dHdT', 'gsw_dHdS'):
            n.decorator_list = []
            nodes.append(n)
    g = dict(npx=backend, safe_sqrt=backend.sqrt, runtime_settings=types.SimpleNamespace(pyom_compatibility_mode=False))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'archived-gsw', 'exec'), g)
    if backend is not np:
        for n in list(g):
            if n == 'rho0' or (n.startswith('v') and n[1:].isdigit()):
                g[n] = mp.mpf(g[n])
    return g
def cn(old,coefficient,h,d,dt):
    n=len(old);A=mp.eye(n)*0
    for j in range(n-1):
        q=exact(coefficient[j])/exact(d[j]);A[j,j]-=q/exact(h[j]);A[j,j+1]+=q/exact(h[j]);A[j+1,j]+=q/exact(h[j+1]);A[j+1,j+1]-=q/exact(h[j+1])
    I=mp.eye(n);x=mp.matrix([exact(v) for v in old]);return mp.lu_solve(I-exact(dt)/2*A,(I+exact(dt)/2*A)*x)
def finite_energy(T,S,newT,newS,p,h,rho,area,eos):
    rho0=eos['rho0'];total=mp.mpf(0)
    for j in range(len(h)):
        ot,os,nt,ns=(exact(v[j]) for v in (T,S,newT,newS));pressure=exact(p[j]);value=mp.quad(lambda z:10000*(1/(rho0+eos['gsw_rho'](ns,nt,z))-1/(rho0+eos['gsw_rho'](os,ot,z))),[0,pressure]);total+=value*exact(h[j])
    return total*exact(rho)*exact(area)
