"""Weighted symmetric energy oracle for the frozen native W-bank audits."""
import ast
from types import SimpleNamespace

import numpy as np

LD=np.longdouble


def spectral_reference(energy,source,loss,q,dt,width):
    scale=np.sqrt(np.asarray(width,dtype=LD))
    generator=np.asarray(q,dtype=LD)-np.diag(np.asarray(loss,dtype=LD))
    symmetric=scale[:,None]*generator/scale[None,:]
    assert np.max(abs(symmetric-symmetric.T))<=100*np.finfo(float).eps*np.max(abs(symmetric))
    eigenvalues,vectors=np.linalg.eigh(np.asarray(symmetric,dtype=float))
    assert np.max(eigenvalues)<0
    residual=np.asarray(symmetric,dtype=float)@vectors-vectors*eigenvalues
    assert np.max(abs(residual))<=1e-12*np.max(abs(symmetric))
    qtime=-eigenvalues.astype(LD)*LD(dt)
    phi=-np.expm1(-qtime)/qtime
    small=qtime<=LD('1e-3')
    psi=np.empty(4,dtype=LD)
    psi[~small]=(qtime[~small]+np.expm1(-qtime[~small]))/qtime[~small]**2
    x=qtime[small]
    psi[small]=LD('.5')+x*(-LD(1)/6+x*(LD(1)/24+x*(-LD(1)/120+x*(LD(1)/720+x*(-LD(1)/5040+x/40320)))))
    v=vectors.astype(LD)
    initial=v.T@(scale*np.asarray(energy,dtype=LD))
    forcing=v.T@(scale*np.asarray(source,dtype=LD))
    endpoint=(v@(np.exp(-qtime)*initial+LD(dt)*phi*forcing))/scale
    mean=(v@(phi*initial+LD(dt)*psi*forcing))/scale
    return SimpleNamespace(success=True,y=np.r_[endpoint,LD(dt)*mean][:,None])


def build_auditor(physical_helper,column_helper,solver_helper,eos,check,checked):
    def functions(item,names,scope,source=None):
        path=checked(item)
        source=path.read_text() if source is None else source
        nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in names]
        assert len(nodes)==len(names)
        if 'audit' in names:
            for node in nodes:
                if node.name=='audit':node.body=[n for n in node.body if not isinstance(n,ast.FunctionDef) or n.name!='linear_rhs']
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    native=dict(np=np,LD=LD,check=check)
    functions(physical_helper,{'audit_native'},native)
    source=checked(column_helper).read_text()
    old="reference = solve_ivp(linear_rhs,(0.,float(dt)),np.r_[before[4],np.zeros(4)].astype(float),method='Radau',rtol=2.5e-13,atol=1e-19)"
    assert source.count(old)==1
    source=source.replace(old,"reference = spectral_reference(before[4],source,loss,q,dt,width)")
    column=dict(np=np,LD=LD,check=check,spectral_reference=spectral_reference)
    functions(column_helper,{'bank_flux','audit'},column,source)
    solver=dict(np=np,LD=LD)
    functions(solver_helper,{'matrix','solve','shear_source'},solver)
    constants={}
    path=checked(eos)
    for node in ast.parse(path.read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),str(path),'eval'),{},constants)
    def audit_pair(a,b,settings,pe_bound):
        metrics=[]
        def adapter(before,after,aux,dt,geometry,settings,constants,solver,pe_bound):
            h,d,z,limit,area=geometry
            width=d.copy();width[-1]/=2
            imported=column['bank_flux'](aux[3],aux[0],settings['alpha_tke'],h,width)
            metric=column['audit'](before,after,np.vstack((aux,imported)),settings['alpha_tke'],dt,h,d,z,limit,width,area,settings,constants,solver,pe_bound)
            metric['BE_heat_J']=0.;metrics.append(metric)
            return metric
        summary=native['audit_native'](a,b,settings,b['K_diss_v'],solver,solver['shear_source'],adapter,constants,LD(pe_bound))
        summary['net_transport_J']=float(sum(LD(m['net_transport_J']) for m in metrics))
        summary['per_interface_import_J']=[float(sum(LD(m['per_interface_import_J'][i]) for m in metrics)) for i in range(4)]
        return summary
    return audit_pair,column
