"""Conservative midpoint column with continuous-production energy moments."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.optimize import root

B=Path(__file__).resolve().parent
SP=B/'centered-production-column-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'centered-production-column-v1.json'
assert not OUT.exists()
START=time.perf_counter()
report=dict(status='running',pilot=[],levels=[],column_steps=0,new_native_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def advance(state,dt):
    energy=state[4]
    incoming_n=state[5]
    incoming=settings['c_k']*np.sqrt(2/incoming_n)*energy

    def trial(k):
        full=np.r_[k,incoming[-1]]
        m=matrix(full,dt/2)
        fields=np.linalg.solve(m,2*state[:4].T-m@state[:4].T).T
        nnew=updated_buoyancy(fields)
        nmid=(incoming_n+nnew)/2
        a=settings['c_k']*np.sqrt(2/nmid)
        gamma=settings['c_eps']*np.sqrt(nmid/2)
        gradient=np.diff((fields[2:4]+state[2:4])/2,axis=1)/d[:-1]
        production=np.r_[k*np.sum(gradient**2,axis=0),0.]
        loss=gamma+np.r_[a[:-1]*nmid[:-1],0.]
        endpoint,mean=moments(energy,production,loss,dt)
        return a[:-1]*mean[:-1],np.vstack((fields,endpoint,nnew)),np.stack((full,nmid,gamma,mean,production))

    solution=root(lambda logk: np.log(trial(np.exp(logk))[0])-logk,
                  np.log(incoming[:-1]),options=dict(xtol=1e-10,maxfev=100))
    k=np.exp(solution.x)
    target,endpoint,aux=trial(k)
    residual=float(np.max(abs(target-k)/np.maximum(k,1e-300)))
    assert residual<=1e-10,('root',residual)
    assert np.isfinite(endpoint).all() and np.min(endpoint[4:])>0
    for e,n in ((energy,incoming_n),(aux[3],aux[1])):
        length=np.sqrt(2*e/n)
        assert np.max(length/limit)<1 and np.min(length)>settings['mxl_min']
    assert np.max(aux[0])<settings['kappaM_max']
    return endpoint,aux,residual


try:
    checked(SPEC['producer'])
    defect=json.loads(checked(SPEC['local_defect']).read_text())
    assert defect['status']=='verified' and defect['column_steps']==6
    previous=json.loads(checked(SPEC['parent']).read_text())
    primary=json.loads(checked(previous['specification']).read_text())
    native=json.loads(checked(primary['native_parent']).read_text())
    settings=native['levels'][0]['settings']
    with np.load(checked(SPEC['trajectory']),allow_pickle=False) as data:
        original_states=data['states'];h=data['h'];d=data['d'];z=data['z'];limit=data['limit'];area=float(data['area_sum'])
    names={'matrix','moments','updated_buoyancy'}
    helper=checked(previous['producer'])
    nodes=[n for n in ast.parse(helper.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(helper),'exec'),globals())
    # Save local pilots and a zero-production control before a full-hour run.
    pilot_states=[];pilot_aux=[];residuals=[]
    for row in defect['cases']:
        start=original_states[round(row['anchor_seconds']/(3600/1024))]
        endpoint,aux,residual=advance(start,row['dt_seconds'])
        pilot_states.append(np.stack((start,endpoint)));pilot_aux.append(aux);residuals.append(residual)
        report['pilot'].append(dict(label='sheared',anchor_seconds=row['anchor_seconds'],dt_seconds=row['dt_seconds']))
        report['column_steps']+=1
    start=original_states[0].copy();start[2:4]=0
    endpoint,aux,residual=advance(start,14.0625)
    pilot_states.append(np.stack((start,endpoint)));pilot_aux.append(aux);residuals.append(residual)
    report['pilot'].append(dict(label='zero_source',anchor_seconds=0,dt_seconds=14.0625))
    report['column_steps']+=1
    path=B/'centered-production-column-v1-pilot.npz'
    assert not path.exists()
    np.savez_compressed(path,states=np.array(pilot_states),auxiliary=np.array(pilot_aux),residuals=np.array(residuals),
                        h=h,d=d,z=z,limit=limit,area_sum=area)
    report.update(status='measured',pilot_trajectory=ref(path),producer=ref(__file__),specification=ref(SP),
                  decision='Six midpoint mechanism pilots and zero-source control complete; independent energy, local-error and source checks must admit any full-hour trajectory.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({n:report.get(n) for n in ('status','column_steps','seconds','error')}),flush=True)
